"""TTFT diagnostics: where does a request's time-to-first-token go, client side or server side?

Two experiments, both free on a Colab T4 with a running vLLM server:

1. ``split``: run open-loop Poisson levels and scrape vLLM's Prometheus ``/metrics`` before and
   after each level. vLLM records, per request, its own TTFT (measured inside the server, from
   arrival to the first token being produced), the time spent waiting in the scheduler queue and
   the prefill time. Subtracting the deltas from the client-measured TTFT gives:

       client TTFT - server TTFT          = HTTP streaming + client reading (outside vLLM)
       server TTFT - (queue + prefill)    = API-server/frontend overhead inside vLLM

2. ``prefill``: single requests with max_tokens=1 at a range of prompt lengths, one at a time,
   so there is no queueing. Server-side prefill time vs. prompt length shows whether prefill grows
   faster than linearly (attention cost, which grows with length squared).

    python -m inferscout.harness.diagnose split --model Qwen/Qwen2.5-0.5B-Instruct --workload chat \
        --arrival-rate 2 14 --num-requests 256 --out experiments/phase1/results/ttft_diagnosis
    python -m inferscout.harness.diagnose prefill --model Qwen/Qwen2.5-0.5B-Instruct \
        --lengths 128 256 512 1024 1536 1900 --reps 5 --out experiments/phase1/results/ttft_diagnosis

Histogram metrics only give sums and counts per scrape, so the server-side values are means over a
level (plus bucket-based quantiles), not per-request numbers. Metric names differ slightly across
vLLM versions; every name found is saved raw so nothing depends on guessing the right one.
"""

import argparse
import asyncio
import json
import random
import statistics
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from inferscout.harness.client import run_load, run_open_loop, send_request
from inferscout.harness.workloads import (
    DEFAULT_SEED,
    PROFILES,
    TOKEN_ID_RANGE,
    Request,
    generate_requests,
    poisson_arrivals,
    with_fresh_prompts,
)

# Histograms of interest (vLLM V1 names). Older/newer versions may add or rename some; all
# histograms found are kept in the raw dump anyway.
KEY_HISTOGRAMS = {
    "server_ttft": "vllm:time_to_first_token_seconds",
    "queue": "vllm:request_queue_time_seconds",
    "prefill": "vllm:request_prefill_time_seconds",
    "decode": "vllm:request_decode_time_seconds",
    "e2e": "vllm:e2e_request_latency_seconds",
}


def parse_histograms(text: str) -> dict[str, dict]:
    """Prometheus text format -> {name: {"sum": s, "count": c, "buckets": {le: cumulative count}}}.

    Values with several label sets (e.g. one per model) are added together."""
    out: dict[str, dict] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            series, value_s = line.rsplit(" ", 1)
            value = float(value_s)
        except ValueError:
            continue
        name, _, labels = series.partition("{")
        for suffix, kind in (("_sum", "sum"), ("_count", "count"), ("_bucket", "bucket")):
            if name.endswith(suffix):
                base = name[: -len(suffix)]
                h = out.setdefault(base, {"sum": 0.0, "count": 0.0, "buckets": {}})
                if kind == "bucket":
                    le = _label(labels, "le")
                    if le is not None:
                        key = float("inf") if le == "+Inf" else float(le)
                        h["buckets"][key] = h["buckets"].get(key, 0.0) + value
                else:
                    h[kind] += value
                break
    return {k: v for k, v in out.items() if v["count"] or v["buckets"]}


def _label(labels: str, key: str) -> str | None:
    for part in labels.rstrip("}").split(","):
        k, _, v = part.partition("=")
        if k.strip() == key:
            return v.strip().strip('"')
    return None


def histogram_delta(before: dict, after: dict) -> dict[str, dict]:
    """after - before for every histogram present in `after`."""
    out = {}
    for name, a in after.items():
        b = before.get(name, {"sum": 0.0, "count": 0.0, "buckets": {}})
        out[name] = {
            "sum": a["sum"] - b["sum"],
            "count": a["count"] - b["count"],
            "buckets": {le: c - b["buckets"].get(le, 0.0) for le, c in a["buckets"].items()},
        }
    return out


def bucket_quantile(buckets: dict[float, float], q: float) -> float | None:
    """Quantile from cumulative histogram buckets, by linear interpolation inside the bucket (the
    same rule as Prometheus histogram_quantile). Coarse: only as precise as the bucket edges."""
    if not buckets:
        return None
    edges = sorted(buckets)
    total = buckets[edges[-1]]
    if total <= 0:
        return None
    target = q * total
    prev_edge, prev_count = 0.0, 0.0
    for edge in edges:
        count = buckets[edge]
        if count >= target:
            if edge == float("inf"):
                return prev_edge
            if count == prev_count:
                return edge
            return prev_edge + (edge - prev_edge) * (target - prev_count) / (count - prev_count)
        prev_edge, prev_count = edge, count
    return prev_edge


def summarize_delta(delta: dict) -> dict:
    """Mean and bucket p50/p95 (ms) for the key histograms present in a delta."""
    out = {}
    for short, name in KEY_HISTOGRAMS.items():
        h = delta.get(name)
        if not h or h["count"] <= 0:
            continue
        p50, p95 = bucket_quantile(h["buckets"], 0.5), bucket_quantile(h["buckets"], 0.95)
        out[short] = {
            "count": h["count"],
            "mean_ms": 1e3 * h["sum"] / h["count"],
            "p50_ms_bucket": None if p50 is None else 1e3 * p50,
            "p95_ms_bucket": None if p95 is None else 1e3 * p95,
        }
    return out


def scrape(base_url: str) -> dict[str, dict]:
    with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=10) as r:
        return parse_histograms(r.read().decode())


def _client_ttfts_ms(records) -> list[float]:
    return [1e3 * (r.chunk_times[0] - r.start) for r in records if r.ok]


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


async def run_split(base_url, model, workload, rates, num_requests, seed=DEFAULT_SEED) -> list[dict]:
    profile = PROFILES[workload]
    requests = generate_requests(profile, num_requests, seed)
    rows = []
    for level, rate in enumerate(rates):
        salt = f"diag:{workload}:{seed}:{level}:r{rate}"
        await run_load(base_url, model, with_fresh_prompts(requests[:4], salt + ":warmup"), concurrency=4)
        measured = with_fresh_prompts(requests, salt)
        before = scrape(base_url)
        run = await run_open_loop(base_url, model, measured, poisson_arrivals(len(measured), rate, seed))
        await asyncio.sleep(2)  # let the server publish the last requests' metrics
        delta = histogram_delta(before, scrape(base_url))
        ttft = _client_ttfts_ms(run.records)
        server = summarize_delta(delta)
        row = {
            "experiment": "split", "workload": workload, "arrival_rate_rps": rate, "num_requests": len(measured),
            "num_ok": len(ttft), "client_ttft_mean_ms": statistics.mean(ttft),
            "client_ttft_p50_ms": _pct(ttft, 0.5), "client_ttft_p95_ms": _pct(ttft, 0.95),
            "server": server, "raw_delta": {k: {"sum": v["sum"], "count": v["count"]} for k, v in delta.items()},
            "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        st, q, p = (server.get(k, {}).get("mean_ms") for k in ("server_ttft", "queue", "prefill"))
        msg = f"[{workload} {rate:g} req/s] client TTFT mean {row['client_ttft_mean_ms']:.1f} ms"
        if st is not None:
            msg += f" | server TTFT mean {st:.1f} | outside vLLM {row['client_ttft_mean_ms'] - st:.1f}"
        if q is not None and p is not None:
            msg += f" | queue {q:.1f} + prefill {p:.1f}"
        print(msg, flush=True)
        rows.append(row)
    return rows


async def run_prefill(base_url, model, lengths, reps, seed=DEFAULT_SEED) -> list[dict]:
    rng = random.Random(f"diag-prefill:{seed}")
    # Warm-up at every length (compiles/captures anything length-dependent before timing).
    for n in lengths:
        await send_request(base_url, model, Request(index=-1, max_tokens=1,
                                                    prompt_token_ids=[rng.randint(*TOKEN_ID_RANGE) for _ in range(n)]))
    rows = []
    for n in lengths:
        before = scrape(base_url)
        client = []
        for i in range(reps):
            req = Request(index=i, max_tokens=1, prompt_token_ids=[rng.randint(*TOKEN_ID_RANGE) for _ in range(n)])
            rec = await send_request(base_url, model, req)
            if rec.ok:
                client.append(1e3 * (rec.chunk_times[0] - rec.start))
        await asyncio.sleep(1)
        server = summarize_delta(histogram_delta(before, scrape(base_url)))
        row = {"experiment": "prefill", "prompt_len": n, "reps": reps, "num_ok": len(client),
               "client_ttft_median_ms": statistics.median(client) if client else None,
               "server": server, "measured_at": datetime.now(UTC).isoformat(timespec="seconds")}
        p = server.get("prefill", {}).get("mean_ms")
        print(f"[prefill {n} tokens] client TTFT median {row['client_ttft_median_ms']:.1f} ms"
              + (f" | server prefill mean {p:.1f} ms" if p is not None else ""), flush=True)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("split", "prefill"):
        s = sub.add_parser(name)
        s.add_argument("--base-url", default="http://localhost:8000")
        s.add_argument("--model", required=True)
        s.add_argument("--out", type=Path, required=True, help="directory; appends to diagnosis.jsonl")
        s.add_argument("--seed", type=int, default=DEFAULT_SEED)
        if name == "split":
            s.add_argument("--workload", choices=sorted(PROFILES), default="chat")
            s.add_argument("--arrival-rate", type=float, nargs="+", required=True)
            s.add_argument("--num-requests", type=int, default=256)
        else:
            s.add_argument("--lengths", type=int, nargs="+", required=True)
            s.add_argument("--reps", type=int, default=5)
    a = p.parse_args(argv)
    if a.cmd == "split":
        rows = asyncio.run(run_split(a.base_url, a.model, a.workload, a.arrival_rate, a.num_requests, a.seed))
    else:
        rows = asyncio.run(run_prefill(a.base_url, a.model, a.lengths, a.reps, a.seed))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "diagnosis.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

"""Turn per-request timestamps into latency and throughput metrics.

Definitions (all times in seconds, from the client's clock):
- TTFT (time to first token): first generated chunk - request sent. Covers queueing + prefill.
- ITL (inter-token latency): gap between consecutive generated chunks of one request. Pooled over
  all requests, so p95 ITL shows stalls such as a decode step waiting behind another request's prefill.
- TPOT (time per output token): (last chunk - first chunk) / (output tokens - 1), one number per
  request: its average decode speed.
- E2E latency: stream finished - request sent.
- Throughput: output tokens (or requests) completed / wall time of the whole run.
Percentiles use linear interpolation between closest ranks (numpy's default), so they are easy to
check by hand.
"""

import math

from inferscout.harness.client import RequestRecord, RunResult


def percentile(values: list[float], q: float) -> float | None:
    """q in [0, 100]. Linear interpolation: position (n-1)*q/100 in the sorted list."""
    if not values:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def output_tokens(rec: RequestRecord) -> int:
    """Server's usage count if reported, else one token per chunk."""
    return rec.output_tokens if rec.output_tokens is not None else len(rec.chunk_times)


def request_metrics(rec: RequestRecord) -> dict:
    t = rec.chunk_times
    n = output_tokens(rec)
    return {
        "index": rec.index,
        "prompt_len": rec.prompt_len,
        "output_tokens": n,
        "chunks": len(t),
        "ttft_s": t[0] - rec.start,
        "e2e_s": (rec.end if rec.end is not None else t[-1]) - rec.start,
        "tpot_s": (t[-1] - t[0]) / (n - 1) if n > 1 else None,
        "itl_s": [b - a for a, b in zip(t, t[1:])],
    }


def _dist(values: list[float]) -> dict:
    return {
        "mean": sum(values) / len(values) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
    }


def summarize(run: RunResult, peak_gpu_memory_bytes: int | None = None) -> dict:
    ok = [r for r in run.records if r.ok]
    per_req = [request_metrics(r) for r in ok]
    wall = run.wall_end - run.wall_start
    out_tokens = sum(m["output_tokens"] for m in per_req)
    prompt_tokens = sum(m["prompt_len"] for m in per_req)
    chunk_mismatch = sum(1 for m in per_req if m["chunks"] != m["output_tokens"])
    return {
        "concurrency": run.concurrency,
        "num_requests": len(run.records),
        "num_ok": len(ok),
        "num_errors": len(run.records) - len(ok),
        "errors": sorted({r.error for r in run.records if r.error})[:5],
        "wall_time_s": wall,
        "ttft_s": _dist([m["ttft_s"] for m in per_req]),
        "itl_s": _dist([g for m in per_req for g in m["itl_s"]]),
        "tpot_s": _dist([m["tpot_s"] for m in per_req if m["tpot_s"] is not None]),
        "e2e_s": _dist([m["e2e_s"] for m in per_req]),
        "output_tokens_total": out_tokens,
        "prompt_tokens_total": prompt_tokens,
        "output_tokens_per_s": out_tokens / wall if wall > 0 else None,
        "total_tokens_per_s": (out_tokens + prompt_tokens) / wall if wall > 0 else None,
        "requests_per_s": len(ok) / wall if wall > 0 else None,
        # Requests where chunks != tokens: ITL is then per chunk, not per token. Should be 0 on vLLM.
        "requests_chunks_ne_tokens": chunk_mismatch,
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
    }


def is_closed_loop(row: dict) -> bool:
    """True for a closed-loop summary row (fixed concurrency). Open-loop (Poisson) rows have
    "traffic": "poisson" and concurrency 0; tools that index results by concurrency skip them."""
    return row.get("traffic", "closed") == "closed" and (row.get("concurrency") or 0) >= 1

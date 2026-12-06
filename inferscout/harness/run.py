"""Run a workload across a concurrency sweep (closed loop) or an arrival-rate sweep (open loop,
Poisson) and save results.

    python -m inferscout.harness.run --base-url http://localhost:8000 --model Qwen/Qwen2.5-0.5B-Instruct \
        --workload chat --concurrency 1 4 16 --out experiments/phase1/results/qwen0.5b_fp16
    python -m inferscout.harness.run --model Qwen/Qwen2.5-0.5B-Instruct --workload chat \
        --arrival-rate 1 2 4 --num-requests 128 --out experiments/phase1/results/qwen0.5b_fp16_poisson

Closed loop: C clients, each sends its next request when the previous answer is complete.
Open loop: requests are sent at Poisson arrival times (inter-arrival gaps exponential with mean
1 / rate) whatever the server is doing, as independent users would. Open-loop rows have
"traffic": "poisson", "arrival_rate_rps" and "concurrency": 0.

Writes, per run directory:
    summary.jsonl     one line per (workload, concurrency): the metrics.summarize() dict + run metadata
    requests.jsonl    one line per request: raw timestamps (relative to the run start) for re-analysis
"""

import argparse
import asyncio
import json
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from inferscout.harness.client import max_in_flight, run_load, run_open_loop
from inferscout.harness.metrics import summarize
from inferscout.harness.workloads import (DEFAULT_SEED, PROFILES, generate_requests, poisson_arrivals,
                                          with_fresh_prompts)

MIB = 2**20


class GpuMemorySampler:
    """Polls nvidia-smi memory.used (GPU 0) in a thread; peak is None when nvidia-smi is missing.

    This is the whole GPU, all processes: with vLLM it mostly reflects gpu_memory_utilization,
    because vLLM reserves its KV-cache pool at startup.
    """

    def __init__(self, interval_s: float = 0.5):
        self.interval_s, self.peak, self._stop = interval_s, None, threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _read(self):
        try:
            out = subprocess.run(["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                                  "--query-gpu=memory.used"], capture_output=True, text=True,
                                 check=True, timeout=5).stdout
            return int(out.strip()) * MIB
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    def _loop(self):
        while not self._stop.is_set():
            v = self._read()
            if v is None:
                return
            self.peak = v if self.peak is None else max(self.peak, v)
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)


async def sweep(base_url, model, workload, concurrency_levels, num_requests=None, seed=DEFAULT_SEED,
                timeout_s=600.0, warmup=4, out_dir: Path | None = None, label: str = "") -> list[dict]:
    profile = PROFILES[workload]
    requests = generate_requests(profile, num_requests, seed)
    summaries, all_failures = [], []
    for level, c in enumerate(concurrency_levels):
        # Every level and every warm-up gets its own prompt contents (same lengths): with repeated
        # prompts vLLM's prefix cache skips the prefill. The 2026-12-05 T4 run reused the prompts, so
        # rag c=4 TTFT (~45 ms) measured cached prompts while c=1 (~185 ms) measured new ones.
        salt = f"{workload}:{seed}:level{level}:c{c}"
        measured = with_fresh_prompts(requests, salt)
        # Warm-up, not measured: the first requests at a new batch size pay one-time costs (kernel
        # selection, allocator growth), so warm up before every level at that level's concurrency.
        if warmup:
            await run_load(base_url, model, with_fresh_prompts(requests[:warmup], salt + ":warmup"),
                           concurrency=min(c, warmup), timeout_s=timeout_s)
        with GpuMemorySampler() as mem:
            run = await run_load(base_url, model, measured, c, timeout_s=timeout_s)
        s = summarize(run, mem.peak)
        s.update(workload=workload, model=model, label=label, seed=seed, warmup_requests=warmup,
                 prompts_fresh_per_level=True, traffic="closed",
                 measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        _report_level(s, run, f"c={c:>3}", {"workload": workload, "concurrency": c}, out_dir)
        summaries.append(s)
        all_failures.append(s["num_errors"])
    if sum(all_failures):
        print(f"WARNING: {sum(all_failures)} failed requests in this sweep; summaries only use successful ones.")
    return summaries


async def sweep_open_loop(base_url, model, workload, rates_rps, num_requests=None, seed=DEFAULT_SEED,
                          timeout_s=600.0, warmup=4, out_dir: Path | None = None, label: str = "") -> list[dict]:
    """One level per arrival rate: fresh prompts, a closed-loop warm-up, then Poisson traffic."""
    profile = PROFILES[workload]
    requests = generate_requests(profile, num_requests, seed)
    summaries, failures = [], 0
    for level, rate in enumerate(rates_rps):
        salt = f"{workload}:{seed}:poisson{level}:r{rate}"
        measured = with_fresh_prompts(requests, salt)
        if warmup:
            await run_load(base_url, model, with_fresh_prompts(requests[:warmup], salt + ":warmup"),
                           concurrency=min(4, warmup), timeout_s=timeout_s)
        times = poisson_arrivals(len(measured), rate, seed)
        with GpuMemorySampler() as mem:
            run = await run_open_loop(base_url, model, measured, times, timeout_s=timeout_s)
        s = summarize(run, mem.peak)
        offered_span = times[-1] if len(times) > 1 else 0.0
        s.update(workload=workload, model=model, label=label, seed=seed, warmup_requests=warmup,
                 prompts_fresh_per_level=True, traffic="poisson", arrival_rate_rps=rate,
                 offered_rps=(len(times) - 1) / offered_span if offered_span > 0 else None,
                 max_in_flight=max_in_flight(run.records),
                 measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        _report_level(s, run, f"{rate:g} req/s", {"workload": workload, "concurrency": 0,
                                                    "arrival_rate_rps": rate}, out_dir)
        print(f"    offered {s['offered_rps'] or 0:.2f} req/s, max in flight {s['max_in_flight']}", flush=True)
        summaries.append(s)
        failures += s["num_errors"]
    if failures:
        print(f"WARNING: {failures} failed requests in this sweep; summaries only use successful ones.")
    return summaries


def _report_level(s: dict, run, tag: str, row_keys: dict, out_dir: Path | None) -> None:
    """Print one level's line and append its summary and per-request rows to out_dir."""
    workload = s["workload"]
    failed = f"  FAILED {s['num_errors']}" if s["num_errors"] else ""
    print(f"[{workload} {tag}] ok {s['num_ok']}/{s['num_requests']}{failed}  "
          f"TTFT p50/p95 {_ms(s['ttft_s']['p50'])}/{_ms(s['ttft_s']['p95'])} ms  "
          f"ITL p50/p95 {_ms(s['itl_s']['p50'])}/{_ms(s['itl_s']['p95'])} ms  "
          f"{s['output_tokens_per_s'] or 0:,.0f} out tok/s  {s['requests_per_s'] or 0:.2f} req/s", flush=True)
    for err in s["errors"]:
        print(f"    error: {err}", flush=True)
    if s["requests_chunks_ne_tokens"]:
        print(f"    warning: {s['requests_chunks_ne_tokens']} requests had chunks != tokens (ITL is per chunk)")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "summary.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")
        with open(out_dir / "requests.jsonl", "a") as f:
            for r in run.records:
                d = r.to_dict()
                d["start"] -= run.wall_start
                d["chunk_times"] = [t - run.wall_start for t in r.chunk_times]
                d["end"] = None if r.end is None else r.end - run.wall_start
                f.write(json.dumps({**row_keys, **d}) + "\n")


def _ms(x):
    return "-" if x is None else f"{1000 * x:,.1f}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", required=True, help="model name as the server knows it")
    p.add_argument("--workload", choices=sorted(PROFILES), required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--concurrency", type=int, nargs="+", help="closed loop; default: the profile's sweep")
    g.add_argument("--arrival-rate", type=float, nargs="+", help="open loop: Poisson arrivals at these "
                   "rates (requests/s), one level per rate")
    p.add_argument("--num-requests", type=int, help="default: the profile's num_requests")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--timeout", type=float, default=600.0, help="per request, seconds")
    p.add_argument("--warmup", type=int, default=4, help="unmeasured requests before each concurrency level")
    p.add_argument("--label", default="", help="free text stored with results, e.g. 'fp16' or 'awq'")
    p.add_argument("--out", type=Path, help="results directory (appends)")
    a = p.parse_args(argv)
    t0 = time.perf_counter()
    if a.arrival_rate:
        if any(r <= 0 for r in a.arrival_rate):
            p.error("--arrival-rate values must be > 0")
        summaries = asyncio.run(sweep_open_loop(a.base_url, a.model, a.workload, a.arrival_rate, a.num_requests,
                                                a.seed, a.timeout, a.warmup, a.out, a.label))
    else:
        levels = a.concurrency or PROFILES[a.workload].concurrency_levels
        summaries = asyncio.run(sweep(a.base_url, a.model, a.workload, levels, a.num_requests, a.seed,
                                      a.timeout, a.warmup, a.out, a.label))
    failed = sum(s["num_errors"] for s in summaries)
    print(f"done in {time.perf_counter() - t0:.0f} s, {failed} failed requests")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

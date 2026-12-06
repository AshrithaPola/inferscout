"""Evaluators for the search: where measurements come from.

- SyntheticEvaluator: roofline prediction x fixed slowdown factors. For tests and demos ONLY;
  every result says "source": "synthetic".
- ResultsEvaluator: looks up already-measured Phase 1 summary rows (model, gpu, concurrency).
  Use it to rerun a recommendation offline from real data without touching a GPU.
- HarnessEvaluator: sends real requests with the Phase 1 harness to a running server for the
  candidate's (model, gpu). One server at a time on a single GPU: map only what is running.
"""

import asyncio
import json
from pathlib import Path

from inferscout.harness.client import run_load
from inferscout.harness.metrics import is_closed_loop, summarize
from inferscout.harness.workloads import Request
from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.roofline import predict
from inferscout.recommender.search import Candidate, Workload


class SyntheticEvaluator:
    def __init__(self, latency_factor: float = 2.0, throughput_factor: float = 0.5, step_overhead_s: float = 0.0):
        self.latency_factor, self.throughput_factor, self.step_overhead_s = latency_factor, throughput_factor, step_overhead_s
        self.calls: list[tuple[str, int]] = []

    def evaluate(self, cand: Candidate, workload: Workload, num_requests: int) -> dict:
        self.calls.append((cand.key(), num_requests))
        p = predict(load_model(cand.model), load_gpu(cand.gpu), workload.prompt_len, workload.output_len,
                    cand.concurrency, self.step_overhead_s)
        tok_s = p.output_tokens_per_s * self.throughput_factor
        return {
            "source": "synthetic",
            "ttft_p95_s": p.ttft_s * self.latency_factor,
            "itl_p95_s": p.itl_p50_s * self.latency_factor,
            "output_tokens_per_s": tok_s,
            "gpu_seconds": num_requests * workload.output_len / tok_s,
        }


class ResultsEvaluator:
    """rows: {(model, gpu, concurrency): summary dict from inferscout.harness.run}."""

    def __init__(self, rows: dict[tuple[str, str, int], dict]):
        self.rows = rows

    @classmethod
    def from_files(cls, files: dict[tuple[str, str], Path], workload: str) -> "ResultsEvaluator":
        rows = {}
        for (model, gpu), path in files.items():
            for line in Path(path).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("workload") == workload and r.get("num_ok") and is_closed_loop(r):
                        rows[(model, gpu, r["concurrency"])] = r
        return cls(rows)

    def evaluate(self, cand: Candidate, workload: Workload, num_requests: int) -> dict:
        r = self.rows.get((cand.model, cand.gpu, cand.concurrency))
        if r is None:
            return {"source": "missing", "ttft_p95_s": float("inf"), "itl_p95_s": float("inf"),
                    "output_tokens_per_s": 0.0, "gpu_seconds": 0.0}
        return {"source": r.get("source", "measured"), "ttft_p95_s": r["ttft_s"]["p95"], "itl_p95_s": r["itl_s"]["p95"],
                "output_tokens_per_s": r["output_tokens_per_s"], "gpu_seconds": 0.0}


class HarnessEvaluator:
    """servers: {(model, gpu): base_url}. served_model_names: optional {(model, gpu): name the server uses}."""

    def __init__(self, servers: dict[tuple[str, str], str], served_model_names: dict | None = None, timeout_s: float = 300.0):
        self.servers, self.names, self.timeout_s = servers, served_model_names or {}, timeout_s

    def evaluate(self, cand: Candidate, workload: Workload, num_requests: int) -> dict:
        url = self.servers.get((cand.model, cand.gpu))
        if url is None:
            raise KeyError(f"no running server for {cand.model} on {cand.gpu}")
        name = self.names.get((cand.model, cand.gpu), f"Qwen/{cand.model}")
        reqs = [Request(i, [1000 + (i * 7 + j) % 19000 for j in range(workload.prompt_len)], workload.output_len)
                for i in range(num_requests)]
        run = asyncio.run(run_load(url, name, reqs, cand.concurrency, timeout_s=self.timeout_s))
        s = summarize(run)
        if s["num_ok"] == 0:
            return {"source": "measured", "ttft_p95_s": float("inf"), "itl_p95_s": float("inf"),
                    "output_tokens_per_s": 0.0, "gpu_seconds": s["wall_time_s"], "errors": s["errors"]}
        return {"source": "measured", "ttft_p95_s": s["ttft_s"]["p95"], "itl_p95_s": s["itl_s"]["p95"],
                "output_tokens_per_s": s["output_tokens_per_s"], "gpu_seconds": s["wall_time_s"],
                "num_errors": s["num_errors"]}

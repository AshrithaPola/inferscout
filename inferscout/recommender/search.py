"""Find the cheapest serving config that meets the constraints, spending little real GPU time.

1. Enumerate candidates: model variant x GPU x concurrency.
2. Quality gate: drop variants whose Phase 2 verdict failed (or that have none, unless allowed).
3. Predictor pruning: the roofline gives latency FLOORS and a throughput CEILING. A candidate
   whose floor already breaks the latency limit, or whose ceiling is below the required
   throughput, cannot pass when measured, so it is dropped without spending GPU time. This is
   safe only because the prediction is optimistic; nothing is pruned for being merely "close".
4. Successive halving on the survivors: measure every survivor with a small number of requests,
   keep the best 1/eta by cost per 1M output tokens (configs that break a limit rank last),
   multiply the requests per config by eta, repeat until one is left or the budget is spent.
   Example with 8 survivors, eta 2, 16 requests to start: 8 x 16, then 4 x 32, 2 x 64, 1 x 128
   = 512 requests in total, versus 8 x 128 = 1024 to measure everything at full size.
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Protocol

from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.roofline import predict
from inferscout.recommender.pricing import Prices, cost_per_million_output_tokens


@dataclass(frozen=True)
class Candidate:
    model: str  # key in data/models, e.g. "Qwen2.5-0.5B-Instruct-AWQ"
    gpu: str  # "t4", "l4", ...
    concurrency: int

    def key(self) -> str:
        return f"{self.model} | {self.gpu} | c={self.concurrency}"


@dataclass(frozen=True)
class Constraints:
    ttft_p95_max_s: float | None = None
    itl_p95_max_s: float | None = None
    min_output_tokens_per_s: float | None = None  # required capacity
    max_gpu_hourly_usd: float | None = None
    allow_missing_quality: bool = False
    allow_inconclusive_quality: bool = True


@dataclass(frozen=True)
class Workload:
    name: str
    prompt_len: int
    output_len: int


class Evaluator(Protocol):
    """Measures one candidate with `num_requests` requests. Returns at least
    {"ttft_p95_s", "itl_p95_s", "output_tokens_per_s", "gpu_seconds", "source"}."""

    def evaluate(self, cand: Candidate, workload: Workload, num_requests: int) -> dict: ...


def violations(metrics: dict, c: Constraints, ttft_key="ttft_p95_s", itl_key="itl_p95_s") -> list[str]:
    v = []
    if c.ttft_p95_max_s is not None and metrics[ttft_key] > c.ttft_p95_max_s:
        v.append(f"TTFT {1e3 * metrics[ttft_key]:.1f} ms > {1e3 * c.ttft_p95_max_s:.0f} ms")
    if c.itl_p95_max_s is not None and metrics[itl_key] > c.itl_p95_max_s:
        v.append(f"ITL {1e3 * metrics[itl_key]:.2f} ms > {1e3 * c.itl_p95_max_s:.0f} ms")
    if c.min_output_tokens_per_s is not None and metrics["output_tokens_per_s"] < c.min_output_tokens_per_s:
        v.append(f"throughput {metrics['output_tokens_per_s']:,.0f} tok/s < {c.min_output_tokens_per_s:,.0f}")
    return v


@dataclass
class SearchLog:
    quality_dropped: dict[str, str] = field(default_factory=dict)
    budget_dropped: dict[str, str] = field(default_factory=dict)
    pruned: dict[str, str] = field(default_factory=dict)
    rounds: list[dict] = field(default_factory=list)
    measured: dict[str, dict] = field(default_factory=dict)  # candidate key -> its last measurement
    gpu_seconds: float = 0.0
    requests_sent: int = 0
    stopped_by_budget: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def quality_ok(model: str, quality: dict[str, str], c: Constraints) -> tuple[bool, str]:
    """quality maps model variant -> Phase 2 verdict ("pass", "pass (inconclusive)", "fail", ...)."""
    verdict = quality.get(model)
    if verdict is None:
        return (c.allow_missing_quality, "no Phase 2 quality result")
    if verdict == "pass" or (verdict == "pass (inconclusive)" and c.allow_inconclusive_quality):
        return (True, verdict)
    return (False, f"quality verdict '{verdict}'")


def score(metrics: dict, cand: Candidate, prices: Prices, c: Constraints) -> float:
    """Cost per 1M output tokens; +inf if it breaks a constraint."""
    if violations(metrics, c):
        return math.inf
    return cost_per_million_output_tokens(prices.gpu_hourly(cand.gpu), metrics["output_tokens_per_s"])


def search(candidates: list[Candidate], workload: Workload, constraints: Constraints, prices: Prices,
           evaluator: Evaluator, quality: dict[str, str], eta: int = 2, start_requests: int = 16,
           max_requests_per_config: int = 256, max_gpu_seconds: float | None = None,
           step_overhead_s: float = 0.0) -> tuple[Candidate | None, dict | None, SearchLog]:
    log = SearchLog()
    alive = []
    for cand in candidates:
        ok, why = quality_ok(cand.model, quality, constraints)
        if not ok:
            log.quality_dropped[cand.key()] = why
            continue
        if constraints.max_gpu_hourly_usd is not None and prices.gpu_hourly(cand.gpu) > constraints.max_gpu_hourly_usd:
            log.budget_dropped[cand.key()] = f"${prices.gpu_hourly(cand.gpu):.2f}/h > ${constraints.max_gpu_hourly_usd:.2f}/h"
            continue
        try:
            pred = predict(load_model(cand.model), load_gpu(cand.gpu), workload.prompt_len, workload.output_len,
                           cand.concurrency, step_overhead_s)
        except ValueError as e:  # does not fit in memory
            log.pruned[cand.key()] = str(e)
            continue
        floor = {"ttft_p95_s": pred.ttft_s, "itl_p95_s": pred.itl_p50_s, "output_tokens_per_s": pred.output_tokens_per_s}
        v = violations(floor, constraints)
        if v:
            log.pruned[cand.key()] = "predicted bound already fails: " + "; ".join(v)
            continue
        alive.append(cand)

    n_req = start_requests
    while alive:
        results = []
        for cand in alive:
            if max_gpu_seconds is not None and log.gpu_seconds >= max_gpu_seconds:
                log.stopped_by_budget = True
                break
            m = evaluator.evaluate(cand, workload, n_req)
            log.gpu_seconds += m.get("gpu_seconds", 0.0)
            log.requests_sent += n_req
            log.measured[cand.key()] = m
            results.append((score(m, cand, prices, constraints), cand, m))
        results.sort(key=lambda r: r[0])
        log.rounds.append({"requests_per_config": n_req,
                           "scores": {c.key(): s for s, c, _ in results}})
        feasible = [r for r in results if r[0] < math.inf]
        if not feasible:
            return None, None, log
        if log.stopped_by_budget or len(feasible) == 1 or n_req * eta > max_requests_per_config:
            s, cand, m = feasible[0]
            return cand, m, log
        keep = max(1, math.ceil(len(feasible) / eta))
        alive = [c for _, c, _ in feasible[:keep]]
        n_req *= eta
    return None, None, log

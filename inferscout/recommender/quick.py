"""One-command recommendation: `python -m inferscout recommend --workload chat --p95-ttft-ms 500 ...`

Defaults so it runs today, with every non-real input labeled:
- candidates: every model config in data/models x GPUs (t4, l4) x concurrency 1-64
- measurements: SyntheticEvaluator (roofline x fixed factors), unless --results gives real
  Phase 1 summary files
- quality: data/synthetic/quality_drops_synthetic.json, unless --quality-compare gives real
  Phase 2 compare outputs
- prices: data/pricing.yaml (verified public prices); a GPU without a verified price uses the
  synthetic example price and is flagged
"""

import argparse
import json
from pathlib import Path

from inferscout.harness.workloads import PROFILES
from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import MODELS_DIR, load_model
from inferscout.predictor.roofline import predict
from inferscout.recommender.evaluators import ResultsEvaluator, SyntheticEvaluator
from inferscout.recommender.pricing import break_even, load_pricing_yaml, prices_from_yaml, verified_apis
from inferscout.recommender.search import Candidate, Constraints, Workload, search

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_QUALITY = ROOT / "data/synthetic/quality_drops_synthetic.json"
CONCURRENCY = [1, 2, 4, 8, 16, 32, 64]


def workload_for(name: str) -> Workload:
    """Midpoints of the Phase 1 profile's length ranges, e.g. chat = 160 prompt / 192 output tokens."""
    p = PROFILES[name]
    return Workload(name, sum(p.prompt_tokens) // 2, sum(p.output_tokens) // 2)


def model_for_label(label: str, compare_dir: Path) -> str:
    """Model variant name (a data/models/*.json stem) for a Phase 2 run label.

    Compare files name runs by their results folder, e.g. "qwen2.5-0.5b_awq_t4"; the recommender's
    candidates are model variants, e.g. "Qwen2.5-0.5B-Instruct-AWQ". The run's summary.json (in
    <compare dir>/<label>/) records the served model, "Qwen/Qwen2.5-0.5B-Instruct-AWQ".
    """
    known = {p.stem for p in MODELS_DIR.glob("*.json")}
    if label in known:
        return label
    summary = compare_dir / label / "summary.json"
    if not summary.exists():
        raise ValueError(f"quality label '{label}' is not a model variant and {summary} does not exist")
    name = json.loads(summary.read_text())["model"].split("/")[-1]
    if name not in known:
        raise ValueError(f"quality run '{label}' served '{name}', which has no config in {MODELS_DIR}")
    return name


def load_quality(compare_files: list[Path]) -> tuple[dict[str, float], str]:
    """model variant -> accuracy drop in points. Baselines (fp16) have drop 0."""
    if not compare_files:
        d = json.loads(SYNTHETIC_QUALITY.read_text())
        return d["drop_points"], d["source"]
    drops = {}
    for f in compare_files:
        f = Path(f)
        r = json.loads(f.read_text())
        drops[model_for_label(r["label"], f.parent)] = r["drop_points"]
        drops.setdefault(model_for_label(r["baseline_label"], f.parent), 0.0)
    return drops, "measured"


def rejected_lines(log, drops: dict[str, float], max_drop: float) -> list[str]:
    """One line per model variant rejected by the quality gate (the reason is the same at every concurrency)."""
    out, seen = [], set()
    for key, why in log.quality_dropped.items():
        model = key.split(" | ")[0]
        if model in seen:
            continue
        seen.add(model)
        if model in drops:
            out.append(f"  - {model}: accuracy drop {drops[model]:.1f} pts > {max_drop:g} allowed")
        else:
            out.append(f"  - {model}: {why}")
    return out


def usd_per_1k_requests(hourly: float, output_tokens_per_s: float, output_len: int) -> float:
    req_s = output_tokens_per_s / output_len
    return float("inf") if req_s <= 0 else hourly / (req_s * 3600) * 1000


def run(a) -> tuple[str, int]:
    workload = workload_for(a.workload)
    models = a.models or sorted(p.stem for p in MODELS_DIR.glob("*.json"))
    drops, quality_source = load_quality(a.quality_compare)
    verdicts = {m: ("pass" if d <= a.max_quality_drop else "fail") for m, d in drops.items()}
    prices = prices_from_yaml(a.gpus, api_model=a.api)
    constraints = Constraints(ttft_p95_max_s=a.p95_ttft_ms / 1e3 if a.p95_ttft_ms else None,
                              itl_p95_max_s=a.p95_itl_ms / 1e3 if a.p95_itl_ms else None,
                              min_output_tokens_per_s=a.min_tokens_per_s, max_gpu_hourly_usd=a.max_usd_per_hour)
    if a.results:
        files = {}
        for spec in a.results:
            model, gpu, path = spec.split(":", 2)
            files[(model, gpu)] = Path(path)
        evaluator: ResultsEvaluator | SyntheticEvaluator = ResultsEvaluator.from_files(files, workload.name)
        meas_source = "measured"
    else:
        evaluator, meas_source = SyntheticEvaluator(), "synthetic"
    cands = [Candidate(m, g, c) for m in models for g in a.gpus for c in CONCURRENCY]
    best, metrics, log = search(cands, workload, constraints, prices, evaluator, verdicts)

    synthetic_parts = []
    if meas_source == "synthetic" or any(m.get("source") == "synthetic" for m in log.measured.values()):
        synthetic_parts.append("measurements (roofline x fixed factors)")
    if quality_source == "synthetic":
        synthetic_parts.append("quality drops")
    synthetic_parts += [f"{g.upper()} price" for g in a.gpus if prices.gpu_source(g) == "synthetic"]

    out = [f"InferScout recommendation: {workload.name} ({workload.prompt_len} prompt / {workload.output_len} output tokens)",
           f"Limits: TTFT p95 <= {a.p95_ttft_ms} ms, <= ${a.max_usd_per_hour}/GPU-hour, accuracy drop <= {a.max_quality_drop} points"
           + (f", ITL p95 <= {a.p95_itl_ms} ms" if a.p95_itl_ms else "")
           + (f", >= {a.min_tokens_per_s:,.0f} output tokens/s" if a.min_tokens_per_s else ""), ""]
    if synthetic_parts:
        out += ["SYNTHETIC: " + ", ".join(synthetic_parts) + ". Not a real recommendation until these are replaced.", ""]
    rejected = rejected_lines(log, drops, a.max_quality_drop)
    if best is None or metrics is None:
        out.append("No configuration meets the limits.")
        if rejected:
            out += ["", "Rejected by the quality gate:", *rejected]
        failed = sum(1 for rnd in log.rounds for s in rnd["scores"].values() if s == float("inf"))
        out += ["", f"Search: {len(cands)} candidates; {len(log.quality_dropped)} failed quality, "
                f"{len(log.budget_dropped)} over budget, {len(log.pruned)} pruned by the predictor, "
                f"{failed} measured results broke a latency/throughput limit."]
        return "\n".join(out), 1

    def describe(tag, cand, m):
        hourly = prices.gpu_hourly(cand.gpu)
        return [f"{tag}: {cand.model} on {cand.gpu.upper()}, concurrency {cand.concurrency}",
                f"    TTFT p95 {1e3 * m['ttft_p95_s']:.1f} ms | ITL p95 {1e3 * m['itl_p95_s']:.2f} ms | "
                f"{m['output_tokens_per_s']:,.0f} output tok/s | accuracy drop {drops.get(cand.model, float('nan')):.1f} pts",
                f"    ${usd_per_1k_requests(hourly, m['output_tokens_per_s'], workload.output_len):.4f} per 1k requests at full load "
                f"(${hourly:.2f}/h, price {prices.gpu_source(cand.gpu)})"]

    out += describe("Pick", best, metrics)
    all_scores = {}
    for rnd in log.rounds:
        all_scores.update(rnd["scores"])
    others = sorted((s, k) for k, s in all_scores.items()
                    if s != float("inf") and k.split(" | ")[:2] != [best.model, best.gpu])
    if others:
        k = others[0][1]
        model, gpu, c = k.split(" | ")
        out += describe("Runner-up (different model or GPU)", Candidate(model, gpu, int(c.removeprefix("c="))), log.measured[k])

    if rejected:
        out += ["", "Rejected by the quality gate:", *rejected]

    pred = predict(load_model(best.model), load_gpu(best.gpu), workload.prompt_len, workload.output_len, best.concurrency)
    out += ["", "Why (bottleneck):", *[f"  - {e}" for e in pred.explanations]]
    ratio = metrics["itl_p95_s"] / pred.itl_p50_s
    if ratio > 1.5:
        out.append(f"  - Measured ITL p95 is {ratio:.1f}x the roofline floor: ~{100 * (1 - 1 / ratio):.0f}% of each decode step "
                   "is overhead (launches, scheduling, sampling, HTTP), not memory or math.")

    out += ["", f"Break-even vs APIs (one always-on {best.gpu.upper()}, {prices.gpu_source(best.gpu)}):"]
    req_s = metrics["output_tokens_per_s"] / workload.output_len
    for api in verified_apis(load_pricing_yaml()):
        be = break_even(prices.with_api(api), best.gpu, req_s, workload.prompt_len, workload.output_len)
        out.append(f"  - {be['api_name']} (${api['input_usd_per_million']}/${api['output_usd_per_million']} per 1M in/out, "
                   f"checked {api['date_checked']}): "
                   + (f"self-hosting is cheaper above {be['break_even_requests_per_month']:,.0f} requests/month "
                      f"({be['break_even_requests_per_month'] / 2_628_000:.2f} req/s average)"
                      if be["break_even_reachable_on_one_gpu"] else
                      f"never on one GPU (${be['selfhost_cost_per_request_full_load_usd'] * 1000:.4f} vs "
                      f"${be['api_cost_per_request_usd'] * 1000:.4f} per 1k requests at full load)"))
    out.append("  (These APIs serve different, mostly larger models: break-even assumes their answers are good enough for "
               "your task. Phase 2 quality is measured only for the self-hosted models.)")
    out += ["", f"Search: {len(cands)} candidates; {len(log.quality_dropped)} failed quality, {len(log.budget_dropped)} over budget, "
            f"{len(log.pruned)} pruned by the predictor without GPU time; {log.requests_sent:,} requests measured "
            f"in {len(log.rounds)} successive-halving rounds."]
    return "\n".join(out), 0


def add_parser(sub):
    p = sub.add_parser("recommend", help="recommend a serving config", description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workload", choices=sorted(PROFILES), default="chat")
    p.add_argument("--p95-ttft-ms", type=float, required=True)
    p.add_argument("--p95-itl-ms", type=float)
    p.add_argument("--min-tokens-per-s", type=float)
    p.add_argument("--max-usd-per-hour", type=float, required=True)
    p.add_argument("--max-quality-drop", type=float, required=True, help="percentage points vs fp16")
    p.add_argument("--gpus", nargs="+", default=["t4", "l4"])
    p.add_argument("--models", nargs="+", help="default: every config in data/models")
    p.add_argument("--api", help="API model for the main break-even (default: first verified in pricing.yaml)")
    p.add_argument("--results", nargs="+", help="real Phase 1 summaries as model:gpu:path/summary.jsonl")
    p.add_argument("--quality-compare", nargs="+", type=Path, default=[], help="Phase 2 compare JSON files")
    p.set_defaults(func=lambda a: run(a))
    return p

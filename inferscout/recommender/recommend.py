"""Recommend a serving config from a JSON spec, with the reasons behind it.

    python -m inferscout.recommender.recommend examples/recommend_synthetic.json

Spec keys: workload {name, prompt_len, output_len}; models; gpus; concurrency; constraints
{ttft_p95_max_ms, itl_p95_max_ms, min_output_tokens_per_s, max_gpu_hourly_usd,
allow_missing_quality, allow_inconclusive_quality}; quality {model variant: Phase 2 verdict};
prices (path to a price JSON); evaluator {type: synthetic | results, files: [{model, gpu, path}]};
search {eta, start_requests, max_requests_per_config, max_gpu_seconds}.
"""

import argparse
import json
from pathlib import Path

from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.roofline import predict
from inferscout.recommender.evaluators import ResultsEvaluator, SyntheticEvaluator
from inferscout.recommender.pricing import Prices, break_even, cost_per_million_output_tokens
from inferscout.recommender.search import Candidate, Constraints, Workload, search

ROOT = Path(__file__).resolve().parents[2]


def _path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() or q.exists() else ROOT / q


def build(spec: dict):
    w = spec["workload"]
    workload = Workload(w["name"], int(w["prompt_len"]), int(w["output_len"]))
    c = spec.get("constraints", {})
    ms = lambda k: None if c.get(k) is None else c[k] / 1e3  # noqa: E731
    constraints = Constraints(ttft_p95_max_s=ms("ttft_p95_max_ms"), itl_p95_max_s=ms("itl_p95_max_ms"),
                              min_output_tokens_per_s=c.get("min_output_tokens_per_s"),
                              max_gpu_hourly_usd=c.get("max_gpu_hourly_usd"),
                              allow_missing_quality=c.get("allow_missing_quality", False),
                              allow_inconclusive_quality=c.get("allow_inconclusive_quality", True))
    cands = [Candidate(m, g, cc) for m in spec["models"] for g in spec["gpus"] for cc in spec["concurrency"]]
    prices = Prices.load(_path(spec["prices"]))
    ev = spec.get("evaluator", {"type": "synthetic"})
    evaluator: SyntheticEvaluator | ResultsEvaluator
    if ev["type"] == "synthetic":
        evaluator = SyntheticEvaluator(ev.get("latency_factor", 2.0), ev.get("throughput_factor", 0.5))
    elif ev["type"] == "results":
        evaluator = ResultsEvaluator.from_files({(f["model"], f["gpu"]): _path(f["path"]) for f in ev["files"]}, workload.name)
    else:
        raise ValueError(f"unknown evaluator type {ev['type']!r} (live harness runs are driven from Python, see evaluators.py)")
    return workload, constraints, cands, prices, evaluator


def recommend(spec: dict) -> dict:
    workload, constraints, cands, prices, evaluator = build(spec)
    s = spec.get("search", {})
    best, metrics, log = search(cands, workload, constraints, prices, evaluator, spec.get("quality", {}),
                                eta=s.get("eta", 2), start_requests=s.get("start_requests", 16),
                                max_requests_per_config=s.get("max_requests_per_config", 256),
                                max_gpu_seconds=s.get("max_gpu_seconds"))
    out = {"workload": workload.__dict__, "price_source": prices.source, "search": log.to_dict(),
           "recommendation": None}
    if best is None or metrics is None:
        return out
    pred = predict(load_model(best.model), load_gpu(best.gpu), workload.prompt_len, workload.output_len, best.concurrency)
    why = list(pred.explanations)
    ratio = metrics["itl_p95_s"] / pred.itl_p50_s if pred.itl_p50_s else None
    if ratio is not None and ratio > 1.5:
        why.append(f"Measured ITL p95 is {ratio:.1f}x the roofline floor ({1e3 * pred.itl_p50_s:.2f} ms): about "
                   f"{100 * (1 - 1 / ratio):.0f}% of each decode step goes to something other than reading weights/KV "
                   "or math (kernel launches, scheduling, sampling, HTTP).")
    gpu_req_s = metrics["output_tokens_per_s"] / workload.output_len
    out["recommendation"] = {
        "candidate": best.__dict__,
        "measured": metrics,
        "cost_per_million_output_tokens_usd": cost_per_million_output_tokens(prices.gpu_hourly(best.gpu), metrics["output_tokens_per_s"]),
        "quality_verdict": spec.get("quality", {}).get(best.model, "not evaluated"),
        "prediction": pred.to_dict(),
        "explanations": why,
        "break_even": break_even(prices, best.gpu, gpu_req_s, workload.prompt_len, workload.output_len),
    }
    return out


def to_markdown(r: dict) -> str:
    w = r["workload"]
    lines = [f"# Recommendation: {w['name']} ({w['prompt_len']} prompt / {w['output_len']} output tokens)", ""]
    log = r["search"]
    rec = r["recommendation"]
    sources = sorted({m.get("source", "?") for m in [rec["measured"]]} if rec else set())
    if "synthetic" in sources or r["price_source"] == "synthetic":
        lines += ["> **SYNTHETIC:** measurements and/or prices in this report are synthetic example values, not real results.", ""]
    if rec is None:
        lines.append("**No configuration meets the constraints.**")
    else:
        c, m = rec["candidate"], rec["measured"]
        lines += [
            f"**{c['model']} on {c['gpu'].upper()} at concurrency {c['concurrency']}**",
            "",
            f"- Measured ({m['source']}): TTFT p95 {1e3 * m['ttft_p95_s']:.1f} ms, ITL p95 {1e3 * m['itl_p95_s']:.2f} ms, "
            f"{m['output_tokens_per_s']:,.0f} output tokens/s",
            f"- Cost: ${rec['cost_per_million_output_tokens_usd']:.4f} per 1M output tokens at full load "
            f"(price source: {r['price_source']})",
            f"- Quality: {rec['quality_verdict']}",
            "",
            "## Why", "",
            *[f"- {e}" for e in rec["explanations"]],
            "", "## Self-host vs API", "", rec["break_even"]["statement"],
        ]
    lines += ["", "## Search", "",
              f"- Requests sent: {log['requests_sent']:,}; GPU time: {log['gpu_seconds']:,.0f} s"
              + (" (stopped by the GPU-time budget)" if log["stopped_by_budget"] else "")]
    for title, d in (("Dropped by quality gate", log["quality_dropped"]), ("Dropped by hourly budget", log["budget_dropped"]),
                     ("Pruned by predictor (no GPU time spent)", log["pruned"])):
        if d:
            lines += [f"- {title}: {len(d)}", *[f"  - {k}: {v}" for k, v in sorted(d.items())]]
    for i, rnd in enumerate(log["rounds"], 1):
        ranked = ", ".join(f"{k} (${v:.4f}/1M)" if v != float("inf") else f"{k} (fails)" for k, v in rnd["scores"].items())
        lines.append(f"- Round {i}, {rnd['requests_per_config']} requests each: {ranked}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path)
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = p.parse_args(argv)
    r = recommend(json.loads(a.spec.read_text()))
    print(json.dumps(r, indent=2, default=str) if a.json else to_markdown(r))
    return 0 if r["recommendation"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

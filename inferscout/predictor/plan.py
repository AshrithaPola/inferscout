"""Predictions for a planned set of sweeps on a GPU, written down before the run.

    inferscout predict-plan --model Qwen2.5-0.5B-Instruct --gpu l4 --calibration t4:fp16 \
        --json experiments/phase5/predictions/l4_qwen2.5-0.5b_fp16.json

For every (workload, concurrency) the harness will run (PLANNED_SWEEPS: the same levels and
request counts as the T4 runs, so T4 and L4 line up row for row), two predictions:

- floor: the pure roofline on this GPU, no fitted constants. Latencies can only be higher and
  throughput only lower, unless the GPU beats its fingerprint (or its spec sheet, before it has a
  fingerprint).
- simulator: the continuous-batching simulator with constants fitted on another GPU's runs
  (--calibration, e.g. t4:fp16), carried over unchanged. This is an explicit ASSUMPTION: the step
  overhead (2.25 ms on the T4) is host-side work (Python scheduling, kernel launches), so it may
  carry over to a similar host, but the prefill attention efficiency (2.75% of the sustained matmul
  rate on the T4) depends on the attention kernel, and the L4 can run kernels the T4 cannot. Its
  error is the T4-to-L4 transfer error, which is what Phase 5 measures.

The GPU's numbers come from its fingerprint if one is committed, else from the spec sheet ("spec,
not measured"); the output records which.
"""

import argparse
import json
from datetime import date
from pathlib import Path

from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.roofline import predict
from inferscout.predictor.simulator import CostModel, engine_for, predict_levels

# (workload, concurrency levels, requests per level): the T4 sweeps in experiments/phase1/results/.
PLANNED_SWEEPS = [("chat", [1, 4, 16], 64), ("rag", [1, 4], 32), ("batch", [32], 128)]


def predict_plan(model: str, gpu_name: str, calibration: tuple[str, str], gpu_memory_utilization: float = 0.85,
                 sweeps=None) -> dict:
    m, gpu = load_model(model), load_gpu(gpu_name)
    cost = CostModel.calibrated(*calibration)
    eng = engine_for(m, gpu, gpu_memory_utilization)
    rows = []
    from inferscout.harness.workloads import PROFILES, generate_requests
    for wl, levels, n in sweeps or PLANNED_SWEEPS:
        reqs = generate_requests(PROFILES[wl], n)
        p_len = round(sum(r.prompt_len for r in reqs) / n)
        o_len = round(sum(r.max_tokens for r in reqs) / n)
        sims = {r["concurrency"]: r["simulated"] for r in predict_levels(m, gpu, cost, eng, wl, concurrency=levels,
                                                                          num_requests=n)}
        for c in levels:
            f = predict(m, gpu, p_len, o_len, c, gpu_memory_utilization=gpu_memory_utilization)
            s = sims[c]
            rows.append({
                "workload": wl, "concurrency": c, "num_requests": n, "mean_prompt_len": p_len, "mean_output_len": o_len,
                "floor": {"ttft_s": f.ttft_s, "itl_p50_s": f.itl_p50_s, "output_tokens_per_s": f.output_tokens_per_s},
                "simulator": {"ttft_p50_s": s["ttft_s"]["p50"], "ttft_p95_s": s["ttft_s"]["p95"],
                              "itl_p50_s": s["itl_s"]["p50"], "itl_p95_s": s["itl_s"]["p95"],
                              "output_tokens_per_s": s["output_tokens_per_s"]},
            })
    return {"source": "prediction, not measured", "model": m.name, "gpu": gpu.name, "gpu_source": gpu.source,
            "calibration_from": f"{calibration[0]}:{calibration[1]} (carried over unchanged: ASSUMPTION)",
            "cost_model": cost.__dict__, "kv_capacity_tokens": eng.kv_capacity_tokens,
            "gpu_memory_utilization": gpu_memory_utilization, "levels": rows}


def plan_markdown(pred: dict, measured_ref: dict | None = None, ref_name: str = "T4 measured") -> str:
    """Table of floor and simulator predictions; with measured_ref (summary rows keyed by
    (workload, concurrency)), adds the reference run's values and the predicted ratio."""
    head = ["workload", "C", "floor TTFT / ITL (ms)", "floor tok/s", "sim TTFT p50 / p95 (ms)", "sim ITL p50 (ms)",
            "sim tok/s"]
    if measured_ref:
        head += [f"{ref_name} ITL p50 (ms)", f"{ref_name} tok/s", "sim tok/s ratio"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in pred["levels"]:
        f, s = r["floor"], r["simulator"]
        cells = [r["workload"], str(r["concurrency"]), f"{1e3 * f['ttft_s']:.1f} / {1e3 * f['itl_p50_s']:.2f}",
                 f"{f['output_tokens_per_s']:,.0f}", f"{1e3 * s['ttft_p50_s']:.1f} / {1e3 * s['ttft_p95_s']:.1f}",
                 f"{1e3 * s['itl_p50_s']:.2f}", f"{s['output_tokens_per_s']:,.0f}"]
        if measured_ref:
            ref = measured_ref.get((r["workload"], r["concurrency"]))
            if ref:
                cells += [f"{1e3 * ref['itl_s']['p50']:.2f}", f"{ref['output_tokens_per_s']:,.0f}",
                          f"{s['output_tokens_per_s'] / ref['output_tokens_per_s']:.2f}x"]
            else:
                cells += ["-", "-", "-"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--gpu", default="l4", help="l4 (fingerprint if committed, else spec), l4-spec, or a fingerprint path")
    p.add_argument("--calibration", default="t4:fp16", help="gpu:label of the constants to carry over")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--compare", type=Path, help="a measured summary.jsonl to put next to the predictions")
    p.add_argument("--json", type=Path, help="write the predictions here")
    a = p.parse_args(argv)
    gpu_key, _, label = a.calibration.partition(":")
    pred = predict_plan(a.model, a.gpu, (gpu_key, label), a.gpu_memory_utilization)
    pred["predicted_on"] = date.today().isoformat()
    ref = None
    if a.compare:
        from inferscout.harness.metrics import is_closed_loop
        rows = [json.loads(x) for x in a.compare.read_text().splitlines() if x.strip()]
        ref = {(r["workload"], r["concurrency"]): r for r in rows if is_closed_loop(r) and r.get("num_ok")}
    print(f"PREDICTION (not measured): {pred['model']} on {pred['gpu']} ({pred['gpu_source']}); simulator constants "
          f"from {pred['calibration_from']}; KV capacity {pred['kv_capacity_tokens']:,} tokens\n")
    print(plan_markdown(pred, ref))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(pred, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

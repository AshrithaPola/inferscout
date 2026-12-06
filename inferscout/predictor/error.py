"""Compare roofline predictions with Phase 1 measurements and report the error.

    python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl \
        --model Qwen2.5-0.5B-Instruct --gpu t4 [--calibrate]

For each summary row (one workload x concurrency), the prediction uses the run's mean prompt and
output lengths. Error = (predicted - measured) / measured: negative means the model is too
optimistic. The roofline is a floor, so expect negative errors until per-step overhead is
calibrated (--calibrate fits it from the same data: then the error is in-sample and says so).

--calibrate also fits the TTFT model (inferscout/predictor/ttft.py) from the concurrency-1 requests
in the requests.jsonl next to the summary. Its concurrency > 1 TTFT rows are then out-of-sample for
the queueing part. --prefill-from <requests.jsonl> fits the TTFT model on another run instead.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from inferscout.harness.metrics import is_closed_loop
from inferscout.predictor.gpu import GPU, load_gpu
from inferscout.predictor.model import ModelArch, load_model
from inferscout.predictor.roofline import calibrate_step_overhead, predict
from inferscout.predictor.ttft import PrefillCalibration, fit_prefill, ttft_samples

# (prediction attribute, summary path) pairs that are compared.
METRICS = [
    ("ttft_s", ("ttft_s", "p50")),
    ("itl_p50_s", ("itl_s", "p50")),
    ("tpot_s", ("tpot_s", "mean")),
    ("output_tokens_per_s", ("output_tokens_per_s",)),
]


def _get(d: Any, path: tuple) -> Any:
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def mean_lengths(row: dict) -> tuple[int, int]:
    n = row["num_ok"]
    if n == 0:
        raise ValueError("row has no successful requests")
    p = row.get("prompt_tokens_total", 0) / n
    o = row["output_tokens_total"] / n
    return max(1, round(p)), max(1, round(o))


def load_summary(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def error_table(rows: list[dict], m: ModelArch, gpu: GPU, step_overhead_s: float = 0.0,
                prefill_calibration: PrefillCalibration | None = None) -> list[dict]:
    table = []
    for row in rows:
        if row.get("num_ok", 0) == 0 or not is_closed_loop(row):
            continue
        p_len, o_len = mean_lengths(row)
        pred = predict(m, gpu, p_len, o_len, row["concurrency"], step_overhead_s,
                       prefill_calibration=prefill_calibration)
        entry = {"workload": row.get("workload"), "concurrency": row["concurrency"],
                 "prompt_len": p_len, "output_len": o_len, "source": row.get("source", "measured")}
        for attr, path in METRICS:
            measured = _get(row, path)
            predicted = getattr(pred, attr)
            entry[attr] = {"predicted": predicted, "measured": measured,
                           "rel_error": (predicted - measured) / measured if measured else None}
        table.append(entry)
    return table


def mean_abs_rel_error(table: list[dict]) -> dict:
    out = {}
    for attr, _ in METRICS:
        errs = [abs(e[attr]["rel_error"]) for e in table if e[attr]["rel_error"] is not None]
        out[attr] = sum(errs) / len(errs) if errs else None
    return out


def to_markdown(table: list[dict], mare: dict, header: str = "") -> str:
    def ms(x):
        return "-" if x is None else f"{1e3 * x:.2f}"

    lines = [header, "", "| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | "
             "TPOT pred / meas (ms) | out tok/s pred / meas |", "|---|---|---|---|---|---|"]
    for e in table:
        cells = []
        for attr, _ in METRICS:
            d = e[attr]
            err = "" if d["rel_error"] is None else f" ({100 * d['rel_error']:+.0f}%)"
            if attr == "output_tokens_per_s":
                cells.append(f"{d['predicted']:,.0f} / {d['measured'] or 0:,.0f}{err}")
            else:
                cells.append(f"{ms(d['predicted'])} / {ms(d['measured'])}{err}")
        lines.append(f"| {e['workload']} | {e['concurrency']} | " + " | ".join(cells) + " |")
    lines += ["", "Mean absolute relative error: " + ", ".join(
        f"{k} {'-' if v is None else f'{100 * v:.0f}%'}" for k, v in mare.items())]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--gpu", default="t4")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--calibrate", action="store_true",
                   help="fit per-step overhead from this data's lowest-concurrency rows (in-sample)")
    g.add_argument("--step-overhead-ms", type=float, help="apply a fixed per-step overhead, e.g. one "
                   "fitted on another run (out-of-sample)")
    p.add_argument("--prefill-from", type=Path, help="fit the TTFT model on this requests.jsonl's "
                   "concurrency-1 requests (e.g. another model's run: out-of-sample)")
    a = p.parse_args(argv)
    m, gpu = load_model(a.model), load_gpu(a.gpu)
    rows = [r for r in load_summary(a.summary) if r.get("num_ok") and is_closed_loop(r)]
    overhead, note = 0.0, ""
    if a.calibrate:
        overhead = calibrate_step_overhead(m, gpu, [(*mean_lengths(r), r["concurrency"], r["itl_s"]["p50"]) for r in rows])
        note = " (calibrated in-sample)"
    elif a.step_overhead_ms is not None:
        overhead, note = a.step_overhead_ms / 1e3, " (given)"
    cal, cal_note = None, ""
    req_path = a.prefill_from or (a.summary.parent / "requests.jsonl" if a.calibrate else None)
    if a.prefill_from and not a.prefill_from.exists():
        p.error(f"{a.prefill_from} does not exist")
    if req_path is not None and req_path.exists():
        cal = fit_prefill(m, gpu, ttft_samples(req_path), source=str(req_path))
        where = "another run" if a.prefill_from else "this run's c=1 requests"
        cal_note = (f"; TTFT model fitted on {where}: fixed {1e3 * cal.fixed_s:.2f} ms, "
                    f"prefill efficiency {cal.efficiency:.3f} ({cal.n_samples} requests)")
    table = error_table(rows, m, gpu, overhead, cal)
    sources = sorted({e["source"] for e in table})
    header = (f"Prediction error: {m.name} on {gpu.name} ({gpu.source}); data source: {', '.join(sources)}; "
              f"step overhead {1e3 * overhead:.2f} ms{note}{cal_note}")
    print(to_markdown(table, mean_abs_rel_error(table), header))
    if any(r.get("source") != "synthetic" and not r.get("prompts_fresh_per_level") for r in rows):
        print("\nCaveat: this run reused the same prompts at every concurrency level, and vLLM's prefix "
              "cache was on, so TTFT after a workload's first level (and of its first warm-up-sized "
              "requests) can be from cached prompts. Treat those TTFT values as too low.")


if __name__ == "__main__":
    main()

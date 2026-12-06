"""Build the comparison tables and a write-up draft from whatever result files exist.

    python -m inferscout.report.writeup --out docs/writeup-draft.md \
        --fingerprint experiments/phase0/results/fingerprint_tesla_t4.json \
        --fingerprint experiments/phase0/results/fingerprint_nvidia_l4.json \
        --serving t4=experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl \
        --serving l4=experiments/phase1/results/qwen2.5-0.5b_fp16_l4/summary.jsonl \
        --quality experiments/phase2/compare_awq.json --recommendation recommendation.md

Every section is optional: a missing input becomes "Not measured yet." instead of a number.
Any input marked "source": "synthetic" puts a SYNTHETIC warning at the top of the draft.
"""

import argparse
import json
from pathlib import Path

from inferscout.fingerprint.specs import lookup
from inferscout.harness.metrics import is_closed_loop

GIB = 2**30


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _pct(a, b):
    return "-" if a is None or not b else f"{100 * a / b:.0f}%"


def fingerprint_table(fps: list[dict]) -> str:
    """One row per quantity, measured vs spec for each GPU."""
    if not fps:
        return "Not measured yet."
    head = "| Quantity | " + " | ".join(f"{fp['gpu_name']} measured | spec | measured/spec" for fp in fps) + " |"
    sep = "|---|" + "---|---|---|" * len(fps)
    rows = []
    for label, key, spec_key, scale, fmt in [
        ("fp16 TFLOPS, sustained", "sustained_fp16_tflops", "fp16_tflops", 1, "{:.2f}"),
        ("fp16 TFLOPS, burst", "burst_fp16_tflops", "fp16_tflops", 1, "{:.2f}"),
        ("fp32 TFLOPS, sustained", "sustained_fp32_tflops", "fp32_tflops", 1, "{:.2f}"),
        ("Memory bandwidth, GB/s", "memory_bandwidth_gbps", "bandwidth_gbps", 1, "{:.1f}"),
        ("Memory visible to CUDA, GiB", "total_memory_bytes", "memory_bytes", GIB, "{:.2f}"),
        ("Usable by tensors, GiB", "usable_memory_bytes", "memory_bytes", GIB, "{:.2f}"),
    ]:
        cells = []
        for fp in fps:
            spec = (lookup(fp["gpu_name"]) or {}).get(spec_key)
            m = fp.get(key)
            mv = None if m is None else m / scale
            sv = None if spec is None else spec / scale
            cells.append(f"{'-' if mv is None else fmt.format(mv)} | {'-' if sv is None else fmt.format(sv)} | {_pct(mv, sv)}")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    ridge = []
    for fp in fps:
        if fp.get("sustained_fp16_tflops") and fp.get("memory_bandwidth_gbps"):
            ridge.append(f"{fp['gpu_name']}: {fp['sustained_fp16_tflops'] * 1e3 / fp['memory_bandwidth_gbps']:.0f} FLOPs/byte")
    notes = ["", "Spec values are \"spec, not measured\" (see `inferscout/fingerprint/specs.py` for sources)."]
    if ridge:
        notes.append("Sustained ridge point: " + "; ".join(ridge) + ".")
    return "\n".join([head, sep, *rows, *notes])


def serving_comparison(a_name: str, a_rows: list[dict], b_name: str, b_rows: list[dict],
                       prices: dict[str, float] | None = None) -> str:
    """Rows matched on (workload, concurrency). Ratio = b / a (e.g. L4 / T4)."""
    a = {(r["workload"], r["concurrency"]): r for r in a_rows if r.get("num_ok") and is_closed_loop(r)}
    b = {(r["workload"], r["concurrency"]): r for r in b_rows if r.get("num_ok") and is_closed_loop(r)}
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return "Not measured yet (no matching workload/concurrency rows on both GPUs)."
    A, B = a_name.upper(), b_name.upper()
    lines = [f"| workload | C | TTFT p95 {A} / {B} (ms) | ITL p95 {A} / {B} (ms) | out tok/s {A} / {B} | {B}/{A} throughput |"
             + (f" $/1M tok {A} / {B} |" if prices else ""),
             "|---|---|---|---|---|---|" + ("---|" if prices else "")]
    for k in keys:
        ra, rb = a[k], b[k]
        ta, tb = ra["output_tokens_per_s"], rb["output_tokens_per_s"]
        line = (f"| {k[0]} | {k[1]} | {1e3 * ra['ttft_s']['p95']:.1f} / {1e3 * rb['ttft_s']['p95']:.1f} | "
                f"{1e3 * ra['itl_s']['p95']:.2f} / {1e3 * rb['itl_s']['p95']:.2f} | {ta:,.0f} / {tb:,.0f} | {tb / ta:.2f}x |")
        if prices:
            ca = prices[a_name] / (ta * 3600) * 1e6
            cb = prices[b_name] / (tb * 3600) * 1e6
            line += f" {ca:.4f} / {cb:.4f} |"
        lines.append(line)
    return "\n".join(lines)


def is_synthetic(obj) -> bool:
    if isinstance(obj, dict):
        return obj.get("source") == "synthetic" or any(is_synthetic(v) for v in obj.values())
    if isinstance(obj, list):
        return any(is_synthetic(v) for v in obj)
    return False


def build_writeup(fingerprints: list[dict], serving: dict[str, list[dict]], quality: list[dict],
                  recommendation_md: str | None, prices: dict[str, float] | None = None,
                  price_source: str | None = None) -> str:
    synthetic = (is_synthetic(fingerprints) or is_synthetic(serving) or is_synthetic(quality)
                 or price_source == "synthetic" or bool(recommendation_md and "SYNTHETIC" in recommendation_md))
    out = ["# InferScout: results write-up (draft, generated)", ""]
    if synthetic:
        out += ["> **SYNTHETIC DATA PRESENT:** at least one input is synthetic. Do not publish these numbers.", ""]
    out += ["## 1. Hardware fingerprint: spec vs measured", "", fingerprint_table(fingerprints), ""]
    out += ["## 2. Serving benchmarks", ""]
    names = list(serving)
    if len(names) >= 2:
        out.append(serving_comparison(names[0], serving[names[0]], names[1], serving[names[1]], prices))
        if prices:
            out += ["", f"Prices from: {price_source or 'unknown'}."]
    elif len(names) == 1:
        out.append(f"Only {names[0].upper()} measured; comparison needs a second GPU.")
    else:
        out.append("Not measured yet.")
    out += ["", "## 3. Quality vs fp16 baseline", ""]
    if quality:
        out += ["| candidate | baseline acc | candidate acc | drop (points, 95% CI) | McNemar p | verdict |", "|---|---|---|---|---|---|"]
        for q in quality:
            lo, hi = q["drop_ci95_points"]
            out.append(f"| {q.get('label', '?')} | {100 * q['baseline_accuracy']:.1f}% | {100 * q['candidate_accuracy']:.1f}% | "
                       f"{q['drop_points']:.1f} ({lo:.1f} to {hi:.1f}) | {q['mcnemar_p']:.3f} | {q['verdict']} |")
    else:
        out.append("Not measured yet.")
    out += ["", "## 4. Recommendation", "", recommendation_md.strip() if recommendation_md else "Not produced yet."]
    out += ["", "## 5. Prediction error", "",
            "Generate with `python -m inferscout.predictor.error <summary.jsonl> --model <model> --gpu <gpu>` and paste here.",
            "", "## 6. Lessons learned", "", "_To write by hand after the runs._"]
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fingerprint", type=Path, action="append", default=[])
    p.add_argument("--serving", action="append", default=[], help="gpu=path/to/summary.jsonl")
    p.add_argument("--quality", type=Path, action="append", default=[], help="JSON output of inferscout.quality.compare")
    p.add_argument("--recommendation", type=Path, help="markdown output of inferscout.recommender.recommend")
    p.add_argument("--prices", type=Path, help="price JSON (gpu_hourly_usd)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    fps = [json.loads(f.read_text()) for f in a.fingerprint if f.exists()]
    serving = {}
    for s in a.serving:
        name, _, path = s.partition("=")
        if Path(path).exists():
            serving[name] = _load_jsonl(Path(path))
    quality = [json.loads(q.read_text()) for q in a.quality if q.exists()]
    rec = a.recommendation.read_text() if a.recommendation and a.recommendation.exists() else None
    prices = price_source = None
    if a.prices:
        d = json.loads(a.prices.read_text())
        prices, price_source = {k.lower(): v for k, v in d["gpu_hourly_usd"].items()}, d.get("source")
    a.out.write_text(build_writeup(fps, serving, quality, rec, prices, price_source))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

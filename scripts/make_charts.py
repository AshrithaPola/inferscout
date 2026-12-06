"""Make PNG charts from InferScout results.

    python scripts/make_charts.py --synthetic                      # demo charts -> charts/synthetic/
    python scripts/make_charts.py --out charts/phase1 \
        --summary "fp16 T4=experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl" \
        --summary "AWQ T4=experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl" \
        --predict "fp16 T4=Qwen2.5-0.5B-Instruct:t4" --predict "AWQ T4=Qwen2.5-0.5B-Instruct-AWQ:t4" \
        --quality experiments/phase2/results/awq_vs_fp16_compare.json --workload chat

Charts: latency vs concurrency (TTFT p95 and ITL p95 as two panels, never two y-axes), throughput
vs concurrency, predicted vs measured ITL, accuracy per quantization setting. Each PNG gets a
JSON file with the plotted numbers next to it. Any synthetic input puts "SYNTHETIC DATA - not
measured" in every title and across the plot, and --synthetic only ever writes under a folder
named synthetic/.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from inferscout.harness.metrics import is_closed_loop  # noqa: E402
from inferscout.predictor.gpu import load_gpu  # noqa: E402
from inferscout.predictor.model import load_model  # noqa: E402
from inferscout.predictor.roofline import predict  # noqa: E402
from inferscout.quality.stats import wilson_interval  # noqa: E402

# Categorical slots in fixed order (validated: CVD and normal-vision separation pass on white).
# Orange/aqua/yellow are below 3:1 contrast on white, so every series is also direct-labeled and has
# its own marker shape.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
TEXT, TEXT_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SYNTH_LABEL = "SYNTHETIC DATA - not measured"


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(which="both", colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, text, synthetic):
    fig.suptitle(text + (f"\n{SYNTH_LABEL}" if synthetic else ""), color=TEXT, fontsize=12, x=0.02, ha="left")
    if synthetic:
        fig.text(0.5, 0.45, "SYNTHETIC", fontsize=60, color="#000000", alpha=0.06, ha="center", va="center", rotation=25)


def _save(fig, out: Path, name: str, data: dict, synthetic: bool):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    (out / f"{name}.json").write_text(json.dumps({"source": "synthetic" if synthetic else "measured", **data}, indent=2))
    return out / f"{name}.png"


def _end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)


def chart_latency(series: dict, out: Path, synthetic: bool) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, label in ((axes[0], "ttft_p95_ms", "TTFT p95 (ms)"), (axes[1], "itl_p95_ms", "ITL p95 (ms)")):
        _style(ax)
        for i, (name, rows) in enumerate(series.items()):
            xs = [r["concurrency"] for r in rows]
            ys = [r[key] for r in rows]
            ax.plot(xs, ys, color=SERIES_COLORS[i], marker=MARKERS[i], markersize=6, linewidth=2, label=name)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("Concurrency (requests in flight)", color=TEXT_2)
        ax.set_ylabel(label, color=TEXT_2)
        ax.set_ylim(bottom=0)
    # Lines cross and end close together, so end labels would collide: one shared legend above both
    # panels instead; marker shapes repeat the identity for colorblind and low-contrast reading.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper right", ncol=len(labels), bbox_to_anchor=(0.98, 0.98))
    _title(fig, "Latency vs concurrency", synthetic)
    return _save(fig, out, "latency_vs_concurrency", {"series": series}, synthetic)


def chart_throughput(series: dict, out: Path, synthetic: bool) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    _style(ax)
    for i, (name, rows) in enumerate(series.items()):
        xs = [r["concurrency"] for r in rows]
        ys = [r["output_tokens_per_s"] for r in rows]
        ax.plot(xs, ys, color=SERIES_COLORS[i], marker=MARKERS[i], markersize=6, linewidth=2, label=name)
        _end_label(ax, xs[-1], ys[-1], f"{name}: {ys[-1]:,.0f}")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Concurrency (requests in flight)", color=TEXT_2)
    ax.set_ylabel("Output tokens/s (all requests)", color=TEXT_2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _title(fig, "Throughput vs concurrency", synthetic)
    return _save(fig, out, "throughput_vs_concurrency", {"series": series}, synthetic)


def chart_pred_vs_meas(points: dict, out: Path, synthetic: bool) -> Path:
    """points: name -> list of {concurrency, predicted_ms, measured_ms}."""
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    _style(ax)
    allv = [v for pts in points.values() for p in pts for v in (p["predicted_ms"], p["measured_ms"])]
    lo, hi = min(allv) * 0.8, max(allv) * 1.25
    ax.plot([lo, hi], [lo, hi], color=TEXT_2, linewidth=1, linestyle="--")
    ax.annotate("prediction = measurement", (hi, hi), xytext=(-4, -14), textcoords="offset points", ha="right",
                fontsize=8, color=TEXT_2)
    for i, (name, pts) in enumerate(points.items()):
        ax.scatter([p["predicted_ms"] for p in pts], [p["measured_ms"] for p in pts], s=48, color=SERIES_COLORS[i],
                   marker=MARKERS[i], edgecolors="white", linewidths=1.5, label=name, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(plain)
        axis.set_minor_formatter(plain)
    ax.set_xlabel("Predicted ITL, roofline floor (ms)", color=TEXT_2)
    ax.set_ylabel("Measured ITL p50 (ms)", color=TEXT_2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _title(fig, "Predicted vs measured inter-token latency\n(points above the line: slower than the roofline floor)", synthetic)
    return _save(fig, out, "predicted_vs_measured", {"points": points}, synthetic)


def chart_accuracy(rows: list[dict], out: Path, synthetic: bool) -> Path:
    """rows: {label, accuracy, ci95: [lo, hi], n}."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    _style(ax)
    ax.grid(True, axis="y", color=GRID)
    ax.grid(False, axis="x")
    xs = range(len(rows))
    accs = [100 * r["accuracy"] for r in rows]
    err = [[100 * (r["accuracy"] - r["ci95"][0]) for r in rows], [100 * (r["ci95"][1] - r["accuracy"]) for r in rows]]
    ax.bar(xs, accs, width=0.6, color=SERIES_COLORS[0], edgecolor="white", linewidth=2)
    ax.errorbar(xs, accs, yerr=err, fmt="none", ecolor=TEXT_2, elinewidth=1.2, capsize=4)
    for x, r, a in zip(xs, rows, accs):
        ax.annotate(f"{a:.1f}%", (x, 100 * r["ci95"][1]), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=9, color=TEXT)
    ax.set_xticks(list(xs), [r["label"] for r in rows], color=TEXT)
    ax.set_ylabel(f"GSM8K accuracy (%), 95% CI, n={rows[0]['n']}", color=TEXT_2)
    ax.set_ylim(0, max(100 * r["ci95"][1] for r in rows) * 1.2)
    _title(fig, "Accuracy per quantization setting", synthetic)
    return _save(fig, out, "accuracy_per_quantization", {"rows": rows}, synthetic)


# ---------- inputs ----------

def synthetic_inputs(seed: int = 0):
    """Roofline predictions x made-up slowdown factors with fixed-seed jitter, plus made-up accuracies.
    Everything returned here is SYNTHETIC."""
    rng = random.Random(seed)
    configs = {"fp16 T4": ("Qwen2.5-0.5B-Instruct", "t4"), "AWQ T4": ("Qwen2.5-0.5B-Instruct-AWQ", "t4"),
               "fp16 L4 (spec)": ("Qwen2.5-0.5B-Instruct", "l4")}
    series, points = {}, {}
    for name, (model, gpu) in configs.items():
        m, g = load_model(model), load_gpu(gpu)
        series[name], points[name] = [], []
        for c in (1, 2, 4, 8, 16, 32, 64):
            p = predict(m, g, 160, 192, c, gpu_memory_utilization=0.85)
            f = rng.uniform(1.6, 2.6)
            series[name].append({"concurrency": c, "ttft_p95_ms": 1e3 * p.ttft_s * f * 1.5,
                                 "itl_p95_ms": 1e3 * p.itl_p50_s * f * 1.2,
                                 "output_tokens_per_s": p.output_tokens_per_s / f})
            points[name].append({"concurrency": c, "predicted_ms": 1e3 * p.itl_p50_s, "measured_ms": 1e3 * p.itl_p50_s * f})
    acc = []
    for label, correct in (("fp16", 80), ("GPTQ-Int8", 79), ("AWQ", 77), ("GPTQ-Int4", 73)):
        lo, hi = wilson_interval(correct, 200)
        acc.append({"label": label, "accuracy": correct / 200, "ci95": [lo, hi], "n": 200})
    return series, points, acc


def series_from_summaries(specs: list[str], workload: str) -> tuple[dict, bool]:
    series, synthetic = {}, False
    for spec in specs:
        name, _, path = spec.partition("=")
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        rows = sorted((r for r in rows if r.get("workload") == workload and r.get("num_ok") and is_closed_loop(r)),
                      key=lambda r: r["concurrency"])
        synthetic |= any(r.get("source") == "synthetic" for r in rows)
        series[name] = [{"concurrency": r["concurrency"], "ttft_p95_ms": 1e3 * r["ttft_s"]["p95"],
                         "itl_p95_ms": 1e3 * r["itl_s"]["p95"], "itl_p50_ms": 1e3 * r["itl_s"]["p50"],
                         "output_tokens_per_s": r["output_tokens_per_s"], "prompt_len": r["prompt_tokens_total"] / r["num_ok"],
                         "output_len": r["output_tokens_total"] / r["num_ok"]} for r in rows]
    return series, synthetic


def points_from_predictions(series: dict, predict_specs: list[str]) -> dict:
    points = {}
    for spec in predict_specs:
        name, _, mg = spec.partition("=")
        model, gpu = mg.split(":")
        m, g = load_model(model), load_gpu(gpu)
        points[name] = [{"concurrency": r["concurrency"],
                         "predicted_ms": 1e3 * predict(m, g, max(1, round(r["prompt_len"])), max(1, round(r["output_len"])),
                                                       r["concurrency"]).itl_p50_s,
                         "measured_ms": r["itl_p50_ms"]} for r in series[name]]
    return points


def accuracy_from_compares(files: list[Path]) -> tuple[list[dict], bool]:
    rows, seen, synthetic = [], set(), False
    for f in files:
        r = json.loads(Path(f).read_text())
        synthetic |= r.get("source") == "synthetic"
        n = r["num_paired"]
        for label, acc in ((r["baseline_label"], r["baseline_accuracy"]), (r["label"], r["candidate_accuracy"])):
            if label not in seen:
                seen.add(label)
                lo, hi = wilson_interval(round(acc * n), n)
                rows.append({"label": label, "accuracy": acc, "ci95": [lo, hi], "n": n})
    return rows, synthetic


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic", action="store_true", help="demo charts from synthetic data, written to <out>/synthetic/")
    p.add_argument("--out", type=Path, default=ROOT / "charts")
    p.add_argument("--summary", action="append", default=[], help='"series name=path/to/summary.jsonl"')
    p.add_argument("--predict", action="append", default=[], help='"series name=model:gpu" for predicted vs measured')
    p.add_argument("--quality", action="append", type=Path, default=[], help="Phase 2 compare JSON")
    p.add_argument("--workload", default="chat")
    a = p.parse_args(argv)
    written = []
    if a.synthetic or not (a.summary or a.quality):
        out = a.out if a.out.name == "synthetic" else a.out / "synthetic"
        series, points, acc = synthetic_inputs()
        written += [chart_latency(series, out, True), chart_throughput(series, out, True),
                    chart_pred_vs_meas(points, out, True), chart_accuracy(acc, out, True)]
    else:
        if a.summary:
            series, synth = series_from_summaries(a.summary, a.workload)
            written += [chart_latency(series, a.out, synth), chart_throughput(series, a.out, synth)]
            if a.predict:
                written.append(chart_pred_vs_meas(points_from_predictions(series, a.predict), a.out, synth))
        if a.quality:
            rows, synth = accuracy_from_compares(a.quality)
            written.append(chart_accuracy(rows, a.out, synth))
    for w in written:
        print(f"wrote {w.relative_to(ROOT) if w.is_relative_to(ROOT) else w}")
    return written


if __name__ == "__main__":
    main()

"""Static HTML report of everything measured and predicted so far.

    inferscout html-report --out reports/index.html [--embed-images]

Built only from committed files: the Phase 0 fingerprint, the Phase 1 summaries, the Phase 2
comparison, the charts in charts/t4/, the predictor/simulator accuracy check (recomputed), the
recommendation (recomputed) and the predictions on record. Every number is labeled as measured,
spec sheet, prediction or synthetic. Charts are linked by relative path so the committed file stays
small; --embed-images inlines them for a standalone copy to share.
"""

import argparse
import base64
import html
import json
import os
import subprocess
from datetime import date
from pathlib import Path

from inferscout.harness.metrics import is_closed_loop

ROOT = Path(__file__).resolve().parents[2]

RUNS = [
    ("fp16", "Qwen2.5-0.5B-Instruct", "experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl"),
    ("AWQ (4-bit)", "Qwen2.5-0.5B-Instruct-AWQ", "experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl"),
]
CHARTS = [
    ("charts/t4/latency_vs_concurrency.png", "TTFT p95 and ITL p95 against concurrency, chat workload, fp16 and AWQ on the T4."),
    ("charts/t4/throughput_vs_concurrency.png", "Output tokens per second against concurrency, chat workload, fp16 and AWQ on the T4."),
    ("charts/t4/predicted_vs_measured.png", "Roofline ITL floor against measured ITL p50, chat workload."),
    ("charts/t4/accuracy_per_quantization.png", "GSM8K accuracy for fp16 and AWQ with 95% Wilson intervals."),
]
RECOMMEND_ARGS = [
    "--workload", "chat", "--p95-ttft-ms", "500", "--max-usd-per-hour", "1.0", "--max-quality-drop", "2",
    "--gpus", "t4", "--models", "Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct-AWQ",
    "--results", "Qwen2.5-0.5B-Instruct:t4:experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl",
    "Qwen2.5-0.5B-Instruct-AWQ:t4:experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl",
    "--quality-compare", "experiments/phase2/results/awq_vs_fp16_compare.json",
]

CSS = """
:root { --bg: #ffffff; --fg: #1f2328; --muted: #59636e; --line: #d1d9e0; --accent: #0969da;
        --pred: #fff8c5; --predfg: #3b2e00; --code: #f6f8fa; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #0d1117; --fg: #e6edf3; --muted: #9198a1; --line: #3d444d; --accent: #4493f8;
          --pred: #3b2e00; --predfg: #f8e3a1; --code: #151b23; }
}
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 980px; padding: 2rem 1.25rem 4rem; background: var(--bg); color: var(--fg);
       font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
h1 { font-size: 1.8rem; margin-bottom: .25rem; }
h2 { margin-top: 2.5rem; padding-bottom: .3rem; border-bottom: 1px solid var(--line); }
p.meta, figcaption, .note { color: var(--muted); font-size: .9rem; }
table { border-collapse: collapse; width: 100%; margin: .75rem 0 1rem; font-size: .9rem; }
th, td { border-bottom: 1px solid var(--line); padding: .35rem .5rem; text-align: left; vertical-align: top; }
th { font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.label { display: inline-block; padding: 0 .4rem; border-radius: 4px; font-size: .75rem; font-weight: 600;
         border: 1px solid var(--line); }
.prediction { background: var(--pred); color: var(--predfg); border-radius: 6px; padding: .6rem .9rem; }
pre { background: var(--code); padding: .9rem; border-radius: 6px; overflow-x: auto; font-size: .8rem; line-height: 1.4; }
figure { margin: 1.25rem 0; }
figure img { max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 6px; background: #fff; }
a { color: var(--accent); }
nav ol { columns: 2; font-size: .9rem; }
.ok { font-weight: 600; } .bad { font-weight: 700; text-decoration: underline; }
"""


def e(x) -> str:
    return html.escape(str(x))


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def table(headers: list[str], rows: list[list], num_cols: set[int] | None = None) -> str:
    num_cols = num_cols or set()
    th = "".join(f'<th{" class=num" if i in num_cols else ""}>{e(h)}</th>' for i, h in enumerate(headers))
    body = []
    for r in rows:
        tds = "".join(f'<td{" class=num" if i in num_cols else ""}>{c if isinstance(c, RawHTML) else e(c)}</td>'
                      for i, c in enumerate(r))
        body.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"


class RawHTML(str):
    """A table cell that is already HTML (not escaped again)."""


def _commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def section_fingerprint(root: Path) -> str:
    from inferscout.fingerprint.specs import lookup
    fp = json.loads((root / "experiments/phase0/results/fingerprint_tesla_t4.json").read_text())
    sp = lookup(fp["gpu_name"]) or {}
    gib = 2**30

    def pct(a, b):
        return f"{100 * a / b:.0f}%" if a and b else "-"
    rows = [
        ["fp16 Tensor Core throughput (sustained)", f"{fp['sustained_fp16_tflops']:.1f} TFLOPS",
         f"{sp.get('fp16_tflops', 0):.1f} TFLOPS", pct(fp["sustained_fp16_tflops"], sp.get("fp16_tflops"))],
        ["fp16 throughput (burst, first ~15 ms)", f"{fp['burst_fp16_tflops']:.1f} TFLOPS",
         f"{sp.get('fp16_tflops', 0):.1f} TFLOPS", pct(fp["burst_fp16_tflops"], sp.get("fp16_tflops"))],
        ["fp32 throughput (sustained)", f"{fp['sustained_fp32_tflops']:.2f} TFLOPS", f"{sp.get('fp32_tflops', 0):.1f} TFLOPS",
         pct(fp["sustained_fp32_tflops"], sp.get("fp32_tflops"))],
        ["Memory bandwidth", f"{fp['memory_bandwidth_gbps']:.1f} GB/s", f"{sp.get('bandwidth_gbps', 0):.0f} GB/s",
         pct(fp["memory_bandwidth_gbps"], sp.get("bandwidth_gbps"))],
        ["Usable GPU memory", f"{fp['usable_memory_bytes'] / gib:.2f} GiB", f"{sp.get('memory_bytes', 0) / gib:.0f} GiB",
         pct(fp["usable_memory_bytes"], sp.get("memory_bytes"))],
    ]
    ridge = fp["sustained_fp16_tflops"] * 1e12 / (fp["memory_bandwidth_gbps"] * 1e9)
    return (f"<h2 id=fingerprint>Phase 0: hardware fingerprint ({e(fp['gpu_name'])})</h2>"
            "<p>PyTorch microbenchmarks on a free Colab T4. <span class=label>measured</span> vs "
            "<span class=label>spec, not measured</span>.</p>"
            + table(["Quantity", "Measured", "Spec sheet", "Measured / spec"], rows, {1, 2, 3})
            + f"<p class=note>Sustained ridge point: {ridge:.0f} FLOPs per byte. Power limit {fp['power_limit_w']:.0f} W; "
            "the sustained matmul rate is about a third of the spec because the 70 W cap lowers the clock.</p>")


def _ms(x):
    return "-" if x is None else f"{1e3 * x:.1f}"


def section_phase1(root: Path) -> str:
    parts = ["<h2 id=phase1>Phase 1: serving benchmarks (vLLM 0.34.0, T4)</h2>",
             "<p>Closed loop: C clients, each sends its next request when the previous answer is complete. Fresh prompts "
             "at every level, so vLLM's prefix cache never skips a prefill. <span class=label>measured</span></p>"]
    for label, model, rel in RUNS:
        rows = [r for r in _rows(root / rel) if is_closed_loop(r) and r.get("num_ok")]
        body = [[r["workload"], r["concurrency"], _ms(r["ttft_s"]["p50"]), _ms(r["ttft_s"]["p95"]),
                 f"{1e3 * r['itl_s']['p50']:.2f}", f"{1e3 * r['itl_s']['p95']:.2f}",
                 f"{r['output_tokens_per_s']:,.0f}", f"{r['num_ok']}/{r['num_requests']}"] for r in rows]
        parts.append(f"<h3>{e(model)}, {e(label)}</h3>")
        parts.append(table(["Workload", "C", "TTFT p50 (ms)", "TTFT p95 (ms)", "ITL p50 (ms)", "ITL p95 (ms)",
                            "Output tok/s", "OK"], body, {1, 2, 3, 4, 5, 6, 7}))
        parts.append(f'<p class=note>Source: <code>{e(rel)}</code></p>')
    return "".join(parts)


def section_quality(root: Path) -> str:
    c = json.loads((root / "experiments/phase2/results/awq_vs_fp16_compare.json").read_text())
    lo, hi = c["drop_ci95_points"]
    rows = [["fp16 (baseline)", f"{100 * c['baseline_accuracy']:.1f}%"],
            ["AWQ (4-bit)", f"{100 * c['candidate_accuracy']:.1f}%"]]
    return ("<h2 id=quality>Phase 2: quality (GSM8K, 200 test questions)</h2>"
            "<p><span class=label>measured</span> Same 200 questions for both, temperature 0, exact numeric match.</p>"
            + table(["Model", "Accuracy"], rows, {1})
            + f"<p>AWQ is <strong>{c['drop_points']:.1f} points</strong> worse (95% CI {lo:.1f} to {hi:.1f}; McNemar "
            f"p = {c['mcnemar_p']:.3f}). On {c['baseline_only_correct']} questions only fp16 was right, on "
            f"{c['candidate_only_correct']} only AWQ. Verdict against the {c['max_drop_points']:.0f}-point gate: "
            f"<strong>{e(c['verdict'])}</strong>.</p>")


def section_accuracy(root: Path) -> str:
    from inferscout.report.regression import accuracy_check
    results = accuracy_check(json.loads((root / "ci/predictor_accuracy.json").read_text()), root)
    rows = []
    for r in results:
        status = RawHTML(f'<span class={"ok" if r["status"] == "ok" else "bad"}>{e(r["status"])}</span>')
        rows.append([r["check"], r["metric"], "-" if r["mare"] is None else f"{100 * r['mare']:.1f}%",
                     f"{100 * r['limit']:.0f}%", status])
    return ("<h2 id=predictor>Phase 3: how accurate the predictor is</h2>"
            "<p>Mean absolute relative error of the calibrated analytic model and of the continuous-batching simulator "
            "against the measured runs above. \"Out-of-sample\" rows use constants fitted on fp16 only. The same check "
            "runs in CI (<code>inferscout regression accuracy</code>) and fails if an error goes above its limit.</p>"
            + table(["Check", "Metric", "Error", "CI limit", "Status"], rows, {2, 3})
            + "<p class=note>Details: <code>experiments/phase1/results/ttft_model.md</code>, "
            "<code>experiments/phase1/results/simulator_validation.md</code>.</p>")


def section_recommendation(root: Path) -> str:
    from inferscout.recommender import quick
    p = argparse.ArgumentParser()
    quick.add_parser(p.add_subparsers(dest="command"))
    cwd = Path.cwd()
    try:
        os.chdir(root)  # the result paths in RECOMMEND_ARGS are relative to the repository
        text, _ = quick.run(p.parse_args(["recommend", *RECOMMEND_ARGS]))
    finally:
        os.chdir(cwd)
    return ("<h2 id=recommendation>Phase 4: recommendation from the real T4 data</h2>"
            "<p>Limits: chat workload, TTFT p95 at most 500 ms, at most $1 per GPU-hour, at most 2 points of accuracy "
            "loss. Recomputed from the committed results when this report is built. The T4 hourly price is synthetic "
            "(no verified paid T4 price yet), and the output says so.</p>"
            f"<pre>{e(text)}</pre>")


def section_predictions(root: Path) -> str:
    """Open-loop predictions committed before the run, next to the measured numbers once they exist."""
    measured_path = root / "experiments/phase1/results/qwen2.5-0.5b_fp16_t4_poisson/summary.jsonl"
    measured = {}
    if measured_path.exists():
        for line in measured_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                measured[(r.get("workload"), r.get("arrival_rate_rps"))] = r
    if measured:
        parts = ["<h2 id=predictions>Predictions on record vs. measured: open-loop (Poisson) traffic</h2>",
                 "<p>The simulator's predictions were committed before the open-loop run "
                 "(<code>experiments/phase1/predictions/poisson_fp16_t4.md</code>); the measured values come from "
                 "the free Colab T4 run on 2026-12-06 (<code>notebooks/phase1_poisson.ipynb</code>). Each cell shows "
                 "predicted / measured. Discussion: <code>experiments/phase1/results/poisson_vs_predictions.md</code>.</p>"]
    else:
        parts = ["<h2 id=predictions>Predictions on record (not yet measured)</h2>",
                 "<div class=prediction><strong>PREDICTION, not measured.</strong> Open-loop (Poisson) traffic on the "
                 "T4, from the simulator, committed before the run. Notebook: "
                 "<code>notebooks/phase1_poisson.ipynb</code>.</div>"]

    def pair(pred: str, meas_row: dict | None, fmt) -> str:
        return pred if meas_row is None else f"{pred} / {fmt(meas_row)}"

    for name in ("poisson_chat_fp16_t4.json", "poisson_rag_fp16_t4.json"):
        path = root / "experiments/phase1/predictions" / name
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        rows = []
        for lv in d["levels"]:
            s = lv["simulated"]
            m = measured.get((lv["workload"], lv["arrival_rate_rps"]))
            rows.append([
                lv["workload"], f"{lv['arrival_rate_rps']:g}",
                pair(_ms(s["ttft_s"]["p50"]), m, lambda r: _ms(r["ttft_s"]["p50"])),
                pair(_ms(s["ttft_s"]["p95"]), m, lambda r: _ms(r["ttft_s"]["p95"])),
                pair(f"{1e3 * s['itl_s']['p50']:.2f}", m, lambda r: f"{1e3 * r['itl_s']['p50']:.2f}"),
                pair(f"{1e3 * s['itl_s']['p95']:.2f}", m, lambda r: f"{1e3 * r['itl_s']['p95']:.2f}"),
                pair(f"{s['output_tokens_per_s']:,.0f}", m, lambda r: f"{r['output_tokens_per_s']:,.0f}"),
                pair(str(lv["max_in_flight"]), m, lambda r: str(r.get("max_in_flight", "?"))),
            ])
        parts.append(table(["Workload", "Rate (req/s)", "TTFT p50 (ms)", "TTFT p95 (ms)", "ITL p50 (ms)",
                            "ITL p95 (ms)", "Output tok/s", "Max in flight"], rows, {1, 2, 3, 4, 5, 6, 7}))
    l4 = root / "experiments/phase5/predictions"
    if l4.exists():
        parts.append("<div class=prediction><strong>PREDICTION, not measured.</strong> L4 predictions for the paid "
                     "validation run: <code>experiments/phase5/predictions/</code>.</div>")
    return "".join(parts)


def section_charts(root: Path, out_dir: Path, embed: bool) -> str:
    figs = []
    for rel, alt in CHARTS:
        path = root / rel
        if not path.exists():
            continue
        if embed:
            src = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        else:
            src = Path(_relpath(path, out_dir)).as_posix()
        figs.append(f'<figure><img src="{e(src)}" alt="{e(alt)}" loading=lazy><figcaption>{e(alt)} '
                    f"Source: <code>{e(rel)}</code>.</figcaption></figure>")
    return "<h2 id=charts>Charts (real T4 measurements)</h2>" + "".join(figs)


def _relpath(target: Path, start: Path) -> str:
    return os.path.relpath(target.resolve(), start.resolve())


def build(root: Path = ROOT, out_dir: Path | None = None, embed_images: bool = False, today: str | None = None) -> str:
    out_dir = out_dir or root / "reports"
    today = today or date.today().isoformat()
    sections = [section_fingerprint(root), section_phase1(root), section_charts(root, out_dir, embed_images),
                section_quality(root), section_accuracy(root), section_recommendation(root), section_predictions(root)]
    toc = [("fingerprint", "Hardware fingerprint"), ("phase1", "Serving benchmarks"), ("charts", "Charts"),
           ("quality", "Quality"), ("predictor", "Predictor accuracy"), ("recommendation", "Recommendation"),
           ("predictions", "Predictions on record")]
    nav = "<nav><ol>" + "".join(f'<li><a href="#{a}">{e(t)}</a></li>' for a, t in toc) + "</ol></nav>"
    return ("<!doctype html><html lang=en><head><meta charset=utf-8>"
            "<meta name=viewport content=\"width=device-width, initial-scale=1\">"
            "<title>InferScout report: Qwen2.5-0.5B on a T4</title>"
            f"<style>{CSS}</style></head><body>"
            "<h1>InferScout report</h1>"
            f"<p class=meta>Generated {e(today)} from commit <code>{e(_commit(root))}</code> with "
            "<code>inferscout html-report</code>. Model Qwen2.5-0.5B-Instruct (fp16 and AWQ), free Colab T4. "
            "Labels: <span class=label>measured</span> = from a GPU run; <span class=label>spec, not measured</span> = "
            "vendor data sheet; PREDICTION = model output, not yet checked. No paid GPU time has been used.</p>"
            + nav + "".join(sections) + "</body></html>\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "reports/index.html")
    p.add_argument("--embed-images", action="store_true", help="inline the chart PNGs (standalone file)")
    a = p.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(build(ROOT, a.out.parent, a.embed_images))
    print(f"wrote {a.out} ({a.out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Regression checks for CI: benchmark results vs a baseline, and predictor accuracy vs limits.

Two checks, both CPU-only, so they run in GitHub Actions on every push:

1. compare: a new Phase 1 summary.jsonl against a baseline summary.jsonl. Each (workload,
   concurrency or arrival rate) level present in both is compared metric by metric. A metric
   regresses when it moves in the bad direction by more than its tolerance (latency up, throughput
   down). Any failed request in the new run is a regression too.

       python -m inferscout.report.regression compare BASELINE.jsonl NEW.jsonl [--tolerances t.json]
       python -m inferscout.report.regression baselines [--config ci/benchmark_baselines.json]

   `baselines` runs compare for every (baseline, new) pair listed in the config: when a rerun of a
   committed configuration is added, list it there and CI checks it against the original.

2. accuracy: re-runs the predictor and the simulator against the committed real runs listed in
   ci/predictor_accuracy.json and fails if any mean absolute relative error is above its limit. A
   code change that makes the model worse on real data fails CI instead of passing silently.

       python -m inferscout.report.regression accuracy [--config ci/predictor_accuracy.json]

Both print a markdown report (also appended to $GITHUB_STEP_SUMMARY when set, so it shows on the
Actions run page) and exit 1 on a regression.
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from inferscout.harness.metrics import is_closed_loop

ROOT = Path(__file__).resolve().parents[2]

# (name, path in a summary row, direction): +1 = higher is worse (latency), -1 = lower is worse.
METRICS = [
    ("ttft_p50", ("ttft_s", "p50"), +1),
    ("ttft_p95", ("ttft_s", "p95"), +1),
    ("itl_p50", ("itl_s", "p50"), +1),
    ("itl_p95", ("itl_s", "p95"), +1),
    ("tpot_mean", ("tpot_s", "mean"), +1),
    ("output_tokens_per_s", ("output_tokens_per_s",), -1),
]

# Allowed change in the bad direction, as a fraction. p95 values get more room than p50 because
# they rest on a handful of requests (3 of 64 at p95). Starting values, not derived from repeat
# runs: two Colab T4 sessions gave step overheads ~10% apart (roofline.py), so p50 tolerances
# sit just above that.
DEFAULT_TOLERANCES = {
    "ttft_p50": 0.15,
    "ttft_p95": 0.30,
    "itl_p50": 0.12,
    "itl_p95": 0.30,
    "tpot_mean": 0.12,
    "output_tokens_per_s": 0.10,
}


def _get(d, path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def level_key(row: dict) -> tuple:
    if is_closed_loop(row):
        return (row.get("workload"), "c", row["concurrency"])
    return (row.get("workload"), "rate", row.get("arrival_rate_rps"))


def level_label(key: tuple) -> str:
    wl, kind, v = key
    return f"{wl} c={v}" if kind == "c" else f"{wl} {v:g} req/s"


def load_rows(path: Path | str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class Finding:
    level: str
    metric: str
    baseline: float | None
    current: float | None
    change: float | None  # relative, signed: (current - baseline) / baseline
    limit: float | None
    status: str  # ok, regressed, improved, failed-requests, missing


def compare(baseline: list[dict], current: list[dict], tolerances: dict | None = None) -> list[Finding]:
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    base = {level_key(r): r for r in baseline if r.get("num_ok")}
    cur = {level_key(r): r for r in current}
    out = []
    for key in sorted(base.keys() | cur.keys(), key=lambda k: (str(k[0]), k[1], k[2] or 0)):
        label = level_label(key)
        if key not in cur:
            out.append(Finding(label, "-", None, None, None, None, "missing"))
            continue
        c = cur[key]
        if c.get("num_errors"):
            out.append(Finding(label, "num_errors", 0, c["num_errors"], None, 0, "failed-requests"))
        if key not in base:
            out.append(Finding(label, "-", None, None, None, None, "new level (no baseline)"))
            continue
        b = base[key]
        for name, path, direction in METRICS:
            bv, cv = _get(b, path), _get(c, path)
            if bv is None or cv is None or bv == 0:
                continue
            change = (cv - bv) / bv
            bad = direction * change
            status = "regressed" if bad > tol[name] else "improved" if bad < -tol[name] else "ok"
            out.append(Finding(label, name, bv, cv, change, tol[name], status))
    return out


def compare_markdown(findings: list[Finding], baseline_name: str, current_name: str) -> str:
    bad = [f for f in findings if f.status in ("regressed", "failed-requests")]
    head = (f"## Benchmark regression check: {'FAIL' if bad else 'pass'}\n\n"
            f"Baseline `{baseline_name}` vs new `{current_name}`. Tolerance = allowed change in the bad direction "
            f"(latency up, throughput down).\n")
    lines = [head, "| level | metric | baseline | new | change | tolerance | status |", "|---|---|---|---|---|---|---|"]
    for f in findings:
        if f.metric == "-":
            lines.append(f"| {f.level} | - | - | - | - | - | {f.status} |")
            continue
        if f.status == "failed-requests":
            lines.append(f"| {f.level} | failed requests | 0 | {f.current} | - | 0 | **failed-requests** |")
            continue
        assert f.baseline is not None and f.current is not None and f.change is not None and f.limit is not None
        scale, unit = (1.0, "") if f.metric == "output_tokens_per_s" else (1e3, " ms")
        fmt = "{:,.0f}" if scale == 1 else "{:.2f}"
        status = f"**{f.status}**" if f.status == "regressed" else f.status
        lines.append(f"| {f.level} | {f.metric} | {fmt.format(f.baseline * scale)}{unit} | "
                     f"{fmt.format(f.current * scale)}{unit} | {100 * f.change:+.1f}% | {100 * f.limit:.0f}% | {status} |")
    return "\n".join(lines)


# ---------- predictor accuracy ----------

def accuracy_check(config: dict, root: Path = ROOT) -> list[dict]:
    """For each entry, compute the predictor's (and optionally the simulator's) mean absolute
    relative errors on a committed run and compare with the entry's limits."""
    from inferscout.predictor.error import error_table, load_summary, mean_abs_rel_error
    from inferscout.predictor.gpu import load_gpu
    from inferscout.predictor.model import load_model
    from inferscout.predictor.roofline import CALIBRATED_STEP_OVERHEAD_S
    from inferscout.predictor.simulator import CostModel, EngineConfig, validate, validation_markdown
    from inferscout.predictor.ttft import CALIBRATED_PREFILL

    results = []
    for e in config["checks"]:
        m, gpu = load_model(e["model"]), load_gpu(str(root / e["fingerprint"]) if e.get("fingerprint") else e["gpu"])
        cal_key = (e["calibration_gpu"], e["calibration_label"])
        summary = root / e["summary"]
        if e["kind"] == "analytic":
            rows = [r for r in load_summary(summary) if r.get("num_ok") and is_closed_loop(r)]
            table = error_table(rows, m, gpu, CALIBRATED_STEP_OVERHEAD_S[cal_key], CALIBRATED_PREFILL[cal_key])
            got = {k: v for k, v in mean_abs_rel_error(table).items() if v is not None}
        elif e["kind"] == "simulator":
            rows = validate(summary.parent / "requests.jsonl", m, gpu, CostModel.calibrated(*cal_key),
                            EngineConfig(kv_capacity_tokens=e["kv_capacity_tokens"]), summary)
            _, got = validation_markdown(rows)
        else:
            raise ValueError(f"unknown check kind {e['kind']!r}")
        for metric, limit in e["max_mare"].items():
            v = got.get(metric)
            results.append({"check": e["name"], "metric": metric, "mare": v, "limit": limit,
                            "status": "missing" if v is None else "ok" if v <= limit else "regressed"})
    return results


def accuracy_markdown(results: list[dict]) -> str:
    bad = [r for r in results if r["status"] != "ok"]
    lines = [f"## Predictor accuracy check: {'FAIL' if bad else 'pass'}\n",
             "Mean absolute relative error of the calibrated predictor and simulator on the committed real T4 runs "
             "(limits in `ci/predictor_accuracy.json`).\n",
             "| check | metric | error | limit | status |", "|---|---|---|---|---|"]
    for r in results:
        err = "-" if r["mare"] is None else f"{100 * r['mare']:.1f}%"
        status = r["status"] if r["status"] == "ok" else f"**{r['status']}**"
        lines.append(f"| {r['check']} | {r['metric']} | {err} | {100 * r['limit']:.0f}% | {status} |")
    return "\n".join(lines)


def _emit(text: str) -> None:
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(text + "\n\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="new summary.jsonl vs a baseline summary.jsonl")
    c.add_argument("baseline", type=Path)
    c.add_argument("current", type=Path)
    c.add_argument("--tolerances", type=Path, help="JSON object: metric -> allowed fraction, e.g. {\"ttft_p95\": 0.5}")
    bl = sub.add_parser("baselines", help="compare every pair listed in a config file")
    bl.add_argument("--config", type=Path, default=ROOT / "ci/benchmark_baselines.json")
    a_ = sub.add_parser("accuracy", help="predictor/simulator error on committed runs vs limits")
    a_.add_argument("--config", type=Path, default=ROOT / "ci/predictor_accuracy.json")
    a = p.parse_args(argv)
    if a.cmd == "compare":
        tol = json.loads(a.tolerances.read_text()) if a.tolerances else None
        unknown = set(tol or {}) - set(DEFAULT_TOLERANCES)
        if unknown:
            p.error(f"unknown metrics in tolerances: {sorted(unknown)}")
        findings = compare(load_rows(a.baseline), load_rows(a.current), tol)
        _emit(compare_markdown(findings, str(a.baseline), str(a.current)))
        return 1 if any(f.status in ("regressed", "failed-requests") for f in findings) else 0
    if a.cmd == "baselines":
        pairs = json.loads(a.config.read_text())["pairs"]
        if not pairs:
            _emit("## Benchmark regression check: no pairs listed\n\n"
                  f"`{a.config.name}` lists no (baseline, new) pairs yet. Add one when a configuration is rerun.")
            return 0
        failed = False
        for pr in pairs:
            findings = compare(load_rows(ROOT / pr["baseline"]), load_rows(ROOT / pr["current"]), pr.get("tolerances"))
            _emit(f"### {pr['name']}\n\n" + compare_markdown(findings, pr["baseline"], pr["current"]))
            failed |= any(f.status in ("regressed", "failed-requests") for f in findings)
        return 1 if failed else 0
    results = accuracy_check(json.loads(a.config.read_text()))
    _emit(accuracy_markdown(results))
    return 1 if any(r["status"] != "ok" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())

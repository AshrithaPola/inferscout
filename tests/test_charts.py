"""scripts/make_charts.py, on synthetic data only."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_charts", ROOT / "scripts/make_charts.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

PNG = b"\x89PNG\r\n\x1a\n"
NAMES = {"latency_vs_concurrency", "throughput_vs_concurrency", "predicted_vs_measured", "accuracy_per_quantization"}


def test_synthetic_mode_writes_only_under_synthetic(tmp_path):
    written = mc.main(["--synthetic", "--out", str(tmp_path)])
    assert {p.stem for p in written} == NAMES
    for p in written:
        assert p.parent == tmp_path / "synthetic" and p.read_bytes()[:8] == PNG
        assert json.loads(p.with_suffix(".json").read_text())["source"] == "synthetic"


def test_committed_demo_charts_are_synthetic():
    d = ROOT / "charts/synthetic"
    assert {p.stem for p in d.glob("*.png")} == NAMES
    assert all(json.loads(p.read_text())["source"] == "synthetic" for p in d.glob("*.json"))


def test_real_mode_inputs_keep_synthetic_label(tmp_path):
    f = tmp_path / "synthetic_summary.jsonl"
    rows = [{"source": "synthetic", "workload": "chat", "concurrency": c, "num_ok": 4, "prompt_tokens_total": 640,
             "output_tokens_total": 768, "ttft_s": {"p95": 0.02 + 0.001 * c}, "itl_s": {"p95": 0.006, "p50": 0.005},
             "output_tokens_per_s": 150.0 * c} for c in (1, 4, 16)]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cmp_ = tmp_path / "synthetic_compare.json"
    cmp_.write_text(json.dumps({"source": "synthetic", "label": "awq", "baseline_label": "fp16", "num_paired": 200,
                                "baseline_accuracy": 0.4, "candidate_accuracy": 0.385}))
    out = tmp_path / "real"
    written = mc.main(["--out", str(out), "--summary", f"fp16 T4={f}", "--predict", "fp16 T4=Qwen2.5-0.5B-Instruct:t4",
                       "--quality", str(cmp_)])
    assert {p.stem for p in written} == NAMES
    assert all(json.loads(p.with_suffix(".json").read_text())["source"] == "synthetic" for p in written)
    pts = json.loads((out / "predicted_vs_measured.json").read_text())["points"]["fp16 T4"]
    assert pts[0]["measured_ms"] == pytest.approx(5.0) and pts[0]["predicted_ms"] > 4.0

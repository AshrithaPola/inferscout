"""Phase 5 report generation. Every input here is synthetic and labeled as such."""

import json
from pathlib import Path

from inferscout.report.writeup import build_writeup, fingerprint_table, is_synthetic, main, serving_comparison

ROOT = Path(__file__).resolve().parents[1]
FP_T4_PATH = ROOT / "experiments/phase0/results/fingerprint_tesla_t4.json"
FP_T4 = json.loads(FP_T4_PATH.read_text())  # real, committed
FP_L4_SYNTH = {"source": "synthetic", "gpu_name": "NVIDIA L4", "sustained_fp16_tflops": 60.5,
               "burst_fp16_tflops": 90.0, "memory_bandwidth_gbps": 250.0, "total_memory_bytes": 23 * 2**30}


def row(c, ttft, itl, tok_s, workload="chat", source="synthetic"):
    return {"source": source, "workload": workload, "concurrency": c, "num_ok": 10,
            "ttft_s": {"p95": ttft}, "itl_s": {"p95": itl}, "output_tokens_per_s": tok_s}


def test_fingerprint_table_real_t4():
    t = fingerprint_table([FP_T4])
    assert "| fp16 TFLOPS, sustained | 20.52 | 65.13 | 32% |" in t
    assert "| Memory bandwidth, GB/s | 241.9 | 320.0 | 76% |" in t
    assert "Tesla T4: 85 FLOPs/byte" in t  # 20.52 TFLOPS / 241.9 GB/s


def test_fingerprint_table_two_gpus_and_missing_values():
    # Independent of what the committed T4 fingerprint contains: drop usable memory explicitly so the
    # "missing value" case is always tested (the step 5 rerun fills it in the real file).
    t4_without_usable = {k: v for k, v in FP_T4.items() if k != "usable_memory_bytes"}
    t = fingerprint_table([t4_without_usable, FP_L4_SYNTH])
    assert "| 60.50 | 121.00 | 50% |" in t  # synthetic L4 vs L4 spec
    assert "| Usable by tensors, GiB | - |" in t  # in neither fingerprint
    assert fingerprint_table([]) == "Not measured yet."


def test_fingerprint_table_shows_usable_memory_when_present():
    fp = {**FP_T4, "usable_memory_bytes": int(14.42 * 2**30)}  # the step 5 rerun value
    t = fingerprint_table([fp])
    assert "| Usable by tensors, GiB | 14.42 | 16.00 | 90% |" in t


def test_serving_comparison_by_hand():
    t4 = [row(1, 0.020, 0.008, 120.0), row(16, 0.050, 0.010, 1500.0), row(64, 0.1, 0.02, 3000.0)]
    l4 = [row(1, 0.010, 0.006, 160.0), row(16, 0.030, 0.007, 2400.0)]
    md = serving_comparison("t4", t4, "l4", l4, prices={"t4": 0.35, "l4": 0.80})
    assert "| chat | 16 | 50.0 / 30.0 | 10.00 / 7.00 | 1,500 / 2,400 | 1.60x |" in md
    # cost: 0.35 / (1500 * 3600) * 1e6 = 0.0648; 0.80 / (2400 * 3600) * 1e6 = 0.0926
    assert "0.0648 / 0.0926" in md
    assert "| chat | 64 |" not in md  # only on one GPU
    assert serving_comparison("t4", [], "l4", l4).startswith("Not measured yet")


def test_is_synthetic():
    assert is_synthetic({"a": [{"source": "synthetic"}]}) and not is_synthetic([FP_T4])


def test_writeup_flags_synthetic_and_missing_sections():
    md = build_writeup([FP_T4, FP_L4_SYNTH], {"t4": [row(1, 0.02, 0.008, 120.0)], "l4": [row(1, 0.01, 0.006, 160.0)]},
                       [], None)
    assert "SYNTHETIC DATA PRESENT" in md
    assert "## 3. Quality vs fp16 baseline\n\nNot measured yet." in md
    assert "Not produced yet." in md


def test_writeup_real_only_has_no_synthetic_banner():
    md = build_writeup([FP_T4], {}, [], None)
    assert "SYNTHETIC" not in md and "## 2. Serving benchmarks\n\nNot measured yet." in md


def test_writeup_quality_row():
    q = {"label": "awq", "baseline_accuracy": 0.5, "candidate_accuracy": 0.46, "drop_points": 4.0,
         "drop_ci95_points": [1.28, 6.72], "mcnemar_p": 0.0078, "verdict": "fail (inconclusive)", "source": "synthetic"}
    md = build_writeup([], {}, [q], None)
    assert "| awq | 50.0% | 46.0% | 4.0 (1.3 to 6.7) | 0.008 | fail (inconclusive) |" in md


def test_cli_skips_missing_files(tmp_path):
    out = tmp_path / "draft.md"
    s = tmp_path / "synthetic_t4.jsonl"
    s.write_text(json.dumps(row(1, 0.02, 0.008, 120.0)) + "\n")
    main(["--fingerprint", str(FP_T4_PATH),
          "--fingerprint", str(tmp_path / "missing_l4.json"), "--serving", f"t4={s}",
          "--serving", f"l4={tmp_path / 'missing.jsonl'}", "--out", str(out)])
    md = out.read_text()
    assert "Only T4 measured" in md and "SYNTHETIC DATA PRESENT" in md

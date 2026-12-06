"""TTFT model (inferscout/predictor/ttft.py). Synthetic samples are labeled; the calibration test
reads the committed real T4 run."""

import json
from pathlib import Path

import pytest

from inferscout.predictor.error import main as error_main
from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.roofline import predict
from inferscout.predictor.ttft import (CALIBRATED_PREFILL, PrefillCalibration, fit_prefill, prefill_s,
                                       queued_ttft_s, residual_s, roofline_prefill_s, ttft_samples)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/phase1/results"
M05 = load_model("Qwen2.5-0.5B-Instruct")
T4 = load_gpu("t4")


def test_fit_recovers_known_line():
    # synthetic: ttft = 5 ms + roofline / 0.3, exactly
    samples = [(p, 0.005 + roofline_prefill_s(M05, T4, p) / 0.3) for p in (64, 200, 800, 1500)]
    cal = fit_prefill(M05, T4, samples, source="synthetic")
    assert cal.fixed_s == pytest.approx(0.005)
    assert cal.efficiency == pytest.approx(0.3)
    assert cal.residual_sd_s == pytest.approx(0.0, abs=1e-12)
    assert prefill_s(M05, T4, 1000, cal) == pytest.approx(0.005 + roofline_prefill_s(M05, T4, 1000) / 0.3)


def test_split_fit_recovers_known_attention_efficiency():
    from inferscout.predictor.ttft import prefill_parts_s
    # synthetic: ttft = 20 ms + linear at the roofline rate + attention / 0.03
    samples = []
    for p in (64, 200, 1000, 1500):
        lin, att, _ = prefill_parts_s(M05, T4, p)
        samples.append((p, 0.02 + lin + att / 0.03))
    cal = fit_prefill(M05, T4, samples, split_attention=True)
    assert cal.efficiency == 1.0
    assert cal.attention_efficiency == pytest.approx(0.03)
    assert cal.fixed_s == pytest.approx(0.02)
    assert prefill_s(M05, T4, 1500, cal) == pytest.approx(samples[-1][1])


def test_fit_floors_fixed_at_zero():
    # synthetic: a negative intercept would mean "faster than free"; refit through the origin
    samples = [(p, max(1e-4, roofline_prefill_s(M05, T4, p) / 0.5 - 0.004)) for p in (300, 800, 1500)]
    cal = fit_prefill(M05, T4, samples)
    assert cal.fixed_s == 0.0 and 0 < cal.efficiency < 1


def test_fit_needs_two_prompt_lengths():
    with pytest.raises(ValueError, match="two different prompt lengths"):
        fit_prefill(M05, T4, [(100, 0.02), (100, 0.03)])
    with pytest.raises(ValueError, match="does not grow"):
        fit_prefill(M05, T4, [(100, 0.05), (1500, 0.01)])


def test_residual_by_hand():
    assert residual_s(1, 0.2, 0.01, 50) == 0.0
    # C=4 prefills of 0.2 s, 49 decode steps of 0.01 s: (4*0.04 + 49*0.0001) / (2*(0.8+0.49))
    assert residual_s(4, 0.2, 0.01, 50) == pytest.approx((0.16 + 0.0049) / 2.58)
    # only decode steps of equal length: residual is half a step
    assert residual_s(4, 0.0, 0.01, 50) == pytest.approx(0.005)
    assert queued_ttft_s(1, 0.2, 0.01, 50) == 0.2
    assert queued_ttft_s(4, 0.2, 0.01, 50) == pytest.approx(0.2 + residual_s(4, 0.2, 0.01, 50) + 0.01)


def test_long_prefills_dominate_the_wait():
    short = queued_ttft_s(4, 0.02, 0.006, 190) - 0.02
    long = queued_ttft_s(4, 0.19, 0.006, 48) - 0.19
    assert long > 5 * short


def test_samples_skip_errors_and_other_levels():
    rows = [  # synthetic
        {"workload": "chat", "concurrency": 1, "prompt_len": 100, "start": 1.0, "chunk_times": [1.03, 1.04], "error": None},
        {"workload": "rag", "concurrency": 1, "prompt_len": 1000, "start": 2.0, "chunk_times": [2.2], "error": None},
        {"workload": "chat", "concurrency": 1, "prompt_len": 100, "start": 1.0, "chunk_times": [1.1], "error": "boom"},
        {"workload": "chat", "concurrency": 4, "prompt_len": 100, "start": 1.0, "chunk_times": [1.1], "error": None},
        {"workload": "chat", "concurrency": 1, "prompt_len": 100, "start": 1.0, "chunk_times": [], "error": None},
    ]
    assert ttft_samples(rows) == [(100, pytest.approx(0.03)), (1000, pytest.approx(0.2))]
    assert ttft_samples(rows, workloads={"rag"}) == [(1000, pytest.approx(0.2))]
    assert len(ttft_samples(rows, concurrency=4)) == 1


def test_calibration_keeps_floor_semantics_when_absent():
    floor = predict(M05, T4, 1263, 48, 4)
    cal = predict(M05, T4, 1263, 48, 4, prefill_calibration=CALIBRATED_PREFILL[("t4", "fp16")])
    assert floor.ttft_s < cal.ttft_s
    assert cal.output_tokens_per_s < floor.output_tokens_per_s
    # ITL is a decode step; the prefill calibration does not touch it
    assert cal.itl_p50_s == pytest.approx(floor.itl_p50_s)


def test_calibrated_c1_ttft_is_prefill_time():
    cal = PrefillCalibration(fixed_s=0.004, efficiency=0.25)
    p = predict(M05, T4, 500, 100, 1, prefill_calibration=cal)
    assert p.ttft_s == pytest.approx(prefill_s(M05, T4, 500, cal))


@pytest.mark.parametrize("label, model", [("fp16", "Qwen2.5-0.5B-Instruct"), ("awq", "Qwen2.5-0.5B-Instruct-AWQ")])
def test_calibrated_prefill_reproduces_from_committed_run(label, model):
    path = RUNS / f"qwen2.5-0.5b_{label}_t4/requests.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert all(r.get("source", "measured") != "synthetic" for r in rows)
    gpu = load_gpu(str(ROOT / "experiments/phase0/results/fingerprint_tesla_t4.json"))
    fit = fit_prefill(load_model(model), gpu, ttft_samples(rows))
    ref = CALIBRATED_PREFILL[("t4", label)]
    assert fit.fixed_s == pytest.approx(ref.fixed_s, abs=5e-6)
    assert fit.efficiency == pytest.approx(ref.efficiency, abs=5e-4)
    assert fit.n_samples == ref.n_samples
    assert fit.residual_sd_s == pytest.approx(ref.residual_sd_s, abs=5e-5)


def test_error_cli_reports_ttft_model(capsys):
    summary = RUNS / "qwen2.5-0.5b_awq_t4/summary.jsonl"
    error_main([str(summary), "--model", "Qwen2.5-0.5B-Instruct-AWQ", "--gpu", "t4", "--step-overhead-ms", "2.25",
                "--prefill-from", str(RUNS / "qwen2.5-0.5b_fp16_t4/requests.jsonl")])
    out = capsys.readouterr().out
    assert "TTFT model fitted on another run" in out
    mare = out.split("Mean absolute relative error:")[1]
    ttft_err = int(mare.split("ttft_s ")[1].split("%")[0])
    assert ttft_err < 20  # out-of-sample on the real AWQ run: 8% when this test was written


def test_error_cli_missing_prefill_file(tmp_path):
    with pytest.raises(SystemExit):
        error_main([str(RUNS / "qwen2.5-0.5b_awq_t4/summary.jsonl"), "--model", "Qwen2.5-0.5B-Instruct-AWQ",
                    "--prefill-from", str(tmp_path / "nope.jsonl")])

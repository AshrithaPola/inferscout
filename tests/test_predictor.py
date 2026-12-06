"""Phase 3 predictor. Measured-looking numbers in these tests are synthetic and labeled as such."""

import json

import pytest

from inferscout.predictor.error import error_table, mean_abs_rel_error, to_markdown
from inferscout.predictor.error import main as error_main
from inferscout.predictor.gpu import GPU, SPEC_L4, load_gpu
from inferscout.predictor.model import ModelArch, available_models, load_model
from inferscout.predictor.roofline import (calibrate_step_overhead, compute_bound_batch, decode_step,
                                           kv_capacity_tokens, predict, prefill)

# ---------- parameter counts match the published safetensors metadata ----------

@pytest.mark.parametrize("name, params", [
    ("Qwen2.5-0.5B-Instruct", 494_032_768),
    ("Qwen2.5-1.5B-Instruct", 1_543_714_304),
    ("Qwen2.5-3B-Instruct", 3_085_938_688),
])
def test_param_count_matches_huggingface(name, params):
    assert load_model(name).total_params == params


def test_qwen05_breakdown_by_hand():
    m = load_model("Qwen2.5-0.5B-Instruct")
    assert m.linear_params == 357_826_560
    assert m.embedding_params == 151_936 * 896 == 136_134_656
    assert m.small_params == 24 * (896 + 2 * 128 + 2 * 896) + 896 == 71_552
    assert m.weight_bytes == 988_065_536
    assert m.kv_bytes_per_token == 12_288


def test_awq_bytes_by_hand():
    m = load_model("Qwen2.5-0.5B-Instruct-AWQ")
    assert (m.quant_method, m.weight_bits, m.group_size) == ("awq", 4, 128)
    assert m.bytes_per_linear_weight == pytest.approx(0.5 + 2.5 / 128)
    assert m.weight_bytes == pytest.approx(185_902_080 + 2 * (136_134_656 + 71_552))
    # The fp16 embedding/lm_head is more than half of what AWQ reads per decode step:
    assert 2 * m.embedding_params / m.bytes_read_per_decode_step > 0.5


def test_gptq_int8_bytes():
    m = load_model("Qwen2.5-0.5B-Instruct-GPTQ-Int8")
    assert m.bytes_per_linear_weight == pytest.approx(1 + 3 / 128)


def test_all_committed_configs_load():
    names = available_models()
    assert "Qwen/Qwen2.5-0.5B-Instruct" in names and len(names) >= 8
    for n in names:
        assert load_model(n).total_params > 0


# ---------- roofline on a toy model, every number by hand ----------

TOY = ModelArch(name="toy", hidden=10, intermediate=10, layers=1, heads=1, kv_heads=1, head_dim=10,
                vocab=100, tied_embeddings=True, qkv_bias=False)
SLOW = GPU(name="slow", fp16_tflops=1e-9, bandwidth_gbps=1e-6, total_memory_bytes=10**9, source="synthetic")  # 1000 FLOP/s, 1000 B/s


def test_toy_counts():
    assert TOY.linear_params == 700 and TOY.embedding_params == 1000 and TOY.small_params == 30
    assert TOY.bytes_read_per_decode_step == 3460 and TOY.kv_bytes_per_token == 40


def test_toy_decode_step():
    s = decode_step(TOY, SLOW, batch=2, avg_context=5)
    assert s.flops == 2800 + 4000 + 400
    assert s.bytes == 3460 + 2 * 6 * 40
    assert s.compute_s == pytest.approx(7.2) and s.memory_s == pytest.approx(3.94)
    assert s.bound == "compute" and s.time_s == pytest.approx(7.2)


def test_toy_prefill():
    s = prefill(TOY, SLOW, prompt_len=4)
    assert s.flops == 5600 + 2000 + 400 and s.bytes == 3460 + 160


def test_toy_predict():
    p = predict(TOY, SLOW, prompt_len=4, output_len=3, concurrency=2)
    # decode at avg context 5.5: 2800 + 4000 + 4*10*11 = 7240 FLOPs -> 7.24 s; prefill 8 s
    assert p.itl_p50_s == pytest.approx(7.24)
    assert p.ttft_s == pytest.approx(8 + 3.62)
    assert p.tpot_s == pytest.approx((2 * 7.24 + 8) / 2)
    assert p.e2e_s == pytest.approx(11.62 + 2 * 11.24)
    assert p.output_tokens_per_s == pytest.approx(6 / 30.48)
    assert p.prefill_share == pytest.approx(16 / 30.48)
    assert any(e.startswith("Prefill-dominated") for e in p.explanations)


def test_step_overhead_adds_per_step():
    a = decode_step(TOY, SLOW, 2, 5)
    b = decode_step(TOY, SLOW, 2, 5, overhead_s=1.0)
    assert b.time_s == pytest.approx(a.time_s + 1.0)


# ---------- real model on the measured T4 fingerprint ----------

def test_qwen05_t4_floor_matches_phase1_prediction():
    m, gpu = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    assert gpu.source.startswith("measured")
    p = predict(m, gpu, prompt_len=160, output_len=192, concurrency=1)
    # Memory-bound: weights 988 MB / 241.9 GB/s = 4.08 ms, plus a little KV
    assert p.decode_bound == "memory"
    assert 4.08e-3 < p.itl_p50_s < 4.15e-3
    assert p.explanations[0].startswith("Decode is memory-bound")


def test_compute_bound_batch_is_where_times_cross():
    m, gpu = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    b = compute_bound_batch(m, gpu, avg_context=300)
    s = decode_step(m, gpu, round(b), 300)
    assert s.compute_s == pytest.approx(s.memory_s, rel=0.02)


def test_quantized_decode_is_faster_but_not_by_bit_ratio():
    gpu = load_gpu("t4")
    fp16 = predict(load_model("Qwen2.5-0.5B-Instruct"), gpu, 160, 192, 1)
    awq = predict(load_model("Qwen2.5-0.5B-Instruct-AWQ"), gpu, 160, 192, 1)
    ratio = fp16.itl_p50_s / awq.itl_p50_s
    assert 1.8 < ratio < 2.4  # 4x fewer bits on block weights, but the fp16 embedding remains
    assert any("embedding" in e for e in awq.explanations)


def test_kv_capacity_limits_concurrency():
    m = load_model("Qwen2.5-3B-Instruct")
    small = GPU(name="small", fp16_tflops=20, bandwidth_gbps=240, total_memory_bytes=8 * 2**30, source="synthetic")
    cap = kv_capacity_tokens(m, small, 0.9)
    p = predict(m, small, prompt_len=1500, output_len=100, concurrency=64)
    assert p.effective_concurrency == cap // 1600 < 64
    assert any(e.startswith("KV-cache-bound") for e in p.explanations)


def test_model_that_does_not_fit_raises():
    tiny = GPU(name="tiny", fp16_tflops=1, bandwidth_gbps=1, total_memory_bytes=2**30, source="synthetic")
    with pytest.raises(ValueError):
        predict(load_model("Qwen2.5-3B-Instruct"), tiny, 100, 10, 1)


def test_l4_is_spec_labeled():
    assert load_gpu("l4") == SPEC_L4 and SPEC_L4.source.startswith("spec, not measured")
    assert load_gpu("t4-spec").source.startswith("spec, not measured")


# ---------- calibration and error report (synthetic measurements) ----------

def test_calibration_recovers_known_overhead():
    m, gpu = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    synthetic = [(160, 192, c, decode_step(m, gpu, c, 160 + 96).time_s + 0.003) for c in (1, 4, 16)]
    assert calibrate_step_overhead(m, gpu, synthetic) == pytest.approx(0.003)
    assert calibrate_step_overhead(m, gpu, []) == 0.0


def test_calibration_uses_low_concurrency_rows():
    m, gpu = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    gap = {1: 0.002, 4: 0.003, 16: 0.004, 32: 0.008}  # gap grows with batch, as on the real T4
    rows = [(160, 192, c, decode_step(m, gpu, c, 256).time_s + g) for c, g in gap.items()]
    assert calibrate_step_overhead(m, gpu, rows) == pytest.approx(0.002)
    assert calibrate_step_overhead(m, gpu, rows, max_concurrency=None) == pytest.approx(0.0035)
    assert calibrate_step_overhead(m, gpu, rows[2:]) == pytest.approx(0.004)  # no c=1: lowest present


@pytest.mark.parametrize("label, model", [("fp16", "Qwen2.5-0.5B-Instruct"), ("awq", "Qwen2.5-0.5B-Instruct-AWQ")])
def test_calibrated_t4_overhead_reproduces_from_committed_run(label, model):
    import json
    from pathlib import Path

    from inferscout.predictor.error import mean_lengths
    from inferscout.predictor.roofline import CALIBRATED_STEP_OVERHEAD_S
    path = Path(__file__).resolve().parents[1] / f"experiments/phase1/results/qwen2.5-0.5b_{label}_t4/summary.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert all(r.get("source", "measured") != "synthetic" for r in rows) and all(r["label"] == label for r in rows)
    m = load_model(model)
    gpu = load_gpu(str(path.parents[3] / "phase0/results/fingerprint_tesla_t4.json"))
    fit = calibrate_step_overhead(m, gpu, [(*mean_lengths(r), r["concurrency"], r["itl_s"]["p50"]) for r in rows])
    assert fit == pytest.approx(CALIBRATED_STEP_OVERHEAD_S[("t4", label)], abs=5e-6)


def synthetic_row(concurrency, itl_p50, ttft_p50, tok_s):
    return {"source": "synthetic", "workload": "chat", "concurrency": concurrency, "num_ok": 10,
            "prompt_tokens_total": 1600, "output_tokens_total": 1920,
            "ttft_s": {"p50": ttft_p50}, "itl_s": {"p50": itl_p50}, "tpot_s": {"mean": itl_p50},
            "output_tokens_per_s": tok_s}


def test_error_table_signs_and_mare():
    m, gpu = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    pred = predict(m, gpu, 160, 192, 1)
    row = synthetic_row(1, itl_p50=2 * pred.itl_p50_s, ttft_p50=pred.ttft_s, tok_s=pred.output_tokens_per_s / 2)
    t = error_table([row], m, gpu)
    assert t[0]["itl_p50_s"]["rel_error"] == pytest.approx(-0.5)  # predicted half of measured: too optimistic
    assert t[0]["ttft_s"]["rel_error"] == pytest.approx(0.0)
    assert t[0]["output_tokens_per_s"]["rel_error"] == pytest.approx(1.0)
    assert mean_abs_rel_error(t)["itl_p50_s"] == pytest.approx(0.5)
    md = to_markdown(t, mean_abs_rel_error(t), "header")
    assert "(-50%)" in md and "| chat | 1 |" in md


def test_error_cli_on_synthetic_fixture(tmp_path, capsys):
    path = tmp_path / "synthetic_summary.jsonl"
    path.write_text("".join(json.dumps(synthetic_row(c, 0.008, 0.03, 100.0 * c)) + "\n" for c in (1, 4)))
    error_main([str(path), "--model", "Qwen2.5-0.5B-Instruct", "--gpu", "t4", "--calibrate"])
    out = capsys.readouterr().out
    assert "data source: synthetic" in out and "calibrated in-sample" in out


def test_long_context_decode_never_compute_bound_message():
    m, gpu = load_model("Qwen2.5-0.5B-Instruct-AWQ"), load_gpu("t4")
    assert compute_bound_batch(m, gpu, 1304) == float("inf")
    p = predict(m, gpu, 1280, 48, 8)
    assert "at any batch size" in p.explanations[0]


def test_cli_table(capsys):
    from inferscout.predictor.cli import main as cli_main
    cli_main(["--model", "Qwen2.5-0.5B-Instruct", "--gpu", "l4", "-c", "1", "16"])
    out = capsys.readouterr().out
    assert "spec, not measured" in out and "| 1 |" in out and "| 16 |" in out and "At concurrency 16" in out


# ---------- prefill counts transformer-layer weights only; dequantization is a named assumption ----------

def test_prefill_flops_exclude_embedding_table_per_token():
    m, gpu = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    p = 1000
    s = prefill(m, gpu, p)
    attention = 4 * m.layers * m.attn_dim * p * (p + 1) // 2
    assert s.flops == 2 * m.linear_params * p + 2 * m.embedding_params * 1 + attention
    # An embedding-per-token count would be 2 * embedding * p larger (272 GFLOPs here); make sure it's absent.
    assert s.flops < 2 * (m.linear_params + m.embedding_params) * p


def test_dequant_overhead_is_named_assumption_and_adjustable():
    import inspect

    from inferscout.predictor import roofline
    assert roofline.DEQUANT_COMPUTE_OVERHEAD == 0.0
    assert "ASSUMPTION - calibrate with real data" in inspect.getsource(roofline)
    gpu = load_gpu("t4")
    awq, fp16 = load_model("Qwen2.5-0.5B-Instruct-AWQ"), load_model("Qwen2.5-0.5B-Instruct")
    base, slow = prefill(awq, gpu, 1280), prefill(awq, gpu, 1280, dequant_overhead=0.3)
    assert slow.compute_s == pytest.approx(1.3 * base.compute_s) and slow.memory_s == base.memory_s
    assert prefill(fp16, gpu, 1280, dequant_overhead=0.3).compute_s == prefill(fp16, gpu, 1280).compute_s
    # memory-bound decode at batch 1 is unaffected
    assert predict(awq, gpu, 160, 192, 1, dequant_overhead=0.3).itl_p50_s == pytest.approx(predict(awq, gpu, 160, 192, 1).itl_p50_s)

import json

import pytest

from inferscout.harness.predict import (DEFAULT_FINGERPRINT, MIB, PROVISIONAL_OVERHEAD_BYTES, QWEN2_5_0_5B,
                                        ModelConfig, itl_floor_s, kv_bytes_per_token, kv_cache_tokens,
                                        predictions_markdown, ttft_floor_s, weight_bytes)

GIB = 2**30
# Round numbers so every expected value can be checked by hand.
TOY = ModelConfig(name="toy", params=1_000_000_000, num_layers=10, num_kv_heads=4, head_dim=100)
FP = {"gpu_name": "Test GPU", "total_memory_bytes": 10 * GIB, "memory_bandwidth_gbps": 200.0,
      "sustained_fp16_tflops": 20.0, "burst_fp16_tflops": 40.0}


def test_toy_by_hand():
    assert weight_bytes(TOY) == 2_000_000_000
    assert kv_bytes_per_token(TOY) == 2 * 10 * 4 * 100 * 2 == 16_000
    assert itl_floor_s(TOY, FP) == pytest.approx(0.010)  # 2e9 B / 200e9 B/s
    assert ttft_floor_s(TOY, FP, 1000) == pytest.approx(0.100)  # 2 * 1e9 * 1000 / 20e12
    assert ttft_floor_s(TOY, FP, 1000, "burst_fp16_tflops") == pytest.approx(0.050)


def test_kv_capacity_by_hand():
    kv = kv_cache_tokens(TOY, FP, gpu_memory_utilization=0.5, overhead_bytes=0)
    # budget 5 GiB = 5,368,709,120 B; minus 2e9 weights = 3,368,709,120 B; / 16,000 B = 210,544 tokens
    assert kv["budget_bytes"] == 5 * GIB
    assert kv["kv_cache_bytes"] == 3_368_709_120
    assert kv["kv_cache_tokens"] == 210_544


def test_overhead_from_fingerprint_or_provisional():
    assert kv_cache_tokens(TOY, FP)["overhead_bytes"] == PROVISIONAL_OVERHEAD_BYTES
    fp = {**FP, "cuda_context_bytes": 100 * MIB, "cublas_bytes": 50 * MIB}
    assert kv_cache_tokens(TOY, fp)["overhead_bytes"] == 150 * MIB


def test_usable_memory_caps_the_budget():
    fp = {**FP, "usable_memory_bytes": 3 * GIB}
    kv = kv_cache_tokens(TOY, fp, gpu_memory_utilization=0.9, overhead_bytes=0)
    assert kv["budget_bytes"] == 3 * GIB  # 0.9 * 10 GiB = 9 GiB, but only 3 GiB can be allocated


def test_model_bigger_than_budget_gives_zero_not_negative():
    kv = kv_cache_tokens(TOY, {**FP, "total_memory_bytes": GIB}, overhead_bytes=0)
    assert kv["kv_cache_tokens"] == 0 and kv["kv_cache_bytes"] == 0


def test_qwen_values_from_config():
    assert QWEN2_5_0_5B.head_dim == 64
    assert kv_bytes_per_token(QWEN2_5_0_5B) == 2 * 24 * 2 * 64 * 2 == 12_288
    assert weight_bytes(QWEN2_5_0_5B) == 988_065_536


def test_markdown_on_committed_fingerprint():
    fp = json.loads(DEFAULT_FINGERPRINT.read_text())
    md = predictions_markdown(QWEN2_5_0_5B, fp)
    assert "12,288 B" in md and "| 1,536 |" in md
    assert itl_floor_s(QWEN2_5_0_5B, fp) == pytest.approx(988_065_536 / 241.9e9)


def test_ttft_floor_excludes_embedding_per_token():
    fp = json.loads(DEFAULT_FINGERPRINT.read_text())
    m = QWEN2_5_0_5B
    layer = m.params - m.embedding_params  # 357,898,112
    expected = (2 * layer * 1536 + 2 * m.embedding_params) / (fp["sustained_fp16_tflops"] * 1e12)
    assert ttft_floor_s(m, fp, 1536) == pytest.approx(expected)
    assert expected * 1e3 == pytest.approx(53.6, abs=0.1)  # was 74.0 ms when the embedding was counted per token

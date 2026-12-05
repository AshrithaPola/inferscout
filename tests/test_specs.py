from inferscout.fingerprint.specs import GPU_SPECS, lookup
from inferscout.predictor.gpu import SPEC_L4, SPEC_T4


def test_lookup_by_device_name():
    assert lookup("Tesla T4")["fp16_tflops"] == 320 * 128 * 1.59e9 / 1e12  # 65.13
    assert lookup("NVIDIA L4")["fp16_tflops"] == 121.0  # 242 with sparsity / 2
    assert lookup("NVIDIA A100-SXM4-40GB") is None
    assert lookup("NVIDIA L40S") is None  # 'L4' must match a whole word, not a prefix


def test_every_spec_is_labeled_and_predictor_uses_them():
    assert all(s["source"].startswith("spec, not measured") for s in GPU_SPECS.values())
    assert SPEC_T4.fp16_tflops == GPU_SPECS["T4"]["fp16_tflops"] and SPEC_L4.bandwidth_gbps == 300.0

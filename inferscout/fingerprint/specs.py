"""Spec-sheet numbers per GPU model: every value here is "spec, not measured".

Used to report "% of spec" and to sanity-check measurements (beating the spec means a timing bug).
Looked up by device name, so the same Phase 0 scripts run on a T4 or an L4.
"""

import subprocess
from typing import Any

GIB = 2**30

GPU_SPECS: dict[str, dict[str, Any]] = {
    "T4": {
        "name": "Tesla T4",
        # 320 Tensor Cores x 128 fp16 FLOPs/clock x 1.59 GHz; 2560 CUDA cores x 2 (FMA) x 1.59 GHz.
        "fp16_tflops": 320 * 128 * 1.59e9 / 1e12,
        "fp32_tflops": 2560 * 2 * 1.59e9 / 1e12,
        "bandwidth_gbps": 320.0,
        "memory_bytes": 16 * GIB,
        "power_w": 70,
        "spec_clock_mhz": 1590,
        "source": "spec, not measured: T4 values as recorded in Phase 0 (65 TFLOPS fp16, 8.1 fp32, 320 GB/s, 16 GB, 70 W, 1590 MHz)",
    },
    "L4": {
        "name": "NVIDIA L4",
        # NVIDIA lists 242 TFLOPS fp16 Tensor Core "shown with sparsity"; dense is half.
        "fp16_tflops": 121.0,
        "fp32_tflops": 30.3,
        "bandwidth_gbps": 300.0,
        "memory_bytes": 24 * GIB,
        "power_w": 72,
        "spec_clock_mhz": None,  # not on the product page; use nvidia-smi clocks.max.sm at run time
        "source": "spec, not measured: https://www.nvidia.com/en-us/data-center/l4/ (fetched 2026-12-05)",
    },
}


def lookup(device_name: str) -> dict | None:
    """'Tesla T4' -> T4 spec, 'NVIDIA L4' -> L4 spec, unknown -> None."""
    words = device_name.upper().replace("-", " ").split()
    for key, spec in GPU_SPECS.items():
        if key in words:
            return spec
    return None


def query_max_sm_clock_mhz() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=10).stdout
        return int(out.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

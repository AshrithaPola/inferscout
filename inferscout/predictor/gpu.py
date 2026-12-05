"""GPU capabilities for the roofline: measured (from a Phase 0 fingerprint) or spec sheet.

Spec-sheet entries are labeled "spec, not measured". Phase 0 showed the T4's sustained fp16
throughput is ~32% of its spec (70 W power cap), so a spec-based prediction is optimistic until
the GPU is fingerprinted.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from inferscout.fingerprint.specs import GPU_SPECS

ROOT = Path(__file__).resolve().parents[2]
GIB = 2**30


@dataclass(frozen=True)
class GPU:
    name: str
    fp16_tflops: float  # dense fp16 Tensor Core FLOP/s used for prediction (sustained if measured)
    bandwidth_gbps: float
    total_memory_bytes: int  # memory visible to CUDA (measured) or on the box (spec)
    source: str  # "measured: <file>" or "spec, not measured: <url>"
    burst_fp16_tflops: float | None = None
    fixed_overhead_bytes: int = 0  # CUDA context + cuBLAS, if measured

    @property
    def ridge_flops_per_byte(self) -> float:
        return self.fp16_tflops * 1e12 / (self.bandwidth_gbps * 1e9)


def _from_spec(key: str) -> GPU:
    sp = GPU_SPECS[key]
    return GPU(name=sp["name"], fp16_tflops=sp["fp16_tflops"], bandwidth_gbps=sp["bandwidth_gbps"],
               total_memory_bytes=sp["memory_bytes"], source=sp["source"])


SPEC_T4 = _from_spec("T4")
SPEC_L4 = _from_spec("L4")
SPECS = {"t4": SPEC_T4, "l4": SPEC_L4}


def from_fingerprint(path: Path) -> GPU:
    fp = json.loads(Path(path).read_text())
    overhead = fp.get("cuda_context_bytes", 0) + fp.get("cublas_bytes", 0)
    return GPU(
        name=fp["gpu_name"],
        fp16_tflops=fp["sustained_fp16_tflops"],
        bandwidth_gbps=fp["memory_bandwidth_gbps"],
        total_memory_bytes=fp["total_memory_bytes"],
        source=f"measured: {Path(path).name}",
        burst_fp16_tflops=fp.get("burst_fp16_tflops"),
        fixed_overhead_bytes=overhead,
    )


def load_gpu(name: str) -> GPU:
    """'t4' -> measured T4 fingerprint if committed, else spec; 't4-spec' / 'l4' -> spec sheet;
    a path -> that fingerprint file."""
    p = Path(name)
    if p.exists():
        return from_fingerprint(p)
    key = name.lower().removesuffix("-spec")
    if not name.lower().endswith("-spec"):
        measured = {"t4": ROOT / "experiments/phase0/results/fingerprint_tesla_t4.json",
                    "l4": ROOT / "experiments/phase0/results/fingerprint_nvidia_l4.json"}.get(key)
        if measured and measured.exists():
            return from_fingerprint(measured)
    return SPECS[key]

"""Phase 0, step 5: measure how much GPU memory PyTorch can actually allocate.

Run as a fresh process, before anything else touches the GPU:
    python experiments/phase0/05_memory.py
Saves results/memory_<gpu>.json and adds cuda_context_bytes / cublas_bytes / usable_memory_bytes
to results/fingerprint_<gpu>.json. Results are saved BEFORE the sanity checks, so a failed check
never loses the measurement; a failed check exits non-zero after printing what went wrong.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so the script runs without installing the package

import torch

from inferscout.fingerprint import update_fingerprint
from inferscout.fingerprint.memory import check_usable_memory, measure_usable_memory

from inferscout.fingerprint.specs import lookup

GIB = 2**30
_spec = lookup(torch.cuda.get_device_name())
BOX_BYTES = _spec["memory_bytes"] if _spec else None  # physical memory on the spec sheet (16 GB T4, 24 GB L4)

r = measure_usable_memory()
if r["already_initialized"]:
    print("WARNING: CUDA was already initialized; nvidia-smi 'before' includes this process.")

# Save first: the numbers are the point of the run, the checks only judge them.
results = ROOT / "experiments/phase0/results"
gpu = torch.cuda.get_device_name().lower().replace(" ", "_")
(results / f"memory_{gpu}.json").write_text(json.dumps(r, indent=2))
update_fingerprint(results / f"fingerprint_{gpu}.json", cuda_context_bytes=r["context_bytes"],
                   cublas_bytes=r["cublas_bytes"], usable_memory_bytes=r["usable_bytes"])
print(f"Saved results/memory_{gpu}.json and updated results/fingerprint_{gpu}.json\n")


def mib(x):
    return "None" if x is None else f"{x / 2**20:,.0f} MiB"


print(f"Physical on the box (spec):        {'unknown' if BOX_BYTES is None else f'{BOX_BYTES / GIB:.2f} GiB'}")
print(f"Total visible to CUDA:             {r['total_bytes'] / GIB:.2f} GiB  (after ECC + driver reserve, step 2)")
print(f"nvidia-smi used: before / +context / +cuBLAS: "
      f"{mib(r['smi_used_before_bytes'])} / {mib(r['smi_used_after_context_bytes'])} / "
      f"{mib(r['smi_used_after_cublas_bytes'])}")
print(f"CUDA context (total - free):       {mib(r['context_bytes'])}")
print(f"cuBLAS (first matmul):             {mib(r['cublas_bytes'])}")
print(f"Allocator after cuBLAS: allocated / reserved / cached: "
      f"{mib(r['allocated_after_cublas_bytes'])} / {mib(r['reserved_after_cublas_bytes'])} / "
      f"{mib(r['cached_after_cublas_bytes'])}")
print(f"Usable by torch tensors:           {r['usable_bytes'] / GIB:.2f} GiB  "
      f"= {100 * r['usable_bytes'] / r['total_bytes']:.1f}% of total"
      + ("" if BOX_BYTES is None else f", {100 * r['usable_bytes'] / BOX_BYTES:.1f}% of the box"))
print(f"Usable - free after setup:         {(r['usable_bytes'] - r['free_after_cublas_bytes']) / 2**20:+,.1f} MiB")
print(f"Free left when full:               {mib(r['free_when_full_bytes'])}")
print(f"Allocator reserved when full:      {r['reserved_when_full_bytes'] / GIB:.2f} GiB")

problems = check_usable_memory(r)
for p in problems:
    print(f"CHECK FAILED: {p}")
if problems:
    sys.exit(1)
print("\nSanity checks passed.")

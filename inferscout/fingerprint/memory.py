"""Usable GPU memory: how much of the card PyTorch can actually fill (room for weights + KV cache)."""

import subprocess

import torch

MIB = 2**20

# Slack allowed in the "usable <= free after setup + cached" check. The 2 MiB tail grab and the
# allocator's block rounding make a few MiB of disagreement normal; more than this means the
# accounting model below is wrong and the run should be looked at.
CHECK_TOLERANCE_BYTES = 32 * MIB


def _smi_used_bytes():
    # shortcut: nvidia-smi GPU 0 only, same single-GPU assumption as device_info.py
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits", "--query-gpu=memory.used"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
        return int(out.strip()) * MIB
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _grab(chunk_bytes: int, held: list) -> None:
    try:
        while True:
            held.append(torch.empty(chunk_bytes, dtype=torch.uint8, device="cuda"))
    except torch.cuda.OutOfMemoryError:
        pass


def measure_usable_memory() -> dict:
    """Run in a fresh process: the 'before' reading must come before this process touches CUDA."""
    already_initialized = torch.cuda.is_initialized()
    used_before = _smi_used_bytes()

    free_after_context, total = torch.cuda.mem_get_info()  # first CUDA call creates the context
    used_after_context = _smi_used_bytes()

    a = torch.randn(1024, 1024, dtype=torch.float16, device="cuda")
    (a @ a).sum().item()  # first matmul loads cuBLAS and its workspace
    del a
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free_after_cublas = torch.cuda.mem_get_info()[0]
    used_after_cublas = _smi_used_bytes()
    # Memory the caching allocator holds from the driver. The driver reports all of it as "used",
    # so it is missing from free_after_cublas, yet the grab loop below can hand it out again.
    # allocated = live tensors (incl. the cuBLAS workspace, which PyTorch allocates through
    # its own allocator); cached = reserved but not backing any live tensor.
    allocated_after_cublas = torch.cuda.memory_allocated()
    reserved_after_cublas = torch.cuda.memory_reserved()

    held: list = []
    for chunk_mib in (256, 2):  # big chunks to go fast, then 2 MiB (the allocator's granularity) for the tail
        _grab(chunk_mib * MIB, held)
    usable = sum(t.numel() for t in held)
    free_when_full = torch.cuda.mem_get_info()[0]
    reserved_when_full = torch.cuda.memory_reserved()
    del held
    torch.cuda.empty_cache()

    return {
        "already_initialized": already_initialized,  # True = 'before' already includes this context
        "total_bytes": total,
        "smi_used_before_bytes": used_before,
        "smi_used_after_context_bytes": used_after_context,
        "smi_used_after_cublas_bytes": used_after_cublas,
        "free_after_context_bytes": free_after_context,
        "free_after_cublas_bytes": free_after_cublas,
        "allocated_after_cublas_bytes": allocated_after_cublas,
        "reserved_after_cublas_bytes": reserved_after_cublas,
        "cached_after_cublas_bytes": reserved_after_cublas - allocated_after_cublas,
        "context_bytes": total - free_after_context,
        "cublas_bytes": free_after_context - free_after_cublas,
        "usable_bytes": usable,
        "free_when_full_bytes": free_when_full,
        "reserved_when_full_bytes": reserved_when_full,
    }


def check_usable_memory(r: dict, tolerance_bytes: int = CHECK_TOLERANCE_BYTES) -> list[str]:
    """Sanity checks on a measure_usable_memory() result. Returns problems; empty list = OK.

    Pure function (no GPU) so it can be unit-tested and run after the results are already saved.
    """
    problems = []
    # Tensors can come from memory that was free after setup, or from blocks the caching
    # allocator already held (counted as "used" by the driver, so absent from free_after_cublas).
    ceiling = r["free_after_cublas_bytes"] + r.get("cached_after_cublas_bytes", 0)
    overshoot = r["usable_bytes"] - ceiling
    if overshoot > tolerance_bytes:
        problems.append(
            f"usable {r['usable_bytes'] / MIB:,.0f} MiB exceeds free-after-setup + cached "
            f"{ceiling / MIB:,.0f} MiB by {overshoot / MIB:,.1f} MiB (tolerance {tolerance_bytes / MIB:.0f} MiB)"
        )
    if r["usable_bytes"] <= 0.9 * r["free_after_cublas_bytes"]:
        problems.append("grab stopped early (usable <= 90% of free after setup): another process using the GPU?")
    return problems

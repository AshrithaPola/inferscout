"""Step 5 memory measurement, tested on a simulated GPU (no CUDA needed).

The fake models two layers: the driver (what mem_get_info / nvidia-smi see) and PyTorch's caching
allocator (memory_reserved / memory_allocated). The bug from the 743271c Colab run: blocks still
cached by the allocator after the cuBLAS step count as "used" to the driver, so they are missing
from free_after_cublas, but the grab loop gets them back, making usable > free_after_cublas.
"""

import sys
import types

import pytest

try:
    import torch  # noqa: F401
except ImportError:  # memory.py imports torch at module level; a stub is enough since we replace it
    sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace())

from inferscout.fingerprint import memory

MIB = 2**20
TOTAL = 14912 * MIB  # T4 total visible to CUDA (step 2)
CONTEXT = 105 * MIB  # measured on Colab at 743271c
CUBLAS = 48 * MIB


class FakeOOM(Exception):
    pass


class FakeTensor:
    def __init__(self, gpu, nbytes):
        self.gpu, self.nbytes = gpu, nbytes

    def numel(self):
        return self.nbytes  # uint8 tensors: one element per byte

    def __matmul__(self, other):
        return self

    def sum(self):
        return self

    def item(self):
        return 0.0


class FakeGPU:
    """Driver + caching allocator. Freed tensor memory stays cached unless empty_cache can release it."""

    def __init__(self, cached_survives_empty_cache: int = 0):
        self.driver_used = 0  # bytes the driver counts as used by this process
        self.allocated = 0  # bytes behind live tensors
        self.reserved = 0  # bytes the allocator holds from the driver
        self.initialized = False
        # Bytes that stay cached through empty_cache (e.g. blocks the allocator can't release yet).
        self.sticky_cache = cached_survives_empty_cache

    # -- driver --
    def mem_get_info(self):
        if not self.initialized:
            self.initialized = True
            self.driver_used += CONTEXT
        return TOTAL - self.driver_used, TOTAL

    # -- allocator --
    def alloc(self, nbytes):
        cached = self.reserved - self.allocated
        if nbytes > cached:
            need = nbytes - cached
            if self.driver_used + need > TOTAL:
                raise FakeOOM()
            self.driver_used += need
            self.reserved += need
        self.allocated += nbytes
        return FakeTensor(self, nbytes)

    def empty_cache(self):
        release = max(0, self.reserved - self.allocated - self.sticky_cache)
        self.reserved -= release
        self.driver_used -= release

    def torch_module(self):
        gpu = self

        def randn(*shape, dtype=None, device=None):
            gpu.mem_get_info()  # touching CUDA creates the context if needed
            if not getattr(gpu, "cublas_loaded", False):  # first CUDA work: cuBLAS workspace
                gpu.cublas_loaded = True
                gpu.driver_used += CUBLAS
            # The test matmul's temporaries: 2 MiB input + 2 MiB output, freed right away -> cached.
            gpu.alloc(4 * MIB)
            gpu.allocated -= 4 * MIB
            return FakeTensor(gpu, 0)

        def empty(nbytes, dtype=None, device=None):
            return gpu.alloc(nbytes)

        cuda = types.SimpleNamespace(
            is_initialized=lambda: gpu.initialized,
            mem_get_info=gpu.mem_get_info,
            empty_cache=gpu.empty_cache,
            synchronize=lambda: None,
            memory_allocated=lambda: gpu.allocated,
            memory_reserved=lambda: gpu.reserved,
            OutOfMemoryError=FakeOOM,
        )
        return types.SimpleNamespace(cuda=cuda, randn=randn, empty=empty, float16="f16", uint8="u8")


def run_fake(monkeypatch, gpu):
    monkeypatch.setattr(memory, "torch", gpu.torch_module())
    monkeypatch.setattr(memory, "_smi_used_bytes", lambda: gpu.driver_used)
    return memory.measure_usable_memory()


def test_clean_allocator_usable_fits_in_free(monkeypatch):
    r = run_fake(monkeypatch, FakeGPU())
    assert r["context_bytes"] == CONTEXT
    assert r["cublas_bytes"] == CUBLAS
    assert r["cached_after_cublas_bytes"] == 0
    assert r["usable_bytes"] <= r["free_after_cublas_bytes"]
    assert memory.check_usable_memory(r) == []


def test_cached_blocks_make_usable_exceed_free_but_check_passes(monkeypatch):
    # The 743271c failure: 4 MiB of matmul temporaries stay cached through empty_cache.
    r = run_fake(monkeypatch, FakeGPU(cached_survives_empty_cache=4 * MIB))
    assert r["cached_after_cublas_bytes"] == 4 * MIB
    # cuBLAS as measured by the driver now includes the cached blocks:
    assert r["cublas_bytes"] == CUBLAS + 4 * MIB
    # Old check would crash here:
    assert r["usable_bytes"] > r["free_after_cublas_bytes"]
    # ...but never beyond free + cached (the 2 MiB tail grab can leave up to 2 MiB unclaimed):
    assert r["free_after_cublas_bytes"] < r["usable_bytes"] <= r["free_after_cublas_bytes"] + 4 * MIB
    # New check accounts for the cache:
    assert memory.check_usable_memory(r) == []


def result(free, usable, cached=0):
    return {"free_after_cublas_bytes": free, "usable_bytes": usable, "cached_after_cublas_bytes": cached}


@pytest.mark.parametrize("over_mib, ok", [(0, True), (32, True), (33, False)])
def test_check_tolerance_boundary(over_mib, ok):
    free = 14000 * MIB
    r = result(free, free + 10 * MIB + over_mib * MIB, cached=10 * MIB)
    assert (memory.check_usable_memory(r) == []) is ok


def test_check_overshoot_message_names_the_numbers():
    (msg,) = memory.check_usable_memory(result(1000 * MIB, 1100 * MIB))
    assert "exceeds" in msg and "100.0 MiB" in msg


def test_check_flags_early_stop():
    (msg,) = memory.check_usable_memory(result(1000 * MIB, 800 * MIB))
    assert "stopped early" in msg


def test_check_works_on_old_results_without_cached_field():
    r = {"free_after_cublas_bytes": 1000 * MIB, "usable_bytes": 1000 * MIB}
    assert memory.check_usable_memory(r) == []

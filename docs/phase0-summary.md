# Phase 0 summary: T4 hardware fingerprint

**Status:** complete. The step 5 rerun (fixed script) confirmed usable memory at 14.42 GiB.
**GPU:** NVIDIA Tesla T4 on free Colab, compute capability 7.5, ECC on, 70 W power limit, 1590 MHz max SM clock, CUDA 13.0, torch 2.11.0+cu130.
**Sources:** [`experiments/phase0/results/`](../experiments/phase0/results/) (`fingerprint_tesla_t4.json`, `matmul_tesla_t4.json`, `bandwidth_tesla_t4.json`) and the [learning log](learning-log.md). Every number below comes from those files; nothing here was measured fresh.

## Spec vs measured

| Quantity | Spec sheet | Measured | Measured / spec | Source |
|---|---|---|---|---|
| fp16 Tensor Core throughput, short burst | 65.1 TFLOPS | **31.98 TFLOPS** (first 20 runs of N=2048, ~15 ms) | 49% | `burst_fp16_tflops` |
| fp16 Tensor Core throughput, sustained | 65.1 TFLOPS | **20.52 TFLOPS** (last 20% of a 30 s N=8192 run) | 32% | `sustained_fp16_tflops` |
| fp32 throughput, sustained | 8.14 TFLOPS | **3.89 TFLOPS** (N=4096) | 48% | `sustained_fp32_tflops` |
| Memory bandwidth (device-to-device copy, read + write) | 320 GB/s | **241.9 GB/s** (median of 20, 1% min/max spread) | 76% | `memory_bandwidth_gbps` |
| Memory | 16 GiB physical | **14.56 GiB** visible to CUDA; **14.42 GiB** fillable by tensors | 90% of the box | `total_memory_bytes`, learning log step 5 |
| Ridge point (fp16 FLOPs per byte of DRAM traffic) | ~269 (65.1 TFLOPS / 241.9 GB/s) | **~85** sustained (20.52 / 241.9); up to ~96 using run 1's 23.34 TFLOPS; ~132 burst (31.98 / 241.9) | ~0.32× | derived |

Memory breakdown (16 GiB → 14.42 GiB):

| Step | Amount | Remaining |
|---|---|---|
| Physical GDDR6 | | 16.00 GiB |
| ECC check bits (1/16) | −1.00 GiB | 15.00 GiB (15360 MiB, nvidia-smi) |
| Driver / firmware reservation | −448 MiB | 14.56 GiB (CUDA "total") |
| CUDA context (this process) | −105 MiB | |
| cuBLAS workspace (first matmul) | −48 MiB | |
| Fillable by PyTorch tensors | | **14.42 GiB** |

Note on the ridge point: the "spec" ridge of ~269 divides spec compute by *measured* bandwidth, as the learning log does. Using spec numbers for both (65.1 TFLOPS / 320 GB/s) gives ~204.

## Key findings

1. **The 70 W power cap, not cuBLAS, sets the T4's real compute.** Under sustained fp16 load the SM clock drops to ~555–615 MHz (~37% of 1590 MHz), with nvidia-smi reporting reason `0x4` (software power cap) the whole time. At that clock the theoretical peak is 320 Tensor Cores × 128 FLOPs/clock × 0.6 GHz ≈ 24.6 TFLOPS, and large matmuls reach ~86–88% of it. The kernels are efficient; the card cannot power them at full clock.
2. **Burst and sustained throughput differ by ~1.5×.** The first ~15 ms of work runs at ~32 TFLOPS before the power controller reduces the clock; after that it is ~20.5 TFLOPS. A benchmark that times only a few short runs reports the burst number and overstates what a busy server gets.
3. **Bandwidth is 76% of spec and very stable** (4.42–4.45 ms per 1.07 GB copy, two fresh runs within 0.1%). A copy does not hit the power cap the way Tensor Core math does. Timing without `torch.cuda.synchronize()` / CUDA events gave an impossible 9553 GB/s, because kernel launches return before the GPU finishes.
4. **The measured ridge point is ~85 FLOPs/byte, about a third of the ~269 spec ridge.** Batched fp16 decode does roughly B FLOPs per weight byte at batch size B, so on a T4 it should stop being memory-bound around batch ≈ 85, not ≈ 270. Throughput gains from adding concurrency should flatten much earlier than the spec suggests.
5. **Only ~14.4 GiB of the "16 GB" is available to a model server** (weights + KV cache + activations). For a 3B fp16 model (~5.6 GiB of weights) that leaves ~8.8 GiB, before vLLM's own overheads.

## What the Phase 3 predictor should use

- **Prefill (compute-bound) on a loaded server:** `sustained_fp16_tflops` = 20.52. Use `burst_fp16_tflops` = 31.98 only as an optimistic bound for a single request on an idle GPU. Using the 65 TFLOPS spec would predict TTFT about 3× too fast.
- **Decode (memory-bound at small batch):** `memory_bandwidth_gbps` = 241.9. Example: a 3 GB fp16 model needs ≥ 3 / 241.9 s ≈ 12.4 ms per token per forward pass, so ≤ ~80 tokens/s for one user.
- **Memory-bound vs compute-bound switch:** ridge ≈ 85 FLOPs/byte (sustained). Report predictions against both the sustained and burst ridges until Phase 1 data shows which one real serving matches.
- **Capacity:** `usable_memory_bytes` (14.42 GiB, confirmed by the step 5 rerun) minus model weights = space for KV cache and activations. Treat free memory as a snapshot: it is shared with every process on the GPU.
- **Report error per regime.** If prefill predictions miss by a consistent factor, the burst/sustained choice is the first thing to check.

## Open items

- ~~Rerun step 5~~ Done (2026-12-05): usable 14.42 GiB; usable − free after setup = +2.2 MiB with 12 MiB still cached after cuBLAS. The first run's crash was that ~2 MiB gap meeting a zero-tolerance check, not a large cache.
- fp32 numbers are recorded for completeness; InferScout serves fp16 (the T4 has no bf16), so Phase 3 does not use them.

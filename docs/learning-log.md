# Learning Log

One entry per experiment. Newest at the top.

<!-- Copy this template for each new entry. -->

## YYYY-MM-DD: <Experiment name>

- **Phase:**
- **Experiment:** What I ran, on which GPU and with which settings.
- **What I predicted:** What I expected to happen, and why.
- **What happened:** The actual numbers.
- **Why:** The explanation for the result, including where my prediction was wrong.
- **Interview-ready one-liner:** One sentence I could say in an interview.

## 2026-12-05: Phase 2 quality: fp16 vs AWQ Qwen2.5-0.5B on GSM8K

- **Phase:** 2 (Quality eval)
- **Experiment:** Colab T4, branch `auto/build-ahead` at 8264d3a, `notebooks/phase2_quality.ipynb`. 200 GSM8K test questions (`data/quality/gsm8k_test_sample200.jsonl`), the same prompt for both models ("solve step by step, end with 'Answer: <number>'"), temperature 0, `max_tokens` 512, vLLM 0.34.0 chat endpoint. fp16 `Qwen/Qwen2.5-0.5B-Instruct` vs `Qwen/Qwen2.5-0.5B-Instruct-AWQ`, then a paired comparison with a 3-point gate. Results: `experiments/phase2/results/`. Each model took about 3 minutes, model load included.
- **What I predicted:** no accuracy prediction was written down before the run. The only numbers on record were the synthetic placeholder in `data/synthetic/quality_drops_synthetic.json` (AWQ 1.5 points below fp16, made up so the recommender could run) and `docs/phase2-design.md`'s expectation that with 200 questions most verdicts would come out inconclusive.
- **What happened:**

  | | fp16 | AWQ |
  |---|---|---|
  | Correct | 83 / 200 = **41.5%** (95% CI 34.9–48.4) | 61 / 200 = **30.5%** (95% CI 24.5–37.2) |
  | No answer found / errors | 0 / 0 | 0 / 0 |
  | Mean output tokens | 300 | 285 |
  | Hit the 512-token cap | 8 (all wrong) | 6 (all wrong) |

  - Paired: both correct 41, both wrong 97, **only fp16 correct 42, only AWQ correct 20**.
  - **Drop 11.0 points, 95% CI 3.4–18.6, McNemar p = 0.007. Verdict: fail**, and conclusive: the whole interval is above the 3-point gate.
  - I re-scored all 400 outputs locally with `inferscout/quality/scoring.py` and recomputed the comparison: identical.
- **Why:**
  - **The placeholder was 7× too optimistic.** An 11-point drop is large. A likely reason (not tested here): a 0.5B model has few parameters to spare, so rounding each weight to 4 bits removes a bigger share of what it knows than in a 7B model. And a GSM8K answer is a chain of steps, so a small error early in the chain makes the final number wrong.
  - **The result is conclusive even though the two accuracy intervals overlap** (34.9–48.4 vs 24.5–37.2). The paired test only uses the 62 questions where the models disagree. 42 of those went to fp16 and 20 to AWQ. If AWQ were as good as fp16, a 42/20 split would happen by chance less than 1% of the time (p = 0.007).
  - **AWQ does not just lose answers; it changes them.** It got 20 questions right that fp16 got wrong. Quantization moves the model's output on many questions, and the net effect is a loss.
  - The 512-token cap didn't distort the comparison: 8 vs 6 capped answers, all wrong for both models.
- **What it changes:** the recommender, given the real comparison, now rejects AWQ ("accuracy drop 11.0 pts > 2 allowed") and picks fp16 at concurrency 16 for chat. With the synthetic placeholder it had picked AWQ (`experiments/phase1/results/recommend_chat_t4.md`). Making that first real run work exposed a bug: the recommender matched the compare file's run labels (`qwen2.5-0.5b_awq_t4`) against model names (`Qwen2.5-0.5B-Instruct-AWQ`), found no verdict for either model, and rejected everything without saying why. Fixed, with tests: labels map to models through each run's `summary.json`, and every quality rejection is now printed.
- **Interview-ready one-liner:** "On a T4, 4-bit AWQ made Qwen2.5-0.5B decode 1.5× faster and serve ~30% more tokens per second, but it lost 11 points on GSM8K (41.5% → 30.5%, paired 95% CI 3.4–18.6). So my recommender rejects it and serves fp16. That's the point of making the recommender quality-aware: the fastest config was the wrong answer."

## 2026-12-05: Clean Phase 1 rerun: fresh prompts at every level

- **Phase:** 1 (Benchmark harness)
- **Experiment:** Colab T4, branch `auto/build-ahead` at 8264d3a: the same sweeps as the first run (chat c = 1, 4, 16; rag c = 1, 4; batch c = 32) for fp16 and AWQ Qwen2.5-0.5B-Instruct, now with fresh prompt contents for every level and every warm-up (`prompts_fresh_per_level: true`). The results replace the first run's in `experiments/phase1/results/qwen2.5-0.5b_{fp16,awq}_t4/`.
- **What I predicted:** (from the first-run entry below) rag c = 4 TTFT had been measured on cached prompts, so with fresh prompts it would rise well above ~45 ms and rag c = 4 throughput would fall. Chat and batch have short prompts, so they would barely move, and ITL p50 would not change.
- **What happened:**

  | | fp16: first run → clean | AWQ: first run → clean |
  |---|---|---|
  | rag c = 4, TTFT p50 | 45 → **232 ms** | 42 → **273 ms** |
  | rag c = 4, output tokens/s | 432 → **180** | 577 → **193** |
  | rag c = 4, TPOT mean | 8.0 → 16.4 ms | 5.8 → 13.8 ms |
  | rag c = 4, ITL p50 | 7.5 → 7.8 ms | 5.3 → 5.6 ms |
  | chat c = 1, ITL p50 | 5.87 → 6.05 ms | 3.95 → 4.03 ms |
  | chat c = 16, output tokens/s | 1,533 → 1,501 | 1,807 → 1,945 |
  | rag c = 1, TTFT p50 | 185 → 186 ms | 189 → 194 ms |

  - Recalibrated per-step overhead (median gap over the c = 1 rows): **fp16 2.25 ms** (chat 1.95, rag 2.54), **AWQ 2.31 ms** (chat 2.12, rag 2.49). The first run gave 2.06 / 2.20 ms. With the new values, predicted ITL at c = 1 and chat c = 4 is within ±5% of measured for both models.
  - AWQ decode speedup at chat c = 1: 6.05 / 4.03 = **1.50×**. The predictor with both overheads gives (4.10 + 2.25) / (1.91 + 2.31) = 1.50×.
- **Why:**
  - **The prediction held.** The prefix cache had made rag c = 4 look ~5× faster to the first token and 2.4–3× higher in throughput than it is. TPOT doubled because other requests' ~1,260-token prefills now really run between a request's decode steps. ITL p50 barely moved, because most gaps between tokens don't have a prefill in them.
  - **rag TTFT is now higher at c = 4 than at c = 1 (232 vs 186 ms), as it should be.** A new request often arrives while another request's long prefill is running and has to wait for it.
  - **AWQ prefill is a little slower than fp16:** rag TTFT +4% at c = 1 and +17% at c = 4. Prefill is compute-bound, so 4-bit weights save nothing there, and unpacking them costs extra math. This is the effect `DEQUANT_COMPUTE_OVERHEAD` is meant to capture. I left it at 0: the TTFT model is already 3–4× too optimistic for both models, so fitting a 4–17% term on top of that would be noise.
  - **The overhead rose ~0.1–0.2 ms between the two runs** although ITL at c = 1 wasn't affected by the cache. Each Colab session gets a different T4 machine (and CPU), and part of this overhead is CPU work per step. Expect ~10% run-to-run variation in it.
- **Interview-ready one-liner:** "My first benchmark reused the same prompts at every concurrency level, and vLLM's prefix cache made long-prompt TTFT look 5× better under load than it was: 45 ms vs 232 ms. I caught it from a per-request pattern, where exactly the warm-up prompts were fast, fixed the harness to send fresh prompts, and reran. Throughput for that workload dropped from 432 to 180 tokens/s."

## 2026-12-05: First serving benchmark: Qwen2.5-0.5B fp16 vs AWQ on vLLM

- **Phase:** 1 (Benchmark harness)
- **Experiment:** Colab T4, branch `auto/build-ahead`, `notebooks/phase1_run.ipynb` (plus the AWQ cell from `docs/gpu-runbook.md`). vLLM serving `Qwen/Qwen2.5-0.5B-Instruct` (fp16) and then `Qwen/Qwen2.5-0.5B-Instruct-AWQ`, `--dtype half --max-model-len 2048 --gpu-memory-utilization 0.85`. Harness workloads, both models: chat (c = 1, 4, 16), rag (c = 1, 4), batch (c = 32). Run at commit 1dcc2ee, vLLM 0.34.0. Every number below is from that run's files, which were committed until the clean rerun (entry above) replaced them; the AWQ figures from an even earlier console run (4.1 ms, 1.44×) had already been replaced.
- **Superseded:** this run sent the same prompts at every concurrency level, so its TTFT after each workload's first level, and its rag c = 4 throughput, were inflated by vLLM's prefix cache. The clean rerun (entry above) measures by how much and replaces these files. The ITL, weights and KV-cache findings below still hold.
- **What I predicted:** the roofline floors in the "Predictions" section of `docs/phase1-design.md`, made before the run: ITL floor 4.08 ms (fp16) and ~1.9 ms (AWQ); AWQ decode ~2.1× faster, not 4×, because the fp16 embedding matrix is 59% of AWQ's bytes per step; weights 0.92 / 0.43 GiB; KV cache ≤ 988k tokens (fp16) and ≤ ~1.04M (AWQ), as upper bounds because activation memory isn't subtracted.
- **What happened:**

  | | Predicted | Measured | Measured / predicted |
  |---|---|---|---|
  | ITL p50, fp16, chat c = 1 | ≥ 4.08 ms (floor) | **5.87 ms** | 1.44× (+1.8 ms) |
  | ITL p50, AWQ, chat c = 1 | ≥ 1.86 ms (floor) | **3.95 ms** | 2.12× (+2.1 ms) |
  | AWQ decode speedup over fp16 (chat c = 1) | 2.1× | **1.49×** | |
  | Output tokens/s, chat c = 16 (fp16 / AWQ) | | **1,533 / 1,807** | AWQ +18% |
  | Weights | 0.92 / 0.43 GiB | **0.93 / 0.43 GiB** | matches |
  | KV cache (fp16 / AWQ) | ≤ 988k / ≤ ~1.04M tokens | **913k / 954k tokens** | ~92% / ~91% of the bound |

  - rag TTFT p50 was **185 ms at c = 1 but 45 ms at c = 4**. More concurrency can't make the first token faster. My first guess was a cold start, so I added warm-up before every level. The rerun's per-request data shows the real cause, **vLLM's prefix cache**: in the rag c = 1 level, requests 0–3 had TTFT ~30 ms and requests 4–31 had 130–240 ms. Requests 0–3 were exactly the 4 warm-up requests, whose prompts the server had already seen. The harness sent the same prompts at every level, so at c = 4 every prompt was already cached and its prefill was skipped. The vLLM log confirms `enable_prefix_caching=True` and a prefix-cache hit rate climbing to 53% during rag c = 4. **Fixed:** every level and every warm-up now gets its own random token contents, with the same lengths (`with_fresh_prompts()` in `inferscout/harness/workloads.py`). Until a rerun, TTFT is only trustworthy for each workload's first level, minus its first 4 requests.
  - **Calibrated per-step overhead: 2.06 ms (fp16), 2.20 ms (AWQ)** (`CALIBRATED_STEP_OVERHEAD_S` in `inferscout/predictor/roofline.py`). Each is the median of (measured ITL p50 − roofline step time) over the c = 1 rows: fp16 chat 1.77 / rag 2.35 ms, AWQ chat 2.04 / rag 2.36 ms. With it, predicted ITL at c = 1 and chat c = 4 is within ±5% of measured for both models (in-sample; reports in `prediction_error.md` next to each run). The gap is larger at higher concurrency: fp16 4.1 ms at c = 16 and 8.0 ms at c = 32; AWQ 4.2 and 7.5 ms. So there is also a cost **per running sequence** (scheduling, sampling, attention launches), roughly 0.2 ms per extra sequence, which the roofline does not model yet. Fitting one constant on all rows would give 2.76 ms and overpredict c = 1 by 17%.
  - **TTFT is 3–4× the roofline floor even without the cache:** rag c = 1 (new prompts, ~1,260 tokens) 185 ms (fp16) and 189 ms (AWQ) vs a 49 ms floor. AWQ prefill is no faster than fp16: prefill is compute-bound, and 4-bit weights only cut the bytes read. The roofline assumes prefill runs at the sustained 20.5 TFLOPS. vLLM on the T4 uses the `TRITON_ATTN` backend (FlashAttention 2 needs a newer GPU), and CUDA graphs only cover small batches, so long prefills run without them. Which of these costs the most is not measured yet.
- **Why:**
  - **The floors held:** every measured ITL is above its roofline floor, which is what a floor must do.
  - **A fixed ~2 ms per decode step sits on top of the memory time.** fp16: 5.87 − 4.08 = 1.8 ms; AWQ: 3.95 − 1.86 = 2.1 ms. This time doesn't depend on model size: it covers kernel launches, the scheduler, sampling and Python work per step. For a model this small it is a third (fp16) to half (AWQ) of every step.
  - **That fixed cost is why AWQ gained only 1.49×.** Quantization shrinks only the memory part of the step, and a fixed cost doesn't shrink. With one shared 2 ms overhead, the predicted speedup would be (4.08 + 2) / (1.86 + 2) = 1.58×, much closer to 1.49× than 2.1×. With each model's fitted overhead, the predictor gives (4.10 + 2.06) / (1.91 + 2.20) = 1.50×. AWQ's fitted overhead is only ~0.14 ms larger than fp16's (2.20 vs 2.06 ms; chat +0.27, rag +0.01 ms), so unpacking 4-bit weights adds little per decode step on the T4. (The first run's console numbers suggested ~0.4 ms; the rerun's files don't support that.)
  - **Weights matched** because they're simple arithmetic: parameters × bytes, with AWQ's fp16 embedding matrix counted in full.
  - **The KV cache came in at ~91–92% of the upper bound,** as expected. vLLM also reserves memory for activations (measured in its profiling forward pass) and CUDA graphs. The gap is (988k − 913k) × 12,288 B ≈ 0.86 GiB for fp16 and (1.04M − 954k) × 12,288 B ≈ 1.0 GiB for AWQ. Either way the pool holds ~900k tokens, ~20× what the largest sweep needs, so KV pressure played no part.
- **Interview-ready one-liner:** "My roofline predicted 4-bit AWQ would decode 2.1× faster than fp16 on a T4, after accounting for the fp16 embedding matrix. Measured, it was 1.49×, because every decode step also carries ~2 ms of fixed overhead that quantization can't shrink. For a 0.5B model that overhead is a third to half of each step, so I added it to the predictor as a calibrated parameter: 2.06 ms (fp16) and 2.20 ms (AWQ) on the T4. A second lesson: identical prompts at every concurrency level let vLLM's prefix cache skip the prefill, which made TTFT look 4× better at higher load, so my harness now sends fresh prompts at every level."

## 2026-10-31: Usable GPU memory (rerun with the fixed script: 2026-12-05)

- **Phase:** 0 (Hardware fingerprint), step 5
- **Experiment:** Colab T4, `experiments/phase0/05_memory.py` in a fresh process. Read nvidia-smi before touching CUDA, after creating the CUDA context, and after a first 1024×1024 fp16 matmul (loads cuBLAS). Then allocated `uint8` tensors (256 MiB chunks, then 2 MiB chunks) until out-of-memory, and summed them. First run at commit 743271c (crashed on its sanity check); rerun with the fixed script on branch `auto/build-ahead`.
- **What I predicted:** _(not recorded at the time; fill in if remembered)_
- **What happened:**
  - **Usable by tensors: 14.42 GiB** = 99.0% of the 14.56 GiB CUDA total, 90.1% of the 16 GiB on the box. Same value in the first run and the rerun.
  - **Rerun: usable − free after setup = +2.2 MiB; cached after cuBLAS = 12 MiB.** The fixed check (usable ≤ free after setup + cached + 32 MiB) passes: 2.2 MiB ≤ 12 + 32 MiB. Results saved to `memory_tesla_t4.json` and the fingerprint.
  - First run (743271c): nvidia-smi used before / +context / +cuBLAS = 0 / 105 / 153 MiB, so CUDA context 105 MiB and cuBLAS 48 MiB. Free left when full 8 MiB; allocator reserved when full 14.43 GiB. It then crashed on `assert usable_bytes <= free_after_cublas_bytes` before saving anything.
- **Why (the old crash):**
  - PyTorch does not return freed tensor memory to the driver. Its caching allocator keeps freed blocks and reuses them, because asking the driver (`cudaMalloc`) is slow. `torch.cuda.memory_allocated()` counts bytes behind live tensors; `torch.cuda.memory_reserved()` counts everything the allocator holds from the driver. The difference is the cache.
  - nvidia-smi and `torch.cuda.mem_get_info()` ask the driver, so cached blocks count as **used** there. They are missing from "free after setup", but the grab loop gets them back from the cache.
  - **The rerun measured the size of the effect: it is small.** 12 MiB were still cached after the cuBLAS step, and tensors filled 2.2 MiB more than "free after setup". That gap is well inside the 12 MiB cache, so the cache explains it. The old check required usable ≤ free with **zero tolerance**, so a ~2 MiB gap was enough to crash it. It was a ~2 MiB accounting gap, not a large cache and not a GPU problem.
  - Why 12 MiB stayed cached even after `empty_cache()` (likely): `empty_cache()` only returns memory segments that are entirely free. A segment that also holds something still alive (such as cuBLAS's workspace, which PyTorch allocates through its own allocator) keeps its free part in the cache.
- **Fix (2026-12-05):** the check is now `usable <= free_after_cublas + cached_after_cublas + 32 MiB`, implemented as the pure function `check_usable_memory()` with unit tests on a simulated GPU (`tests/test_memory.py`). Results are saved **before** the checks, so a failed check prints the problem and exits non-zero without losing data.
- **What the numbers mean:** a model server on a T4 gets ~14.4 GiB for weights + KV cache + activations, not 16 GB. A 3B fp16 model (~6 GB = ~5.6 GiB of weights) leaves ~8.8 GiB for KV cache and activations.
- **Interview-ready one-liner:** "Out of a '16 GB' T4, PyTorch can fill 14.42 GiB: ECC and the driver take ~1.4 GiB, and the CUDA context plus cuBLAS another ~150 MiB. My first sanity check crashed over a 2 MiB gap, because the driver counts PyTorch's cached-but-free blocks as used and my check had no tolerance. The fix accounts for the cache, allows a small tolerance, and saves the data before checking."

## 2026-10-31: Matmul throughput (fp32 / fp16 sweep + 30 s sustained burst)

- **Phase:** 0 (Hardware fingerprint), step 4
- **Experiment:** Colab T4, commit fdb6083. Square matmuls N = 512–8192 in fp32 and fp16 (no bf16 on T4). Same timing as step 3: spin-up, 5 warmups, 20 CUDA-event timings, median plus min/max. FLOPs = 2·N³. Then fp16 N=8192 for 30 s, recording TFLOPS for each chunk of 10 matmuls and nvidia-smi clock/power/temp/reasons about once a second. Saved as `inferscout/fingerprint/matmul.py` + `experiments/phase0/04_matmul.py`.
- **What I predicted:** fp32 ≈ 2.5–3.5 TFLOPS at N=512, then ~4–4.5 (~55% of 8.14 spec). fp16 ≈ 5–8 at N=512, 15–18 at 1024, 22–27 for 2048+, best ~25–28 (~40% of 65 spec). Under the burst: power-capped (reason 0x4) at **1000–1300 MHz**, TFLOPS falling 5–10% as the card heats up.
- **What happened:**

  | N | fp32 TFLOPS | % of 8.14 | fp16 TFLOPS | % of 65.1 |
  |---|---|---|---|---|
  | 512 | 2.63 | 32.4% | 5.38 | 8.3% |
  | 1024 | 4.00 | 49.2% | 16.51 | 25.3% |
  | 2048 | 3.91 | 48.0% | **23.34** | 35.8% |
  | 4096 | **4.05** | 49.8% | 21.44 | 32.9% |
  | 8192 | 3.78 | 46.5% | 22.53 | 34.6% |

  - Burst: **22.17 → 21.11 TFLOPS** (first vs last 20%, −4.8%), min/max 20.83 / 22.82, 60 chunks.
  - Clocks: **SM 570–630 MHz (mostly 585–615), ~37% of the 1590 max.** Power 65–69.4 W, temp 62 → 73 °C, reason **0x4 (software power cap) the whole time**. Before: 1050 MHz / 69.4 W, already capped from the sweep. After: 720 MHz / 65.2 W.
- **Why:**
  - The size curve matched: small matmuls can't fill 40 SMs, launch overhead dominates a ~50 µs kernel, and fp16 at N=512 is below even the spec ridge point (intensity N/3 ≈ 170 < 269 FLOPs/byte). fp32 sizes all land within ~0.3 TFLOPS of the prediction.
  - **The clock prediction was far off (predicted 1000–1300, got ~600 MHz).** Running Tensor Cores at full rate is the most power-dense work the chip does. At 70 W, the only way to stay under the cap is to cut the clock by roughly 2.6×.
  - **Clock-adjusted peak:** 320 Tensor Cores × 128 fp16 FLOPs/clock × 0.6 GHz = **24.6 TFLOPS** (24.0–25.2 for 585–615 MHz). The burst delivered 21.1–22.2, which is **~86–90% of the peak at the actual clock**. cuBLAS is efficient; **the 70 W power budget is the bottleneck**, and it costs ~63% of spec.
  - fp32 hit 4.05 TFLOPS, which needs at least 4.05 / (2560 × 2) ≈ **0.79 GHz** even at 100% efficiency. So fp32 ran at a higher clock than fp16. CUDA-core math draws less power than Tensor Cores at full rate. (Inferred; clocks weren't sampled during the sweep.)
  - The −4.8% burst slide tracks the 62 → 73 °C rise: hotter silicon leaks more power, which leaves less of the 70 W for math.
  - fp16 N=4096 (21.4) below N=2048 (23.3) was an open question after this run. Clocks weren't sampled per size. Settled by the rerun below.
- **Rerun with per-size clock sampling (commit aabbe54, fresh Colab T4):** each (dtype, N) now runs ≥ 20 times *and* ≥ 3 s while nvidia-smi samples in the background. "first20" = median of the first 20 runs (the old method). "%clk" = TFLOPS ÷ (spec scaled to the median sampled clock).

  | dtype | N | TFLOPS (all runs) | first20 | SM MHz | power W | temp °C | %clk |
  |---|---|---|---|---|---|---|---|
  | fp32 | 512 | 3.74 | 2.29 | 1440 | 68.6 | 54 | 50.8% |
  | fp32 | 1024 | 3.70 | 5.52 | 990 | 69.2 | 56 | 73.1% |
  | fp32 | 2048 | 3.83 | 3.85 | 795 | 69.2 | 58 | 94.2% |
  | fp32 | 4096 | 3.89 | 3.89 | 780 | 69.0 | 59 | 97.4% |
  | fp32 | 8192 | 3.66 | 3.66 | 735 | 69.0 | 62 | 97.2% |
  | fp16 | 512 | 8.74 | 5.67 | 1590 | 53.4 | 63 | 13.4% |
  | fp16 | 1024 | 22.66 | 26.48 | 1148 | 67.8 | 65 | 48.2% |
  | fp16 | 2048 | 20.41 | **31.98** | 690 | 67.4 | 66 | 72.2% |
  | fp16 | 4096 | 21.01 | 20.93 | 600 | 68.2 | 67 | 85.5% |
  | fp16 | 8192 | 21.59 | 21.47 | 600 | 67.4 | 68 | 87.9% |

  - Burst fp16 N=8192 for 30 s: **21.38 → 20.52 TFLOPS** (first vs last 20%), min/max 20.49 / 22.04, 58 chunks. Clock 555–615 MHz, temp 68 → 77 °C, power 66–70 W, reason 0x4 throughout. Before: 1185 MHz. After: 555 MHz.
  - **1. N=2048 settled: short bursts beat the power cap.** first20 = 31.98 TFLOPS vs 20.41 sustained at 690 MHz. The first 20 runs (~15 ms) finish before the power controller clamps the clock. The earlier 23.3 was a real transient, not a sustained number, and it moves with whatever ran before it (23.3 in run 1 vs 31.98 here). Caveat: no clock sample lands inside those first ~15 ms, so the high clock is inferred from the speed, not measured. The lag works in both directions: fp32 and fp16 at N=512 have first20 *below* the full median (2.29 vs 3.74, 5.67 vs 8.74). They followed heavy work, so the clock was still clamped and then rose.
  - **2. N=4096 vs N=8192 at equal clock (600 MHz): 85.5% vs 87.9%.** The gap is small, and it is about as big as the clock reading's resolution: nvidia-smi steps of ~15 MHz at 600 MHz ≈ ±2.5%. cuBLAS kernel/tile choice is plausible, but this data can't separate it from measurement noise. The real takeaway: once clocks are equal, large-N fp16 is ~86–88% efficient.
  - **3. fp32 is power-capped too, at a higher clock: 735–795 MHz vs ~600 for fp16.** My 850–1100 MHz prediction was high. The earlier inference ("fp32 must run above fp16's clock") holds. At ~97% clock-adjusted efficiency, the power cap is the whole story for fp32. (97% is suspiciously close to perfect. The median clock sample probably reads a little under the true average, so read it as "≥ 90%".)
  - **4. fp16 N=512 is not power-limited.** It ran at the full 1590 MHz and only 53 W. Its 13% efficiency is purely too little work: 16 tiles for 40 SMs, plus launch/sync overhead on a ~30 µs kernel.
  - **5. Burst vs sustained: ~32 TFLOPS short-burst vs ~20.5–21.5 sustained.** This burst started at 68 °C and ended ~3% below run 1, which started at 60 °C. That fits hotter silicon leaking more power. But the two runs were likely on different physical T4s, so chip-to-chip variation is mixed in. Two runs can't separate the two causes.
  - **Max-time outliers** (e.g. 9.1 ms on fp16 N=512, median ~0.03 ms) are likely interference from the background nvidia-smi sampler. If the CPU stalls between recording the start event and launching a tiny kernel, the GPU sits idle inside the timed window. With ~45k runs, the medians are unaffected.
  - **Fingerprint now separates regimes:** `burst_fp16_tflops` 31.98, `sustained_fp16_tflops` 20.52 (burst last 20%), `sustained_fp32_tflops` 3.89 (best full median at N ≥ 2048), `burst_start_temp_c` 68. The old single "best" (22.66 at N=1024, a transient 1148 MHz) mixed the two regimes and was dropped.
  - **Roofline update:** sustained ridge point = 20.52 TFLOPS / 241.9 GB/s ≈ **85 FLOPs/byte** (burst upper bound ≈ 132; spec ≈ 269). Phase 3 uses sustained numbers for loaded servers. A spec-based TTFT would come out ~3× too optimistic. Batched fp16 decode (~B FLOPs per weight byte at batch B) turns compute-bound at **batch ≈ 85, not ~270**, so throughput stops scaling with concurrency much sooner than the spec suggests.
- **Interview-ready one-liner:** "A T4's fp16 matmul delivers ~32 TFLOPS in a short burst but only ~20.5 sustained, about a third of the 65 TFLOPS spec. Sampling nvidia-smi per size showed the 70 W power cap pulling the clock to ~600 MHz, where cuBLAS is still ~87% efficient. So the gap is power, not kernel quality, and my predictor uses the sustained number: a ridge point of ~85 FLOPs/byte, not 269."

## 2026-10-29: Memory bandwidth (device-to-device copy)

- **Phase:** 0 (Hardware fingerprint), step 3
- **Experiment:** Colab T4. Copied a 512 MiB fp16 tensor GPU→GPU, counting read + write (1.07 GB per copy). Measured four ways: a cold first copy, a deliberately wrong CPU timer without sync, and the right way (5 warmups, then 20 CUDA-event timings, take the median, report min/max). Saved as `inferscout/fingerprint/bandwidth.py` + `experiments/phase0/03_bandwidth.py`.
- **What I predicted:** Wrong CPU timer = absurd (thousands+ GB/s). Right median ≈ 220–250 GB/s, 70–78% of the 320 GB/s spec. Best and median within a few %.
- **What happened:**
  - Cold first copy: **111.4 GB/s**
  - WRONG CPU timer, no sync: **9553 GB/s** (30× faster than physically possible)
  - RIGHT median: **4.43 ms → 242.2 GB/s = 76% of spec**. Min/max 4.43 / 4.48 ms (~1% spread).
- **Why:**
  - All three predictions landed. 242 GB/s is near the top of the predicted range.
  - The CPU timer only measured how long it took to *queue* the copy. GPU work is asynchronous.
  - The cold run was under half speed: the GPU was idling at low clocks and had to ramp up, and the copy kernel was loaded lazily on first use (the same lazy loading seen in step 2). One-time costs, not the steady state.
  - 76%, not 100%: DRAM refresh, read/write turnaround, and ECC check bits sharing the bus.
  - The tight min/max spread means the number is stable, and a copy doesn't push the 70 W power limit.
  - This updates the decode roofline: a 3 GB model is capped at ~80 tok/s per user, not ~106.
- **Follow-up: repo scripts on a fresh clone (commit fff7a3b):**
  - **Reproducible:** the repo script measured **241.9 GB/s** vs **242.2 GB/s** from the earlier cell, 0.1% apart. Min/max 4.42 / 4.45 ms. Saved in `results/bandwidth_tesla_t4.json` and `results/fingerprint_tesla_t4.json`.
  - **Cold-run cause:** this time the cold copy was **236 GB/s**, not 111. The GPU was already busy from earlier runs (clocks up), but the script was a fresh process. So the earlier slow cold run was mostly **clock ramp-up from idle**, not loading. (Likely also why: a plain same-dtype GPU→GPU copy probably runs on the GPU's copy engine, with no kernel to lazy-load at all.)
  - **Free memory was 13.36 GiB, not 14.46:** another notebook process still held ~1 GiB of tensors. **Free memory is shared across all processes on the GPU**, so it's a point-in-time snapshot. The fingerprint now records `free_memory_note` and `measured_at` on future runs.
- **Interview-ready one-liner:** "I measured the T4's real memory bandwidth at 242 GB/s, 76% of spec, using CUDA events with warmup and a median of 20 runs. A naive CPU timer reported a physically impossible 9,500 GB/s because GPU launches are asynchronous. The measured number lowered my decode ceiling for a 3 GB model from ~106 to ~80 tokens/sec."

## 2026-10-29: Device identity check (what PyTorch sees)

- **Phase:** 0 (Hardware fingerprint), step 2
- **Experiment:** One Colab cell on a free T4, printing GPU name, total/free memory, CUDA and torch versions, compute capability, and bf16 support. Saved as `inferscout/fingerprint/device_info.py` + `experiments/phase0/02_device_info.py`.
- **What I predicted:** Tesla T4, ~14.7 GiB total, ~14.5 GiB free, CUDA 12.x, torch 2.x, compute capability (7, 5), bf16 native False, bf16 with emulation True.
- **What happened:** Tesla T4 · 14.56 GiB total · 14.46 GiB free · CUDA 13.0 · torch 2.11.0+cu130 · (7, 5) · bf16 native False · bf16 with emulation True.
- **Why:**
  - CUDA 13.0, not 12.x: the prediction used stale knowledge. Colab now ships torch built against CUDA 13. CUDA 13 dropped GPUs older than Turing, so the T4 (sm_75) is now the oldest generation it still supports.
  - Total < 16: the T4 has 16 GiB physical, and on cloud GPUs ECC is on, which reserves 1/16 for error-check bits, leaving 15 GiB. The driver/firmware reserves roughly another 0.4–0.5 GiB, leaving ~14.56 GiB. (My "GB vs GiB" guess was the wrong main cause.)
  - Confirmed with `nvidia-smi`: ECC **Enabled**, 15360 MiB total (= 15 GiB), **448 MiB** driver reservation → 15360 − 448 = 14912 MiB = 14.56 GiB, exactly what PyTorch reports. Power limit **70 W**, max SM clock **1590 MHz**.
  - Where the 65 TFLOPS spec comes from: 320 Tensor Cores × 128 fp16 ops/clock × 1.59 GHz ≈ 65 TFLOPS. It assumes every Tensor Core is busy every cycle at max clock, which a 70 W card rarely holds.
  - Free is only ~0.1 GiB below total: CUDA lazy loading means the context is small until kernels actually run.
  - `torch.cuda.is_bf16_supported()` returns True on a T4 because it counts software emulation. Compute capability ≥ (8, 0) is the real test. **Trust the hardware number, not the convenience flag.**
- **Interview-ready one-liner:** "My fingerprint starts with device identity: a T4 is compute capability 7.5, so no native bf16. I check that from the hardware rather than PyTorch's default flag, which reports emulated bf16 as supported. And the real memory budget is ~14.5 GiB after ECC and driver reservations, not the 16 GB on the box."

## 2026-10-29: What a GPU is, and what Phase 0 measures (concepts, no experiment)

- **Phase:** 0 (Hardware fingerprint), step 1
- **Experiment:** None yet. Concept step: what a GPU is, and why matmul throughput, memory bandwidth and GPU memory matter for LLM latency. Target GPU: free Colab T4.
- **What I predicted:** My measured T4 numbers will come in under the spec sheet (~65 TFLOPS fp16, ~320 GB/s, 16 GB). Bandwidth around 60–80% of peak.
- **What happened:** Nothing measured yet. Key ideas:
  - GPU = thousands of simple cores working in parallel. LLMs are mostly matrix multiplications, which parallelize perfectly.
  - Prefill (processing the prompt) is compute-bound, so it drives TTFT. Decode (one token at a time) is memory-bound, so it drives inter-token latency.
  - Roofline sketch: a 3 GB fp16 model at 320 GB/s (spec) gives ~9.4 ms/token, so a ceiling of ~106 tokens/sec.
  - **Updated after step 3 with measured bandwidth:** 3 GB / 242 GB/s ≈ 12.4 ms/token ≈ **~80 tokens/sec** single-user ceiling. The spec overstated it by ~30%.
  - **Updated after step 4 with measured compute:** sustained ridge point = 20.52 TFLOPS / 241.9 GB/s ≈ **85 FLOPs/byte** (spec: ~269). Prefill on a loaded server must be predicted with ~20.5 TFLOPS sustained, not 65. The ~32 TFLOPS burst is only an upper bound for an idle GPU.
- **Why:**
  - "Decode is memory-bound" applies to a **single user**. With batching, the weights are read once and shared across every request in the batch, which is why concurrency raises total throughput. The ~100 tokens/sec roofline is **per user at batch size 1**, not the GPU's total limit.
  - The T4 is a **70W card** that often can't hold peak clocks under load, so measured TFLOPS may land well below the 65 TFLOPS spec. That's a real finding, not a bug.
- **Interview-ready one-liner:** "Before predicting LLM latency, I measured the hardware's real compute and bandwidth ceilings. Prefill is compute-bound, decode is memory-bound at batch size 1, and batching amortizes weight reads across requests."

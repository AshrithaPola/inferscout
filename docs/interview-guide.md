# Interview guide: InferScout

Prep notes for talking about this project. Every number comes from a committed measurement or is labeled as a prediction. Sources: [writeup.md](writeup.md), [learning-log.md](learning-log.md), the phase design docs, and the result files under `experiments/`.

## The 60-second version

"InferScout picks the cheapest way to serve an open LLM that still meets a latency limit, a budget and a quality bar, and it checks its own predictions against real benchmarks. I built it on a free Colab T4 to learn GPU inference from the ground up. I measured the GPU first: it sustains 20.5 TFLOPS of fp16, a third of its spec, because of its 70 W power cap. Then I benchmarked Qwen2.5-0.5B on vLLM in fp16 and 4-bit AWQ. AWQ decoded 1.5× faster but lost 11 points on GSM8K, so the recommender rejects it. That's the quality-aware part: the fastest config was the wrong answer. Finally I built a predictor: a roofline model from my own hardware measurements, then a continuous-batching simulator. With three calibrated constants it predicts the AWQ run within 4–12% using only constants fitted on fp16. CI recomputes that error on every push."

## Concepts to explain without notes

**Prefill vs decode.** Prefill processes the whole prompt in one forward pass: many tokens share each weight read, so it is limited by arithmetic (compute-bound) and sets time to first token (TTFT). Decode generates one token per sequence per pass: at small batch sizes every weight is read once for very few FLOPs, so it is limited by memory bandwidth (memory-bound) and sets inter-token latency (ITL).

**Roofline.** A kernel takes at least max(FLOPs / FLOP rate, bytes / bandwidth). The ridge point, FLOP rate / bandwidth, is the arithmetic intensity (FLOPs per byte) where the two limits meet. On the T4, using measured numbers: 20.5 TFLOPS / 241.9 GB/s ≈ 85 FLOPs per byte. fp16 decode at batch B does about B FLOPs per weight byte, so it stays memory-bound up to a batch of roughly 85.

**Why batching helps decode.** The weights are read once per step whatever the batch size, so B sequences share one weight read. Throughput rises with batch size while ITL barely moves, until the step becomes compute-bound or per-sequence overheads add up.

**KV cache.** Attention needs the keys and values of every previous token. vLLM stores them in fixed-size blocks (paged attention) so memory isn't wasted on padding. Qwen2.5-0.5B needs 12 KiB per token (24 layers × 2 KV heads × 64 dims × 2 for K and V × 2 bytes). The T4 run had 913,408 tokens of KV capacity, about 20× more than the benchmark needed, so the KV cache was never the bottleneck.

**Continuous batching.** The engine re-forms the batch at every step: finished sequences leave and waiting ones join immediately, instead of waiting for the whole batch to finish. With chunked prefill, a step can mix new prompt tokens and decode tokens up to a token budget.

**AWQ.** Activation-aware weight quantization stores the linear-layer weights in 4 bits with a scale per group of 128, chosen to protect the weights that matter most for typical activations. The kernels unpack to fp16 before multiplying. It shrinks bytes read (helps decode), not FLOPs (no help for prefill).

**TTFT, ITL, TPOT, p95.** TTFT = request sent → first token (queueing + prefill). ITL = gap between consecutive tokens. TPOT = a request's average time per output token after the first. p95 = the value 95% of requests beat: it exposes stalls that a mean hides, such as one user's decode waiting behind another user's long prefill.

**Closed vs open loop.** Closed loop: C clients, each waits for its answer before sending again, so a slow server automatically receives less load. Open loop: requests arrive on their own schedule (Poisson: independent random arrivals at a fixed average rate), as real users do, so overload shows up as queueing.

**Paired statistics for quality.** Both models answer the same 200 questions, so compare them question by question. McNemar's test uses only the questions where they disagree. That is why an 11-point drop is conclusive (p = 0.007) even though the two accuracy confidence intervals overlap.

## Phase by phase: what, why, result

### Phase 0: hardware fingerprint
- **What:** PyTorch microbenchmarks of matmul throughput (fp16/fp32, burst and sustained), device-to-device memory bandwidth, and usable memory.
- **Why:** every later prediction divides by these two numbers (FLOP rate, bandwidth). Spec-sheet numbers would have made every prediction ~3× too optimistic.
- **Result:** 20.5 TFLOPS sustained fp16 (32% of spec), 32.0 TFLOPS for the first ~15 ms, 241.9 GB/s (76%), 14.42 GiB usable of "16 GB".
- **Lessons:** GPU launches are asynchronous: a CPU timer without synchronization reported an impossible 9,500 GB/s, so timing uses CUDA events. nvidia-smi sampling showed the power cap pulling the clock to ~600 MHz under load, so the gap to spec is power, not kernel quality.

### Phase 1: benchmark harness
- **What:** an asyncio streaming client (standard library only) that timestamps every server-sent token from vLLM, workload profiles (chat, rag, batch), concurrency sweeps, per-request raw data.
- **Why:** to measure TTFT, ITL, p50/p95 and throughput on the exact token counts every configuration processes: fixed-seed token-ID prompts, forced output lengths (`ignore_eos`).
- **Result:** AWQ ITL 4.03 ms vs fp16 6.05 ms at c = 1 (1.50×); +30% throughput at chat c = 16; rag TTFT 186 ms (fp16) at c = 1.
- **Bugs caught:** (1) vLLM's prefix cache: identical prompts across levels made rag TTFT at c = 4 read 45 ms instead of 232 ms; spotted because exactly the warm-up prompts were fast in the per-request data. (2) The SSE parser counted a stream that died mid-answer as a success; now a request only counts if `[DONE]` arrived. Found by feeding the parser a stream split at every byte position.

### Phase 2: quality eval
- **What:** 200 GSM8K questions, temperature 0, exact numeric match, paired comparison with a confidence interval and McNemar's test.
- **Why:** quantization changes answers; speed alone can't pick a configuration.
- **Result:** 41.5% → 30.5%, drop 11.0 points (95% CI 3.4–18.6), p = 0.007. The placeholder I had used before the run (1.5 points) was 7× too optimistic.

### Phase 3: predictor
- **What:** roofline from the fingerprint, then calibration, then a TTFT model, then a continuous-batching simulator.
- **Why:** to rule out configurations without GPU time (budget-aware search) and to explain bottlenecks.
- **Result (mean absolute relative error):** roofline only: TTFT 79%, ITL 44%, throughput 113%. With a 2.25 ms per-step overhead: ITL within ±5% at c ≤ 4. With the TTFT model: TTFT 12%, throughput 8% (fp16); 8% and 9% on AWQ with fp16's constants. Simulator on AWQ, every constant from fp16: TTFT p50 10%, p95 12%, ITL p50 9%, throughput 4%.
- **Lessons:** (1) The roofline is a floor, so it is only used where a floor is safe: pruning. (2) A fit that matches single requests can still fail under load: one prefill efficiency (25% of peak) fit concurrency 1 fine but made a burst of 16 short prompts 2.4× too slow in the simulator (p95 409 vs 170 ms). Splitting prefill into matmul (at the measured rate) and attention (2.75% of it) fixed the burst. (3) Report out-of-sample error, not only in-sample.

### Phase 4: recommender
- **What:** quality gate → budget filter → roofline pruning → successive halving (measure all briefly, keep the best half, measure longer) → cost per request → break-even against APIs.
- **Result:** fp16 at concurrency 16 on the T4 (TTFT p95 170 ms, 1,501 tokens/s); AWQ rejected for quality. Break-even against gpt-4o-mini at ~1.8M requests/month, using a synthetic T4 price (labeled as such everywhere).

## Likely questions

**Why did AWQ give 1.5× and not 4×?**
Two reasons, both measured or derived. The embedding matrix (151,936 × 896) stays in fp16 and doubles as the output layer, so it is read every step: 59% of AWQ's bytes per step. That caps the roofline speedup at 2.1×. Then each step carries ~2.3 ms of fixed overhead (launches, scheduling, sampling) that is the same for both, which brings 2.1× down to 1.5×.

**Why is TTFT so much higher than the roofline?**
The roofline assumed prefill runs at the sustained matmul rate; it reaches about 25% of it. Fitting matmul and attention separately says attention runs at about 2.75% of the matmul rate. vLLM's log confirms it uses the Triton attention backend on the T4, because FlashAttention 2 needs compute capability 8.0 and the T4 is 7.5. A prompt-length sweep shows prefill time growing with the square of the length above 512 tokens, which is the attention term. So long prefills on a T4 are dominated by a slower attention kernel.

**How do you know the predictor isn't just overfitted?**
Three checks. The queueing part of the TTFT model has no fitted parameters, so TTFT at c > 1 is out-of-sample. The AWQ predictions use only constants fitted on fp16. And the L4 predictions are committed before the L4 run, so the transfer to new hardware will be tested with numbers fixed in advance.

**What would change on an L4?**
Higher sustained FLOP rate and bandwidth (spec 121 dense TFLOPS fp16, 300 GB/s; the fingerprint will measure the real values). The 0.5B model should stay overhead-dominated in decode, so ITL should improve less than bandwidth alone suggests. Prefill should improve more if FlashAttention is available on the L4 (Ada), which my attention calibration would have to absorb. The committed predictions (experiments/phase5/predictions/) say chat throughput rises only 1.05–1.15× and rag at c = 4 about 2.5×; the run will show whether that holds.

**Why closed-loop benchmarks first?**
They are easy to reason about and reproduce: fixed concurrency, fixed in-flight count. Their weakness is that a slow server lowers its own load, so they hide queueing. That is why the open-loop mode exists. I committed the simulator's predictions before the first open-loop run: throughput came within 2% at every rate, and the rag tail-latency jump at 3 requests/s matched almost exactly (TTFT p95 776 vs 786 ms). The miss was chat TTFT p95 at 14 requests/s on Colab: 68 ms predicted, 116 ms measured. I used vLLM's own metrics to split the time: only 2–4 ms was outside vLLM and nothing queued. The same run on a Kaggle T4 gave 55 ms, so the miss came from the host machine, not the GPU. Lesson: the overhead constants belong to the host and GPU together.

**How does the search save GPU time?**
Roofline pruning removes configurations whose best case already fails a limit, at no GPU cost. Successive halving spends requests on the survivors in rounds, halving the field each round. With 8 survivors: 512 requests instead of 1,024 for the same final measurement on the winner. On the real T4 data: 14 candidates, 7 removed by the quality gate, 240 requests over 3 rounds.

**What does CI check?**
Unit tests (245 on 2026-12-06, CPU only), ruff and mypy, and two regression checks: the predictor's and simulator's errors on the committed real runs must stay under fixed limits, and any rerun of a configuration must stay within tolerance of its original. A code change that makes the model worse fails the build.

**What would you do with more budget?**
Run the L4 validation (planned at $1.32–$3.45), profile one prefill to confirm the attention hypothesis, measure 1.5B and 3B models where the KV cache and bandwidth matter more, and repeat runs to put real error bars on the regression tolerances.

## Numbers to remember

| | |
|---|---|
| T4 sustained / burst / spec fp16 | 20.5 / 32.0 / 65.1 TFLOPS |
| T4 bandwidth measured / spec | 241.9 / 320 GB/s |
| Ridge point (sustained) | ~85 FLOPs/byte |
| Qwen2.5-0.5B weights, KV per token | 0.92 GiB, 12 KiB |
| ITL c = 1, fp16 / AWQ | 6.05 / 4.03 ms |
| Per-step overhead (fitted) | 2.25 ms fp16, 2.31 ms AWQ |
| rag TTFT c = 1, fp16 | 186 ms (roofline floor 47 ms) |
| GSM8K fp16 / AWQ | 41.5% / 30.5% (drop 11.0, CI 3.4–18.6) |
| Simulator error on AWQ (out-of-sample) | TTFT p50 10%, p95 12%, ITL p50 9%, throughput 4% |
| Open-loop run vs predictions | throughput within 2%; rag TTFT p95 at 3 req/s 776 pred / 786 meas; chat TTFT p95 at 14 req/s 68 pred / 116 meas |
| Spend so far | $0 |

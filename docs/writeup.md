# InferScout: serving a small open LLM on a T4 under latency, cost and quality limits

**Status (2026-12-06):** Phases 0–4 measured on a free Colab T4, plus an open-loop (Poisson) traffic run that tested predictions committed before it. The L4 validation (Phase 5) was not run: every L4 option (RunPod, or Modal's free credit) requires a card on file, and the project stays at $0. The L4 predictions remain committed. Total spend so far: $0.

InferScout answers one question: *given a latency limit, an hourly budget and a minimum quality, what is the cheapest way to serve an open model?* It measures the GPU, benchmarks real serving configurations, scores each quantization setting on a task, predicts the configurations it hasn't measured, and reports how wrong those predictions were.

## Summary

- **The fastest configuration was the wrong answer.** 4-bit AWQ made Qwen2.5-0.5B-Instruct decode 1.50× faster on the T4 and serve 30% more tokens per second at concurrency 16, but it scored 11.0 points lower on GSM8K (41.5% → 30.5%, paired 95% CI 3.4–18.6, McNemar p = 0.007). The recommender rejects it and serves fp16.
- **The T4 delivers a third of its spec.** Sustained fp16 matmul throughput is 20.5 TFLOPS (32% of the 65 TFLOPS spec) under the 70 W power cap, and memory bandwidth is 241.9 GB/s (76% of spec).
- **A roofline model alone was 44–113% off; with three calibrated constants it is within 8–12%.** Per-step overhead (2.25 ms), a prefill model fitted on single requests, and a per-sequence cost bring the mean absolute error of TTFT, inter-token latency and throughput down to 4–12%, including on a model the constants were not fitted on.
- **Quantization speedups are smaller than the bit width suggests for small models.** The roofline predicted a 2.1× AWQ decode speedup, not 4×, because the fp16 embedding matrix is 59% of the bytes AWQ reads per step. Measured: 1.5×, because each decode step also pays ~2.3 ms of fixed overhead that quantization doesn't shrink.
- **Predictions committed before a run mostly held.** For open-loop Poisson traffic, the simulator (fitted only on closed-loop runs) predicted throughput within 2% at every rate and the rag tail-latency jump almost exactly (TTFT p95 776 vs 786 ms, ITL p95 172 vs 172 ms at 3 requests/s). It under-predicted chat TTFT p95 at high load on Colab (68 vs 116 ms at 14 requests/s); the same run on a Kaggle T4 measured 55 ms, so the miss tracks the host machine, not the GPU.
- **A benchmark bug can look like a result.** Reusing prompts across concurrency levels let vLLM's prefix cache skip prefills, which made long-prompt TTFT look 5× better under load (45 ms vs 232 ms). The harness now sends fresh prompts at every level.

## Setup

| | |
|---|---|
| GPU | NVIDIA T4 16 GB (free Google Colab), fp16 (the T4 has no bf16) |
| Models | Qwen2.5-0.5B-Instruct, fp16 and AWQ 4-bit |
| Server | vLLM 0.34.0, `--max-model-len 2048 --gpu-memory-utilization 0.85`, default chunked prefill and prefix caching |
| Workloads | chat (64–256-token prompts, 128–256-token answers), rag (1,024–1,536 / 32–64), batch (128–512 / 128–256) |
| Quality task | 200 GSM8K test questions, temperature 0, exact numeric match |
| Cost | $0 (all runs on free Colab) |

Every number in the repository carries a label: measured on a GPU, spec sheet ("spec, not measured"), prediction, or synthetic. Synthetic values exist only for code paths that had no real data yet, and every report that uses one prints a warning.

## Phase 0: what the GPU actually delivers

PyTorch microbenchmarks (`experiments/phase0/`, summary in [phase0-summary.md](phase0-summary.md)):

| Quantity | Measured | Spec | Measured / spec |
|---|---|---|---|
| fp16 matmul, sustained | 20.5 TFLOPS | 65.1 TFLOPS | 32% |
| fp16 matmul, first ~15 ms (burst) | 32.0 TFLOPS | 65.1 TFLOPS | 49% |
| Memory bandwidth | 241.9 GB/s | 320 GB/s | 76% |
| Usable memory | 14.42 GiB | 16 GB | |

The first ~15 ms of work runs at the burst rate; then the power controller lowers the clock to stay within the 70 W limit, and throughput settles at the sustained rate. The sustained ridge point is 20.5 TFLOPS / 241.9 GB/s ≈ 85 FLOPs per byte: a kernel doing fewer FLOPs per byte read is limited by memory bandwidth. Decode at batch B does about B FLOPs per weight byte (2 FLOPs per fp16 parameter, 2 bytes each), so on this card fp16 decode stays memory-bound until a batch of roughly 85, not the ~270 the spec sheet implies.

## Phase 1: serving benchmarks

Closed-loop sweeps (C clients, each sends a new request when its previous answer is complete), fresh prompt contents at every level. Results in `experiments/phase1/results/`.

| Workload, concurrency | Metric | fp16 | AWQ |
|---|---|---|---|
| chat, c = 1 | inter-token latency (ITL) p50 | 6.05 ms | 4.03 ms (1.50× faster) |
| chat, c = 16 | output tokens/s | 1,501 | 1,945 (+30%) |
| chat, c = 16 | time to first token (TTFT) p95 | 170 ms | 233 ms |
| rag, c = 1 | TTFT p50 (~1,260-token prompts) | 186 ms | 194 ms |
| rag, c = 4 | TTFT p50 | 232 ms | 273 ms |
| batch, c = 32 | output tokens/s | 1,824 | 2,107 (+16%) |

What the numbers show:

- **Decode is memory-bound, prefill is compute-bound.** AWQ reads fewer bytes per decode step, so its ITL is lower. Its prefill (TTFT) is no faster and slightly slower: prefill is limited by math, and the 4-bit weights are unpacked to fp16 before the matmul.
- **Per-step overhead dominates a 0.5B model.** The roofline floor for one fp16 decode step is 4.1 ms (weights / bandwidth); measured is 6.05 ms. The ~2 ms difference is the same for AWQ, so it is not memory or math. It is kernel launches, scheduling and sampling.
- **Long prompts queue behind each other.** rag TTFT rises from 186 ms at c = 1 to 232 ms at c = 4: a new request often arrives while another request's ~170 ms prefill is running.
- **The KV cache is not the limit here.** vLLM reported 913,408 tokens of KV capacity for fp16; the largest sweep needs under 50,000.

## Phase 2: quality

| | fp16 | AWQ |
|---|---|---|
| GSM8K accuracy (200 questions) | 41.5% (95% CI 34.9–48.4) | 30.5% (24.5–37.2) |

The two intervals overlap, but the comparison is paired: both models answered the same questions. They disagreed on 62; fp16 was right on 42 of them and AWQ on 20. If the models were equally accurate, a split that uneven would occur with probability 0.007. The drop is 11.0 points (95% CI 3.4–18.6), conclusively above the 3-point gate. AWQ also got 20 questions right that fp16 missed, so quantization changes many answers, not only the hard ones.

## Phase 3: predicting what wasn't measured

The predictor is built from first principles and then calibrated on the measured runs. Each step was checked against data, and the errors are reported as mean absolute relative error over the six measured levels per model.

| Model | TTFT | ITL p50 | Output tok/s |
|---|---|---|---|
| Roofline only (no fitted constants), fp16 | 79% | 44% | 113% |
| + per-step overhead 2.25 ms (fitted on ITL at c = 1), fp16 | 74% | 16% | 50% |
| + TTFT model (prefill fitted on c = 1 requests, queueing derived), fp16 | 12% | 16% | 8% |
| Same, AWQ, every constant fitted on fp16 | 8% | 19% | 9% |

1. **Roofline.** Each forward pass takes at least max(FLOPs / FLOP rate, bytes / bandwidth), using the fingerprint's measured rates. Parameter counts match Hugging Face's published counts exactly for the 0.5B, 1.5B and 3B models. The roofline is a floor, so it is used for pruning: a configuration whose floor already breaks a limit is never measured.
2. **Per-step overhead.** A constant per decode step, fitted on ITL at concurrency 1: 2.25 ms (fp16), 2.31 ms (AWQ). With it, ITL is within ±5% at concurrency ≤ 4.
3. **TTFT model** (`inferscout/predictor/ttft.py`). Prefill at concurrency 1 is fitted as `fixed + roofline_prefill / efficiency` on 96 requests per model: prefill reaches about 25% of the sustained matmul rate. At higher concurrency, TTFT adds the expected remaining time of the step already running when the request arrives (the renewal-theory mean residual over one round of prefills and decode steps), plus one decode step. The queueing part has no fitted parameter.
4. **Continuous-batching simulator** (`inferscout/predictor/simulator.py`). A step-by-step replay of a vLLM V1 engine: chunked prefill under a token budget, admission limited by sequence slots and KV blocks, recompute preemption. It produces per-request timestamps, so it predicts p95 latency and burst behavior, which an average-round model cannot. Two more constants were needed and fitted: 0.191 ms per running sequence beyond the first, and a prefill split in which matmul runs at the sustained rate and attention at 2.75% of it. Replaying the measured AWQ run with every constant from fp16:

   | | TTFT p50 | TTFT p95 | ITL p50 | ITL p95 | Output tok/s |
   |---|---|---|---|---|---|
   | Simulator error, AWQ (out-of-sample) | 10% | 12% | 9% | 36% | 4% |

   ITL p95 is the weak metric: the simulator has no timing noise, and at rag c = 4 the 95th percentile sits right at the boundary between ordinary decode steps and steps that wait behind a prefill.

**What the fitted constants say about the T4 software stack.** Prefill attention at 2.75% of the matmul rate is a fitted value, not a measured one. A likely cause is that vLLM uses its Triton attention backend on the T4 (FlashAttention 2 needs a newer GPU), but that has not been profiled. One PyTorch profiler trace of a long prefill would confirm or reject it.

**These errors are guarded in CI.** `inferscout regression accuracy` recomputes all of them from the committed data on every push and fails if any rises above its limit (today's value + 5 points).

## Phase 4: the recommendation

`inferscout recommend --workload chat --p95-ttft-ms 500 --max-usd-per-hour 1.0 --max-quality-drop 2 ...` on the real T4 data ([full output](../experiments/phase1/results/recommend_chat_t4.md)):

- **Pick:** fp16 Qwen2.5-0.5B-Instruct on the T4 at concurrency 16: TTFT p95 170 ms, 1,501 output tokens/s.
- **Rejected:** AWQ, accuracy drop 11.0 points > 2 allowed.
- **Why:** decode is memory-bound (4.29 ms of weight and KV reads per step vs 0.79 ms of math), and the measured ITL p95 is 4.0× the roofline floor: most of each step is overhead.
- **Cost and break-even:** $0.0124 per 1,000 requests at full load, assuming $0.35 per T4-hour. **That price is synthetic:** no provider checked had a verified paid T4 price. Against gpt-4o-mini's published prices, one always-on T4 becomes cheaper above about 1.8 million requests per month (0.70 requests/s on average). Against DeepInfra's Llama-3.1-8B-Turbo it never does. Those APIs serve larger models, so break-even assumes their answers are good enough.

The search itself (successive halving) measured 240 requests over 3 rounds for 14 candidates, after the quality gate removed 7.

## Open-loop traffic: predictions committed first, then measured

The closed-loop runs keep a fixed number of clients, so a slow server automatically receives less load. Real users don't wait for each other. The harness's open-loop mode sends requests at Poisson arrival times (independent random gaps at a fixed average rate). The simulator's predictions for chat at 2, 8 and 14 requests/s and rag at 1–4 requests/s were committed in [`experiments/phase1/predictions/poisson_fp16_t4.md`](../experiments/phase1/predictions/poisson_fp16_t4.md) before the run, with every constant fitted on the closed-loop runs only. The run (free Colab T4, 1,280 requests, 0 failed) is in [`experiments/phase1/results/poisson_vs_predictions.md`](../experiments/phase1/results/poisson_vs_predictions.md).

| workload | rate | TTFT p95 pred / meas (ms) | ITL p50 pred / meas (ms) | ITL p95 pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 2 req/s | 37.9 / 46.6 | 6.76 / 6.0 | 7.57 / 8.1 | 378 / 379 |
| chat | 14 req/s | 67.6 / 116.4 | 15.75 / 12.9 | 24.65 / 27.2 | 2,503 / 2,546 |
| rag | 2 req/s | 379.1 / 379.6 | 6.88 / 7.0 | 7.67 / 12.8 | 104 / 104 |
| rag | 3 req/s | 776.4 / 785.7 | 7.95 / 9.5 | 172.16 / 171.7 | 157 / 156 |
| rag | 4 req/s | 940.4 / 863.1 | 8.50 / 11.6 | 263.86 / 232.4 | 186 / 185 |

Three of the four written claims held: rag TTFT p95 doubles between 2 and 3 requests/s; rag ITL p95 jumps to ~170 ms once a ~170 ms prefill often lands between two of another request's tokens; throughput tracks the offered load. The fourth held only in part: chat does not queue (61 requests in flight at 14 requests/s, as predicted), but its TTFT p95 was 116 ms, not under 70 ms. Replaying the recorded send times, the simulator's mean absolute error is TTFT p50 5%, TTFT p95 16%, ITL p50 13%, ITL p95 18%, throughput 0%. This run is now one of the CI accuracy checks.

The two misses, and what is known about them:
- **Chat ITL at 14 requests/s over-predicted by 22%.** The per-sequence cost (0.191 ms) was fitted with at most 32 running sequences; this level had ~60, and the cost appears to grow less than linearly beyond that. Listed in advance as a risk.
- **Chat TTFT p95 under-predicted at 8–14 requests/s.** The client was ruled out as a late sender: the recorded send times are within 8 ms of the planned schedule. The slow first tokens cluster where the most requests were in flight (~52 vs a mean of ~39), not after bursts of arrivals. A follow-up on a Kaggle T4 ([`ttft_diagnosis.md`](../experiments/phase1/results/ttft_diagnosis.md)) used vLLM's own TTFT, queue and prefill histograms: only 2–4 ms of TTFT is outside vLLM, nothing waits in the scheduler queue, and with the same send schedule chat TTFT p95 at 14 requests/s was 54.8 ms, below the prediction. The likely cause of the Colab tail is CPU load on the Colab host (vLLM's API server, its engine process and the client share the VM's CPUs). That is an inference from two machines, not a controlled test. It also means the fitted overheads describe a host + GPU pair, not the GPU alone.

## Why prefill is slow on the T4

The Phase 3 fit put prefill attention at about 2.75% of the matmul rate. Two measurements now back the explanation (details in [`ttft_diagnosis.md`](../experiments/phase1/results/ttft_diagnosis.md)):
- vLLM's log on both Colab and Kaggle: FlashAttention 2 needs compute capability 8.0 or higher, the T4 is 7.5, so vLLM uses its Triton attention backend.
- A prompt-length sweep (128–2000 tokens, one request at a time): above 512 tokens prefill time grows with the square of the length (a quadratic fits within 6 ms, a straight line misses by up to 31 ms), which is the attention term. The simulator's prefill model matches the shape and is 5–11% slow at 768–2000 tokens on that host. An unexplained step between 256 and 512 tokens (18 → 59 ms) is still open; vLLM captures prefill CUDA graphs only up to 512 tokens, which is one candidate.

## What has not been measured yet

- **The L4 (Phase 5), not run by decision.** Free GPU platforms offer only the T4; RunPod and Modal (even within Modal's free monthly credit) require a card for an L4, so the run was dropped on 2026-12-06 to keep the spend at $0. A run on a rented L4 (estimated $1.32–$3.45 on RunPod, or `scripts/modal_l4.py` on Modal) would repeat the fingerprint and the sweeps with one script (`scripts/runpod_l4.sh`). The predictor's L4 numbers are already committed ([`experiments/phase5/predictions/`](../experiments/phase5/predictions/README.md)), so the T4-to-L4 transfer error would be a real out-of-sample test. Main claims: chat barely speeds up (1.05–1.15×, because host-side overhead dominates a 0.5B model's decode step) and rag speeds up most (2.45× at c = 4 for fp16), if attention runs at the same fraction of peak as on the T4.
- **Larger models.** Only the 0.5B model was measured. Configurations for 1.5B and 3B (fp16 and AWQ) exist and are predicted, not measured.

## Limitations

- One model size, one GPU, one serving engine version. The calibrated constants are specific to vLLM 0.34.0 on a Colab T4; two Colab sessions gave step overheads ~10% apart.
- The quality eval is one task (GSM8K, 200 questions). A different task could rank fp16 and AWQ differently; the 95% interval on the drop is wide (3.4–18.6 points).
- `nvidia-smi` peak memory mostly shows vLLM's up-front reservation, not real KV-cache use.
- The T4 price is synthetic, so the T4 cost figures are examples, not quotes.
- The simulator's token budget (2048) and sequence limit (256) are inferred from vLLM's log, not read from its configuration.

## Reproduce

```bash
git clone https://github.com/AshrithaPola/inferscout.git && cd inferscout
pip install -e ".[dev]"
python -m pytest -q                          # CPU-only tests (245 on 2026-12-06)
inferscout regression accuracy               # predictor and simulator error on the committed runs
inferscout simulate --validate experiments/phase1/results/qwen2.5-0.5b_awq_t4/requests.jsonl \
    --model Qwen2.5-0.5B-Instruct-AWQ --label fp16 --kv-capacity 954368
inferscout html-report                       # reports/index.html
```

GPU runs: [gpu-runbook.md](gpu-runbook.md) lists every remaining run with notebook, time and cost.

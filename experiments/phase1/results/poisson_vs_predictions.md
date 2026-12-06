# Open-loop (Poisson) run vs. the predictions on record

**Measured** on 2026-12-06 on a free Colab Tesla T4 (cost $0) with `notebooks/phase1_poisson.ipynb`, commit `8939843`. vLLM reported a KV cache of 913,408 tokens, the same as the closed-loop runs, so the calibration applies unchanged. All 1,280 requests succeeded (0 failed). Raw data: `qwen2.5-0.5b_fp16_t4_poisson/`.

The predictions were committed in `experiments/phase1/predictions/poisson_fp16_t4.md` **before** this run. Nothing in the predictor was changed after seeing these numbers.

## Predicted (committed) vs. measured

| workload | rate | TTFT p50 pred / meas (ms) | TTFT p95 pred / meas (ms) | ITL p50 pred / meas (ms) | ITL p95 pred / meas (ms) | out tok/s pred / meas | max in flight pred / meas |
|---|---|---|---|---|---|---|---|
| chat | 2 req/s | 30.8 / 31.5 | 37.9 / 46.6 | 6.76 / 6.0 | 7.57 / 8.1 | 378 / 379 | 10 / 8 |
| chat | 8 req/s | 34.8 / 38.4 | 43.7 / 65.9 | 8.82 / 8.1 | 11.91 / 18.3 | 1,391 / 1,395 | 29 / 28 |
| chat | 14 req/s | 45.8 / 57.1 | 67.6 / 116.4 | 15.75 / 12.9 | 24.65 / 27.2 | 2,503 / 2,546 | 61 / 61 |
| rag | 1 req/s | 196.5 / 202.2 | 284.7 / 315.3 | 6.41 / 6.6 | 6.95 / 8.8 | 45 / 45 | 4 / 4 |
| rag | 2 req/s | 211.6 / 206.8 | 379.1 / 379.6 | 6.88 / 7.0 | 7.67 / 12.8 | 104 / 104 | 7 / 7 |
| rag | 3 req/s | 250.9 / 253.2 | 776.4 / 785.7 | 7.95 / 9.5 | 172.16 / 171.7 | 157 / 156 | 19 / 19 |
| rag | 4 req/s | 375.1 / 368.3 | 940.4 / 863.1 | 8.50 / 11.6 | 263.86 / 232.4 | 186 / 185 | 36 / 36 |

Replaying the recorded send times through the simulator (`python -m inferscout.predictor.simulator --validate qwen2.5-0.5b_fp16_t4_poisson/requests.jsonl --model Qwen2.5-0.5B-Instruct --label fp16 --kv-capacity 913408`) gives mean absolute errors of **TTFT p50 5%, TTFT p95 16%, ITL p50 13%, ITL p95 18%, output tok/s 0%**.

## The four claims

1. **"Chat does not queue, it slows down."** Partly held. Max in flight reached 61, exactly as predicted, and ITL p50 rose from 6.0 to 12.9 ms (predicted 6.8 to 15.8): right direction, but the slowdown is over-predicted by 22% at 14 req/s. The sub-claim "TTFT p95 stays below 70 ms" **failed**: measured 116 ms.
2. **"Rag TTFT rises sharply between 2 and 3 req/s."** Held. TTFT p95 went from 380 to 786 ms (predicted 379 to 776).
3. **"Rag ITL p95 jumps to ~170 ms at 3 req/s."** Held. Measured 171.7 ms (predicted 172.2).
4. **"Throughput tracks offered load until rag saturates."** Held. Output tokens/s within 2% at every level; rag at 4 req/s served 3.76 req/s, the predicted value.

## What the misses say

- **Chat ITL at 14 req/s over-predicted (+22%).** The per-sequence step overhead (0.191 ms) was fitted on closed-loop runs with up to 32 running sequences; chat at 14 req/s ran ~60. The measured result suggests the per-sequence cost grows less than linearly past 32. This was listed in advance as a risk ("that level extrapolates").
- **Chat TTFT p95 under-predicted (-31% at 8 req/s, -42% at 14 req/s), while p50 is close.** Not explained yet. Two candidate causes, neither tested: (a) the single asyncio client falls behind reading ~60 open streams, which adds delay that the GPU never sees; (b) bursts of arrivals make vLLM prefill several prompts in one step, which costs more than the simulator's per-step model. A run with two client processes would separate (a) from (b).
  - **Follow-up (same day, `ttft_diagnosis.md`):** on a Kaggle T4 with the same vLLM, flags and send schedule, time outside vLLM was only 2–4 ms and nothing queued, and chat TTFT p95 at 14 req/s was 54.8 ms, *below* the 67.6 ms prediction. So (a) the client is ruled out, and the Colab tail most likely comes from the Colab host's CPU load, not from the GPU or the scheduler (inference from comparing two hosts, not a controlled test).
- **ITL p95 at low load is under-predicted (-21% to -40% at rag 1-2 req/s).** The simulator has no timing noise, so its p95 sits close to its p50. Known limitation (same as the AWQ validation).
- The harness printed "requests had chunks != tokens" for some requests (up to 46 of 256). ITL is computed per streamed chunk, so a chunk holding two tokens shows one longer gap. This affects ITL tails slightly in both directions of the comparison and does not change any conclusion above.

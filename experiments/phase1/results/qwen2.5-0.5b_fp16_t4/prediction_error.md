# Prediction error: Qwen2.5-0.5B-Instruct fp16 on the T4

Generated 2026-12-05 with `python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl --model Qwen2.5-0.5B-Instruct --gpu t4` (first table) and the same with `--calibrate` (second table).

**Caveat (old harness).** This run sent the same prompts at every concurrency level while vLLM's prefix cache was on, so TTFT is reliable only for the first concurrency level of each workload (chat c = 1, rag c = 1, batch c = 32), minus the first 4 requests of that level, which the warm-up had already sent. ITL and throughput are fine for chat and batch (short prompts). For rag c = 4, throughput, TPOT and ITL p95 are optimistic too, because the skipped ~150 ms prefills would otherwise share the GPU with decode. See the Phase 1 entry in `docs/learning-log.md`.

## Pure roofline (no overhead)

Prediction error: Qwen/Qwen2.5-0.5B-Instruct on Tesla T4 (measured: fingerprint_tesla_t4.json); data source: measured; step overhead 0.00 ms

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 5.86 / 28.12 (-79%) | 4.10 / 5.87 (-30%) | 4.10 / 5.98 (-31%) | 243 / 163 (+49%) |
| chat | 4 | 7.93 / 33.96 (-77%) | 4.14 / 6.15 (-33%) | 4.23 / 6.36 (-33%) | 944 / 590 (+60%) |
| chat | 16 | 8.01 / 59.10 (-86%) | 4.30 / 8.40 (-49%) | 4.76 / 9.14 (-48%) | 3,357 / 1,533 (+119%) |
| rag | 1 | 47.41 / 184.64 (-74%) | 4.15 / 6.50 (-36%) | 4.15 / 6.42 (-35%) | 198 / 102 (+94%) |
| rag | 4 | 49.58 / 45.27 (+10%) | 4.35 / 7.52 (-42%) | 7.37 / 7.97 (-8%) | 487 / 432 (+13%) |
| batch | 32 | 13.81 / 68.28 (-80%) | 4.77 / 12.79 (-63%) | 6.59 / 14.85 (-56%) | 4,836 / 1,905 (+154%) |

Mean absolute relative error: ttft_s 68%, itl_p50_s 42%, tpot_s 35%, output_tokens_per_s 81%

Caveat: this run reused the same prompts at every concurrency level, and vLLM's prefix cache was on, so TTFT after a workload's first level (and of its first warm-up-sized requests) can be from cached prompts. Treat those TTFT values as too low.

## With the calibrated 2.06 ms per-step overhead (in-sample)

Prediction error: Qwen/Qwen2.5-0.5B-Instruct on Tesla T4 (measured: fingerprint_tesla_t4.json); data source: measured; step overhead 2.06 ms (calibrated in-sample)

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 7.93 / 28.12 (-72%) | 6.16 / 5.87 (+5%) | 6.16 / 5.98 (+3%) | 162 / 163 (-1%) |
| chat | 4 | 11.03 / 33.96 (-68%) | 6.20 / 6.15 (+1%) | 6.33 / 6.36 (-0%) | 631 / 590 (+7%) |
| chat | 16 | 11.11 / 59.10 (-81%) | 6.36 / 8.40 (-24%) | 6.99 / 9.14 (-24%) | 2,288 / 1,533 (+49%) |
| rag | 1 | 49.47 / 184.64 (-73%) | 6.21 / 6.50 (-4%) | 6.21 / 6.42 (-3%) | 141 / 102 (+38%) |
| rag | 4 | 52.68 / 45.27 (+16%) | 6.41 / 7.52 (-15%) | 9.57 / 7.97 (+20%) | 385 / 432 (-11%) |
| batch | 32 | 16.91 / 68.28 (-75%) | 6.83 / 12.79 (-47%) | 8.99 / 14.85 (-40%) | 3,552 / 1,905 (+86%) |

Mean absolute relative error: ttft_s 64%, itl_p50_s 16%, tpot_s 15%, output_tokens_per_s 32%

Caveat: this run reused the same prompts at every concurrency level, and vLLM's prefix cache was on, so TTFT after a workload's first level (and of its first warm-up-sized requests) can be from cached prompts. Treat those TTFT values as too low.

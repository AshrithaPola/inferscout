# Prediction error: Qwen2.5-0.5B-Instruct-AWQ on the T4

Generated 2026-12-05 with `python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl --model Qwen2.5-0.5B-Instruct-AWQ --gpu t4` (first table) and the same with `--calibrate` (second table).

**Caveat (old harness).** This run sent the same prompts at every concurrency level while vLLM's prefix cache was on, so TTFT is reliable only for the first concurrency level of each workload (chat c = 1, rag c = 1, batch c = 32), minus the first 4 requests of that level, which the warm-up had already sent. ITL and throughput are fine for chat and batch (short prompts). For rag c = 4, throughput, TPOT and ITL p95 are optimistic too, because the skipped ~150 ms prefills would otherwise share the GPU with decode. See the Phase 1 entry in `docs/learning-log.md`.

## Pure roofline (no overhead)

Prediction error: Qwen/Qwen2.5-0.5B-Instruct-AWQ on Tesla T4 (measured: fingerprint_tesla_t4.json); data source: measured; step overhead 0.00 ms

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 5.86 / 28.63 (-80%) | 1.91 / 3.95 (-52%) | 1.91 / 4.04 (-53%) | 518 / 239 (+117%) |
| chat | 4 | 6.83 / 35.56 (-81%) | 1.95 / 4.09 (-52%) | 2.04 / 4.60 (-56%) | 1,941 / 808 (+140%) |
| chat | 16 | 6.91 / 68.78 (-90%) | 2.11 / 6.31 (-67%) | 2.57 / 7.85 (-67%) | 6,183 / 1,807 (+242%) |
| rag | 1 | 47.41 / 188.74 (-75%) | 1.96 / 4.32 (-55%) | 1.96 / 4.28 (-54%) | 344 / 128 (+169%) |
| rag | 4 | 48.49 / 42.21 (+15%) | 2.16 / 5.34 (-60%) | 5.18 / 5.81 (-11%) | 660 / 577 (+14%) |
| batch | 32 | 12.71 / 95.45 (-87%) | 2.58 / 10.11 (-75%) | 4.40 / 13.05 (-66%) | 7,210 / 2,172 (+232%) |

Mean absolute relative error: ttft_s 71%, itl_p50_s 60%, tpot_s 51%, output_tokens_per_s 152%

Caveat: this run reused the same prompts at every concurrency level, and vLLM's prefix cache was on, so TTFT after a workload's first level (and of its first warm-up-sized requests) can be from cached prompts. Treat those TTFT values as too low.

## With the calibrated 2.20 ms per-step overhead (in-sample)

Prediction error: Qwen/Qwen2.5-0.5B-Instruct-AWQ on Tesla T4 (measured: fingerprint_tesla_t4.json); data source: measured; step overhead 2.20 ms (calibrated in-sample)

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 8.06 / 28.63 (-72%) | 4.11 / 3.95 (+4%) | 4.11 / 4.04 (+2%) | 242 / 239 (+1%) |
| chat | 4 | 10.14 / 35.56 (-71%) | 4.15 / 4.09 (+1%) | 4.28 / 4.60 (-7%) | 931 / 808 (+15%) |
| chat | 16 | 10.22 / 68.78 (-85%) | 4.31 / 6.31 (-32%) | 4.94 / 7.85 (-37%) | 3,225 / 1,807 (+79%) |
| rag | 1 | 49.61 / 188.74 (-74%) | 4.16 / 4.32 (-4%) | 4.16 / 4.28 (-3%) | 196 / 128 (+53%) |
| rag | 4 | 51.79 / 42.21 (+23%) | 4.36 / 5.34 (-18%) | 7.52 / 5.81 (+29%) | 476 / 577 (-17%) |
| batch | 32 | 16.01 / 95.45 (-83%) | 4.78 / 10.11 (-53%) | 6.95 / 13.05 (-47%) | 4,579 / 2,172 (+111%) |

Mean absolute relative error: ttft_s 68%, itl_p50_s 19%, tpot_s 21%, output_tokens_per_s 46%

Caveat: this run reused the same prompts at every concurrency level, and vLLM's prefix cache was on, so TTFT after a workload's first level (and of its first warm-up-sized requests) can be from cached prompts. Treat those TTFT values as too low.

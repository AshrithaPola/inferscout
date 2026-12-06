# Prediction error: Qwen2.5-0.5B-Instruct-AWQ on the T4 (clean rerun)

Generated 2026-12-05 from the clean Phase 1 rerun (fresh prompts at every level, commit 8264d3a). Commands: `python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl --model Qwen2.5-0.5B-Instruct-AWQ --gpu t4` (first table) and the same with `--calibrate` (second table).

## Pure roofline (no overhead)

Prediction error: Qwen/Qwen2.5-0.5B-Instruct-AWQ on Tesla T4 (measured: fingerprint_tesla_t4.json); data source: measured; step overhead 0.00 ms

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 5.86 / 27.06 (-78%) | 1.91 / 4.03 (-53%) | 1.91 / 4.07 (-53%) | 518 / 237 (+119%) |
| chat | 4 | 6.83 / 32.47 (-79%) | 1.95 / 4.24 (-54%) | 2.04 / 4.53 (-55%) | 1,941 / 822 (+136%) |
| chat | 16 | 6.91 / 48.64 (-86%) | 2.11 / 6.20 (-66%) | 2.57 / 7.11 (-64%) | 6,183 / 1,945 (+218%) |
| rag | 1 | 47.41 / 194.08 (-76%) | 1.96 / 4.45 (-56%) | 1.96 / 4.41 (-56%) | 344 / 120 (+187%) |
| rag | 4 | 48.49 / 272.80 (-82%) | 2.16 / 5.57 (-61%) | 5.18 / 13.83 (-63%) | 660 / 193 (+242%) |
| batch | 32 | 12.71 / 78.86 (-84%) | 2.58 / 10.44 (-75%) | 4.40 / 13.35 (-67%) | 7,210 / 2,107 (+242%) |

Mean absolute relative error: ttft_s 81%, itl_p50_s 61%, tpot_s 60%, output_tokens_per_s 191%

## With the calibrated 2.31 ms per-step overhead (in-sample)

Prediction error: Qwen/Qwen2.5-0.5B-Instruct-AWQ on Tesla T4 (measured: fingerprint_tesla_t4.json); data source: measured; step overhead 2.31 ms (calibrated in-sample)

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 8.17 / 27.06 (-70%) | 4.21 / 4.03 (+5%) | 4.21 / 4.07 (+3%) | 236 / 237 (-0%) |
| chat | 4 | 10.29 / 32.47 (-68%) | 4.25 / 4.24 (+0%) | 4.38 / 4.53 (-3%) | 909 / 822 (+11%) |
| chat | 16 | 10.37 / 48.64 (-79%) | 4.41 / 6.20 (-29%) | 5.06 / 7.11 (-29%) | 3,153 / 1,945 (+62%) |
| rag | 1 | 49.71 / 194.08 (-74%) | 4.27 / 4.45 (-4%) | 4.27 / 4.41 (-3%) | 192 / 120 (+60%) |
| rag | 4 | 51.94 / 272.80 (-81%) | 4.46 / 5.57 (-20%) | 7.63 / 13.83 (-45%) | 470 / 193 (+144%) |
| batch | 32 | 16.17 / 78.86 (-79%) | 4.88 / 10.44 (-53%) | 7.08 / 13.35 (-47%) | 4,501 / 2,107 (+114%) |

Mean absolute relative error: ttft_s 75%, itl_p50_s 19%, tpot_s 22%, output_tokens_per_s 65%

# Prediction error: Qwen2.5-0.5B-Instruct on the T4 (clean rerun)

Generated 2026-12-05 from the clean Phase 1 rerun (fresh prompts at every level, commit 8264d3a). Commands: `python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl --model Qwen2.5-0.5B-Instruct --gpu t4` (first table) and the same with `--calibrate` (second table).

## Pure roofline (no overhead)

Prediction error: Qwen/Qwen2.5-0.5B-Instruct on Tesla T4 (measured: fingerprint_tesla_t4.json); data source: measured; step overhead 0.00 ms

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 5.86 / 25.79 (-77%) | 4.10 / 6.05 (-32%) | 4.10 / 6.07 (-32%) | 243 / 161 (+51%) |
| chat | 4 | 7.93 / 32.39 (-76%) | 4.14 / 6.37 (-35%) | 4.23 / 6.55 (-35%) | 944 / 574 (+64%) |
| chat | 16 | 8.01 / 52.21 (-85%) | 4.30 / 8.72 (-51%) | 4.76 / 9.33 (-49%) | 3,357 / 1,501 (+124%) |
| rag | 1 | 47.41 / 186.09 (-75%) | 4.15 / 6.69 (-38%) | 4.15 / 6.58 (-37%) | 198 / 96 (+105%) |
| rag | 4 | 49.58 / 232.45 (-79%) | 4.35 / 7.79 (-44%) | 7.37 / 16.43 (-55%) | 487 / 180 (+172%) |
| batch | 32 | 13.81 / 84.36 (-84%) | 4.77 / 13.25 (-64%) | 6.59 / 15.55 (-58%) | 4,836 / 1,824 (+165%) |

Mean absolute relative error: ttft_s 79%, itl_p50_s 44%, tpot_s 44%, output_tokens_per_s 113%

## With the calibrated 2.25 ms per-step overhead (in-sample)

Prediction error: Qwen/Qwen2.5-0.5B-Instruct on Tesla T4 (measured: fingerprint_tesla_t4.json); data source: measured; step overhead 2.25 ms (calibrated in-sample)

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 8.11 / 25.79 (-69%) | 6.35 / 6.05 (+5%) | 6.35 / 6.07 (+5%) | 157 / 161 (-3%) |
| chat | 4 | 11.30 / 32.39 (-65%) | 6.39 / 6.37 (+0%) | 6.51 / 6.55 (-1%) | 613 / 574 (+7%) |
| chat | 16 | 11.38 / 52.21 (-78%) | 6.55 / 8.72 (-25%) | 7.19 / 9.33 (-23%) | 2,225 / 1,501 (+48%) |
| rag | 1 | 49.66 / 186.09 (-73%) | 6.40 / 6.69 (-4%) | 6.40 / 6.58 (-3%) | 137 / 96 (+42%) |
| rag | 4 | 52.95 / 232.45 (-77%) | 6.59 / 7.79 (-15%) | 9.76 / 16.43 (-41%) | 378 / 180 (+110%) |
| batch | 32 | 17.18 / 84.36 (-80%) | 7.02 / 13.25 (-47%) | 9.20 / 15.55 (-41%) | 3,470 / 1,824 (+90%) |

Mean absolute relative error: ttft_s 74%, itl_p50_s 16%, tpot_s 19%, output_tokens_per_s 50%

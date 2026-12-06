# TTFT model: prediction error on the T4 (clean Phase 1 rerun)

Generated 2026-12-06 from the committed Phase 1 runs (Qwen2.5-0.5B-Instruct fp16 and AWQ, vLLM 0.34.0, Colab T4, commit 8264d3a). No new GPU run: these are the same measurements as `prediction_error.md`, compared with a new model. Model: [`inferscout/predictor/ttft.py`](../../../inferscout/predictor/ttft.py).

## What changed

The pure roofline predicted TTFT 74-79% too low (mean absolute error) because it assumed prefill runs at the sustained 20.5 TFLOPS. The TTFT model replaces that with two parts:

1. **Prefill at concurrency 1:** `fixed + roofline_prefill / efficiency`, fitted by least squares on every concurrency-1 request (96 per model: 64 chat with 64-256-token prompts, 32 rag with 1,024-1,536-token prompts).
2. **Waiting at concurrency > 1:** the expected remaining time of the GPU step already running when the request arrives (mean residual E[T²] / 2E[T] over one round of C prefills and n - 1 decode steps), plus one decode step for the running requests that share the first token's step.

| Fit (c = 1 requests) | fixed | efficiency | effective prefill rate | residual SD |
|---|---|---|---|---|
| fp16 | 3.57 ms | 0.256 | 5.3 TFLOPS | 8.9 ms |
| AWQ | 4.32 ms | 0.250 | 5.1 TFLOPS | 9.8 ms |

Prefill reaches about a quarter of the sustained matmul rate, for both models. AWQ's 4-bit weights do not make prefill faster: prefill is compute-bound, and the weights are unpacked to fp16 before the Tensor Core math.

## In-sample: fp16, fitted on its own c = 1 requests

The c = 1 TTFT rows are in-sample. The c > 1 TTFT rows test the queueing part, which has no fitted parameter of its own. The ITL overhead (2.25 ms) is also fitted on this run.

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 26.45 / 25.79 (+3%) | 6.35 / 6.05 (+5%) | 6.35 / 6.07 (+5%) | 155 / 161 (-4%) |
| chat | 4 | 36.83 / 32.39 (+14%) | 6.39 / 6.37 (+0%) | 6.80 / 6.55 (+4%) | 579 / 574 (+1%) |
| chat | 16 | 38.79 / 52.21 (-26%) | 6.55 / 8.72 (-25%) | 8.63 / 9.33 (-7%) | 1,833 / 1,501 (+22%) |
| rag | 1 | 188.61 / 186.09 (+1%) | 6.40 / 6.69 (-4%) | 6.40 / 6.58 (-3%) | 98 / 96 (+2%) |
| rag | 4 | 263.01 / 232.45 (+13%) | 6.59 / 7.79 (-15%) | 18.63 / 16.43 (+13%) | 180 / 180 (+0%) |
| batch | 32 | 69.62 / 84.36 (-17%) | 7.02 / 13.25 (-47%) | 14.71 / 15.55 (-5%) | 2,150 / 1,824 (+18%) |

Mean absolute relative error: TTFT 12%, ITL p50 16%, TPOT 6%, output tok/s 8%. Before (roofline + 2.25 ms overhead, same data): TTFT 74%, ITL p50 16%, TPOT 19%, output tok/s 50%.

## Out-of-sample: AWQ, with everything fitted on fp16

TTFT model and step overhead both come from the fp16 run; nothing is fitted on AWQ data.

| workload | C | TTFT p50 pred / meas (ms) | ITL p50 pred / meas (ms) | TPOT pred / meas (ms) | out tok/s pred / meas |
|---|---|---|---|---|---|
| chat | 1 | 27.11 / 27.06 (+0%) | 4.16 / 4.03 (+3%) | 4.16 / 4.07 (+2%) | 234 / 237 (-1%) |
| chat | 4 | 34.78 / 32.47 (+7%) | 4.20 / 4.24 (-1%) | 4.63 / 4.53 (+2%) | 843 / 822 (+3%) |
| chat | 16 | 37.56 / 48.64 (-23%) | 4.36 / 6.20 (-30%) | 6.50 / 7.11 (-9%) | 2,422 / 1,945 (+25%) |
| rag | 1 | 188.49 / 194.08 (-3%) | 4.21 / 4.45 (-5%) | 4.21 / 4.41 (-5%) | 124 / 120 (+4%) |
| rag | 4 | 267.31 / 272.80 (-2%) | 4.41 / 5.57 (-21%) | 16.44 / 13.83 (+19%) | 200 / 193 (+4%) |
| batch | 32 | 69.68 / 78.86 (-12%) | 4.83 / 10.44 (-54%) | 12.61 / 13.35 (-6%) | 2,501 / 2,107 (+19%) |

Mean absolute relative error: TTFT 8%, ITL p50 19%, TPOT 7%, output tok/s 9%.

(The fp16 fit's fixed term reads 4.34 ms here instead of 3.57 ms because the fit is done against the AWQ architecture's roofline, whose short-prompt prefill is less memory-bound. The efficiency, 0.257, is unchanged.)

## Reading the errors

- **Throughput improved more than TTFT did** (50% → 8% for fp16). The old model's prefills were 4× too short, so it gave the GPU too much time for decoding. With realistic prefill time, the rag c = 4 round time comes out right: 180 predicted vs 180 measured tokens/s.
- **TTFT is under-predicted at high concurrency** (chat c = 16: -26%, batch c = 32: -17%). Two causes, both visible elsewhere in the data: the decode step itself is under-predicted at high batch (ITL -25% and -47%: the per-sequence overhead the step-overhead calibration notes describe), and the model has one request arriving at a time while a closed-loop sweep starts all C requests at once. The mean TTFT at chat c = 16 (77 ms) is well above the p50 (52 ms), which is what the start-of-level burst produces.
- **Errors within about ±10 ms** at c ≤ 4 are inside the fit's residual SD (9-10 ms per request), so they are noise-sized for a single request, though the p50 over 32-64 requests is steadier than that.

## Reproduce

```
python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl \
    --model Qwen2.5-0.5B-Instruct --gpu t4 --calibrate
python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl \
    --model Qwen2.5-0.5B-Instruct-AWQ --gpu t4 --step-overhead-ms 2.25 \
    --prefill-from experiments/phase1/results/qwen2.5-0.5b_fp16_t4/requests.jsonl
```

# L4 predictions on record (Phase 5)

**Status: PREDICTION, not measured.** Committed on 2026-12-06, before any L4 has been rented. Parent commit of the predictor: `73a18e0`. `tests/test_runpod_script.py::test_committed_l4_predictions_match_the_code` fails if the code's output for these files changes.

Two sets of predictions exist, made at two different times:

1. **`l4_spec_*.json` (this commit):** from the L4 **spec sheet** ("spec, not measured": 121 dense fp16 TFLOPS, 300 GB/s, 24 GB). Made before the run.
2. **`l4_fingerprint_*.json` (written on the pod):** `scripts/runpod_l4.sh` regenerates the same predictions from the **measured** L4 fingerprint after Phase 0 and before the first sweep. Those files are part of the downloaded results.

Comparing the two with the measured sweeps separates two errors: trusting the spec sheet, and the model itself.

Made with:

```bash
inferscout predict-plan --model Qwen2.5-0.5B-Instruct     --gpu l4 --calibration t4:fp16 --json experiments/phase5/predictions/l4_spec_qwen2.5-0.5b_fp16.json
inferscout predict-plan --model Qwen2.5-0.5B-Instruct-AWQ --gpu l4 --calibration t4:awq  --json experiments/phase5/predictions/l4_spec_qwen2.5-0.5b_awq.json
inferscout predict-plan --model Qwen2.5-1.5B-Instruct-AWQ --gpu l4 --calibration t4:awq  --json experiments/phase5/predictions/l4_spec_qwen2.5-1.5b_awq.json
```

Each row is one level the script will run, with the same workloads, concurrency levels and request counts as the T4 runs.

- **floor:** the pure roofline on the L4 spec, no fitted constants.
- **sim:** the continuous-batching simulator with the T4-fitted constants carried over unchanged (step overhead 2.25 / 2.31 ms, 0.19 / 0.17 ms per extra sequence, prefill attention at 2.75% / 2.64% of the sustained matmul rate, ~17 ms client latency). **Carrying them over is an assumption,** and its error is what Phase 5 measures.

## Qwen2.5-0.5B-Instruct, fp16

| workload | C | floor TTFT / ITL (ms) | floor tok/s | sim TTFT p50 / p95 (ms) | sim ITL p50 (ms) | sim tok/s | T4 measured ITL p50 (ms) | T4 measured tok/s | sim L4 / T4 tok/s |
|---|---|---|---|---|---|---|---|---|---|
| chat | 1 | 3.3 / 3.30 | 303 | 23.0 / 23.0 | 5.55 | 177 | 6.05 | 161 | 1.10x |
| chat | 4 | 5.0 / 3.34 | 1,181 | 24.0 / 26.5 | 6.16 | 619 | 6.37 | 574 | 1.08x |
| chat | 16 | 5.0 / 3.47 | 4,297 | 33.7 / 51.7 | 8.57 | 1,696 | 8.72 | 1,501 | 1.13x |
| rag | 1 | 8.0 / 3.35 | 290 | 48.3 / 57.3 | 5.60 | 154 | 6.69 | 96 | 1.60x |
| rag | 4 | 9.8 / 3.50 | 975 | 56.5 / 101.7 | 6.32 | 440 | 7.79 | 180 | 2.45x |
| batch | 32 | 5.2 / 3.84 | 7,329 | 37.1 / 154.4 | 12.01 | 2,460 | 13.25 | 1,824 | 1.35x |

## Qwen2.5-0.5B-Instruct-AWQ

| workload | C | floor TTFT / ITL (ms) | floor tok/s | sim TTFT p50 / p95 (ms) | sim ITL p50 (ms) | sim tok/s | T4 measured ITL p50 (ms) | T4 measured tok/s | sim L4 / T4 tok/s |
|---|---|---|---|---|---|---|---|---|---|
| chat | 1 | 1.5 / 1.54 | 650 | 21.8 / 22.6 | 3.85 | 254 | 4.03 | 237 | 1.07x |
| chat | 4 | 2.3 / 1.57 | 2,508 | 25.4 / 27.4 | 4.38 | 863 | 4.24 | 822 | 1.05x |
| chat | 16 | 2.4 / 1.70 | 8,794 | 25.8 / 52.1 | 6.52 | 2,238 | 6.20 | 1,945 | 1.15x |
| rag | 1 | 8.0 / 1.58 | 583 | 49.8 / 59.1 | 3.89 | 207 | 4.45 | 120 | 1.73x |
| rag | 4 | 8.9 / 1.74 | 1,686 | 61.3 / 108.8 | 4.54 | 537 | 5.57 | 193 | 2.78x |
| batch | 32 | 3.0 / 2.08 | 13,418 | 31.8 / 155.2 | 9.59 | 3,047 | 10.44 | 2,107 | 1.45x |

## Qwen2.5-1.5B-Instruct-AWQ (optional sweep; never measured on the T4)

| workload | C | floor TTFT / ITL (ms) | floor tok/s | sim TTFT p50 / p95 (ms) | sim ITL p50 (ms) | sim tok/s |
|---|---|---|---|---|---|---|
| chat | 1 | 3.8 / 3.85 | 260 | 24.8 / 27.4 | 6.16 | 160 |
| chat | 4 | 5.8 / 3.93 | 1,004 | 27.2 / 40.2 | 6.74 | 564 |
| chat | 16 | 6.0 / 4.23 | 3,534 | 37.1 / 105.9 | 9.04 | 1,577 |
| rag | 1 | 28.5 / 3.95 | 224 | 91.8 / 112.7 | 6.26 | 125 |
| rag | 4 | 30.6 / 4.32 | 606 | 110.9 / 229.6 | 7.10 | 298 |
| batch | 32 | 9.6 / 5.11 | 5,131 | 48.5 / 366.6 | 12.63 | 2,184 |

## Claims to check

1. **Chat barely speeds up (1.05–1.15×).** On the T4 a 0.5B decode step is mostly fixed overhead (2.25 ms of ~6 ms), and that overhead is host-side, so a faster GPU shrinks only the remaining ~4 ms. Predicted chat c = 1 ITL: 5.55 ms on the L4 vs 6.05 ms measured on the T4.
2. **Long prompts speed up the most (rag c = 4: 2.45× fp16, 2.78× AWQ).** The T4's rag throughput was limited by slow prefill. A higher FLOP rate shortens it, if the attention kernel runs at the same fraction of peak as on the T4.
3. **The floor-to-simulator gap stays large.** At chat c = 1 the floor ITL is 3.30 ms and the simulated one 5.55 ms: on the L4 most of a small model's decode step would be overhead, not memory reads.

## How these could be wrong

- **The spec sheet is probably too optimistic.** The L4 is a 72 W card. The T4 (70 W) sustained 32% of its spec fp16 rate under load. If the L4 behaves the same way, its real prefill rate is far below 121 TFLOPS, and the rag predictions above are too fast. The fingerprint-based predictions written on the pod will show how much of the error this explains.
- **Prefill attention efficiency may not carry over.** The 2.75% figure was fitted on the T4, where vLLM uses the Triton attention backend. The L4 (Ada) can run FlashAttention, which would make long-prompt TTFT much faster than predicted.
- **Host overhead depends on the pod's CPU.** The 2.25 ms step overhead and the ~17 ms client latency were measured with Colab's CPU. A faster or slower pod CPU moves every chat number.
- **The token budget (2048) and sequence limit (256) are assumptions** carried over from the T4 vLLM log; a different vLLM version on the pod could use other defaults.

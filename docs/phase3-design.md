# Phase 3 design: roofline predictor

**Goal:** predict TTFT, inter-token latency and throughput for any (model, quantization, GPU, workload, concurrency) without running it, explain the bottleneck, and report how wrong the prediction is once Phase 1 measurements exist.

**Status (2026-12-05):** code and CPU tests done (built ahead with the owner's approval). No measured Phase 1 data yet, so **no prediction error has been measured**. All "measured" rows in the tests are synthetic and labeled `"source": "synthetic"`.

Code: [`inferscout/predictor/`](../inferscout/predictor/): `model.py` (config → counts), `gpu.py` (fingerprint or spec sheet), `roofline.py` (predictions + explanations + calibration), `error.py` (predicted vs measured). Tests: [`tests/test_predictor.py`](../tests/test_predictor.py).

## Inputs

**Models:** Hugging Face `config.json` files saved in [`data/models/`](../data/models/) with their source URL (Qwen2.5 0.5B/1.5B/3B Instruct, plus AWQ and GPTQ variants). The parameter count computed from the config matches the published safetensors count exactly for 0.5B (494,032,768), 1.5B (1,543,714,304) and 3B (3,085,938,688); this is a unit test. Llama 3.2 configs are gated behind a Hugging Face account, so they are not included.

**GPUs:**
- **T4: measured** fingerprint from Phase 0: 20.52 TFLOPS sustained fp16, 241.9 GB/s.
- **L4: spec, not measured:** 121 TFLOPS dense fp16 (NVIDIA lists 242 "with sparsity"), 300 GB/s, 24 GB, from https://www.nvidia.com/en-us/data-center/l4/. Phase 0 showed the T4 sustains only ~32% of its spec FLOP/s, so L4 predictions are optimistic until an L4 fingerprint is measured (Phase 5). Drop `fingerprint_nvidia_l4.json` into `experiments/phase0/results/` and `load_gpu("l4")` uses it automatically.

## The model

Each forward pass takes at least `max(FLOPs / FLOP-rate, bytes / bandwidth)` + a per-step overhead (0 until calibrated).

| Pass | FLOPs | Bytes |
|---|---|---|
| Prefill, prompt p | 2 × linear params × p + 2 × vocab × hidden (logits for the last token only) + causal attention 4 × layers × attn_dim × p(p+1)/2 | weights once + p tokens of KV written |
| Decode step, batch B, context c | 2 × (linear + vocab × hidden) × B + 4 × layers × attn_dim × B × c | weights once + B × (c + 1) tokens of KV |

"Weights" per pass = block linear weights at their quantized size + the fp16 embedding matrix (it is also the output projection when embeddings are tied, and the logits need every row).

Closed-loop serving with C requests of p prompt / n output tokens:
- round = C × prefill + (n − 1) × decode step; throughput = C × n / round
- TTFT = prefill (+ half a decode step if other requests are running). This is the floor, used for pruning. The calibrated TTFT model below replaces it when measurements exist.
- TPOT = ((n − 1) × decode step + (C − 1) × prefill) / (n − 1)
- KV capacity = (utilization × memory − weights − context/cuBLAS) / KV bytes per token; if C × (p + n) exceeds it, only that many requests run and the rest queue (flagged).

## What the model already shows (predictions, not measurements)

- **Quantized small models are dominated by the fp16 embedding matrix.** Qwen2.5-0.5B-AWQ reads 458 MB per decode step, and 272 MB (59%) of that is the 151,936 × 896 fp16 embedding/lm_head that AWQ doesn't quantize. So 4-bit weights give ~2.1× faster decode than fp16, not 4× (unit test: `test_quantized_decode_is_faster_but_not_by_bit_ratio`).
- **Long-context decode stays memory-bound at any batch size** on this GQA model. Each added request brings 12,288 bytes of KV per context token for only 4 × 24 × 896 = 86,016 attention FLOPs per token, 7 FLOPs/byte, far below the T4's ridge of ~85. For the 0.5B model, above ~1,000 tokens of context, more concurrency never makes decode compute-bound.
- **Prefill-heavy workloads are compute-bound.** A 1,280-token RAG prompt on the T4 takes ~48 ms of math per request, so at concurrency 8 about 77% of GPU time goes to prefill.

## Prediction error (once Phase 1 data exists)

```bash
python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl --model Qwen2.5-0.5B-Instruct --gpu t4
python -m inferscout.predictor.error ... --calibrate   # fit the per-step overhead (in-sample, labeled as such)
```

Error = (predicted − measured) / measured, per metric (TTFT p50, ITL p50, TPOT, output tokens/s), plus mean absolute relative error. Without calibration the roofline is a floor, so latency errors should be negative (too optimistic). The size of that gap is the finding: it is the fraction of time the GPU spends on something other than reading weights or doing math. Calibrating on one workload and checking the error on another gives an out-of-sample number for the write-up.

## TTFT model (calibrated, `inferscout/predictor/ttft.py`)

The roofline TTFT was 74-79% too low on the T4. The TTFT model has two parts:

- **Prefill at concurrency 1** = `fixed + roofline_prefill / efficiency`, fitted by least squares on per-request (prompt length, TTFT) pairs at concurrency 1. Prompts of at least two lengths are required to separate the fixed part from the per-token part.
- **TTFT at concurrency C > 1** = prefill + mean residual of the running step + one decode step. The mean residual is E[T²] / 2E[T] over one round (C prefills of length P, n − 1 decode steps of length d): `(C P² + (n − 1) d²) / (2 (C P + (n − 1) d))`. The extra decode step is the running requests' tokens, which share the step that produces the new request's first token.

`predict(..., prefill_calibration=...)` uses the calibrated prefill everywhere (TTFT, round time, throughput, TPOT). Without it, every number stays a floor or ceiling, so pruning stays safe.

T4 fit (Qwen2.5-0.5B, 96 requests per model): fp16 fixed 3.57 ms, efficiency 0.256; AWQ 4.32 ms, 0.250. Prefill reaches ~5.2 TFLOPS of the 20.5 sustained. Error: TTFT 12% mean absolute (fp16, queueing rows out-of-sample), 8% on AWQ with everything fitted on fp16; throughput error fell from 50% to 8%. Full tables: [experiments/phase1/results/ttft_model.md](../experiments/phase1/results/ttft_model.md).

Not modeled: all C requests arriving together at the start of a level, chunked prefill splitting long prompts, preemption. These raise the measured mean and p95 above the predicted p50.

## Continuous-batching simulator (`inferscout/predictor/simulator.py`)

A discrete-event replay of a vLLM V1 engine: one loop iteration per GPU step, chunked prefill under a token budget, first-come-first-served admission limited by sequence slots and KV blocks, recompute preemption when blocks run out. Step time = roofline + step overhead (2.25 ms) + 0.191 ms per running sequence beyond the first + prefill attention at ~2.7% of the sustained rate (split TTFT fit). It produces per-request records in the harness format, so the same `summarize()` gives p50/p95.

Validation on the T4 runs ([experiments/phase1/results/simulator_validation.md](../experiments/phase1/results/simulator_validation.md)): out-of-sample on AWQ with every constant from fp16, TTFT p50 10%, TTFT p95 12%, ITL p50 9%, throughput 4% mean absolute error. ITL p95 is weak (36%) because the simulator has no timing noise.

Use it for: p95 latency, burst arrivals, open-loop traffic (requests with `arrival_s`), KV-cache pressure on larger models. Use the analytic `predict()` for fast pruning and floors.

## Known limits

- No dequantization cost for AWQ/GPTQ kernels: quantized compute-bound phases (prefill) are predicted at the fp16 rate.
- No chunked-prefill scheduling: a long prefill is assumed to run between decode steps, not split across them.
- One overhead constant per (model, GPU), fitted, not derived.
- KV capacity ignores vLLM's activation reservation (upper bound).

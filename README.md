# InferScout

> **Status: early development.** Phases 0–2 are complete on the free T4: hardware fingerprint ([summary](docs/phase0-summary.md)), serving benchmarks, and the quality eval. The L4 validation (Phase 5) has not run yet.

InferScout recommends the cheapest way to serve an open LLM that still meets your **latency, budget, and quality** limits. It then checks that recommendation against real benchmarks. It targets small GPUs (NVIDIA T4, L4) and small open models (0.5B–3B parameters, such as Qwen and Llama 3.2, including their AWQ/GPTQ versions).

## Why InferScout?

Tools such as BentoML's llm-optimizer and NVIDIA's AIConfigurator already find fast serving configs under a latency target. InferScout adds five things:

1. **Quality-aware recommendations.** Each quantization setting is scored on *your* task. A config that loses too much accuracy is rejected, however fast it is.
2. **Budget-aware search.** A cheap predictor rules out hopeless configs first. Successive halving then spends real GPU minutes only on the promising ones.
3. **Hardware fingerprint in PyTorch.** Microbenchmarks measure a GPU's real matmul throughput and memory bandwidth. A roofline model uses those numbers to predict latency, and the prediction error is reported openly.
4. **Bottleneck explanation.** Every recommendation says *why* it was chosen (for example, memory-bound decode or KV-cache pressure), using evidence from the PyTorch profiler, vLLM metrics, and `nvidia-smi`.
5. **Self-host vs. API break-even.** The request volume at which self-hosting becomes cheaper than a paid API.

**Stretch goals:** realistic traffic replay, and a CI regression check with GitHub Actions.

## Roadmap

| Phase | Name | Description | Status |
|---|---|---|---|
| 0 | Hardware fingerprint | PyTorch microbenchmarks: matmul throughput, memory bandwidth, GPU memory | Complete ([summary](docs/phase0-summary.md)) |
| 1 | Benchmark harness | vLLM × concurrency × quantization across workload profiles (chat, long-prompt RAG, batch). Measures TTFT, inter-token latency, p50/p95, throughput, peak GPU memory | Complete on T4: Qwen2.5-0.5B fp16 and AWQ, clean rerun with fresh prompts per level ([design](docs/phase1-design.md)) |
| 2 | Quality eval | Accuracy for each quantization setting | Complete on T4: GSM8K, 200 questions, fp16 vs AWQ ([design](docs/phase2-design.md)) |
| 3 | Predictor | Roofline model built from the fingerprint, with prediction error vs. measured results | Error measured on T4: ITL within ±5% at concurrency ≤ 4 after calibrating a ~2.3 ms per-step overhead. The roofline TTFT was 3–4× too low; the calibrated TTFT model (prefill at ~25% of peak + queueing) brings TTFT error to 8–12% and throughput error to 8–9% ([design](docs/phase3-design.md), [TTFT model](experiments/phase1/results/ttft_model.md)) |
| 4 | Recommender | Predictor pruning, successive halving, constraints, bottleneck explanations, break-even vs. API | Runs on the real T4 results and quality comparison; the T4 price is still synthetic ([design](docs/phase4-design.md)) |
| 5 | Validation + write-up | Rented L4 run, T4 vs. L4 comparison, published write-up | Report generator built; L4 run planned, not done ([runbook](docs/phase5-runbook.md)) |

See [docs/project-plan.md](docs/project-plan.md) for the detailed plan. Phases 2–5 were built ahead of the GPU runs (approved 2026-12-05). Phases 1–4 now run on real T4 measurements. Anything still synthetic (the T4 price, all L4 numbers) is labeled as such.

## Results

**Phase 0 (T4 hardware fingerprint):** see [docs/phase0-summary.md](docs/phase0-summary.md). Sustained fp16 throughput is ~20.5 TFLOPS (32% of the 65 TFLOPS spec, limited by the 70 W power cap), memory bandwidth is 241.9 GB/s (76% of spec), and ~14.4 GiB of the 16 GB is usable.

**Phase 1 (serving benchmarks, T4, vLLM 0.34.0, Qwen2.5-0.5B-Instruct):** results in [`experiments/phase1/results/`](experiments/phase1/results/), charts in [`charts/t4/`](charts/t4/).

| Workload, concurrency | Metric | fp16 | AWQ (4-bit) |
|---|---|---|---|
| chat, c = 1 | ITL p50 | 6.05 ms | 4.03 ms (1.50× faster) |
| chat, c = 16 | output tokens/s | 1,501 | 1,945 (+30%) |
| chat, c = 16 | TTFT p95 | 170 ms | 233 ms |
| rag, c = 1 | TTFT p50 (~1,260-token prompt) | 186 ms | 194 ms |
| batch, c = 32 | output tokens/s | 1,824 | 2,107 (+16%) |

The roofline predicted AWQ decode would be 2.1× faster. It is 1.5×, because every decode step also pays ~2.3 ms of fixed overhead that quantization can't shrink.

**Phase 2 (quality, GSM8K, 200 questions):** fp16 **41.5%**, AWQ **30.5%**. AWQ is **11.0 points worse** (95% CI 3.4–18.6, McNemar p = 0.007), which fails the 3-point gate conclusively. Results in [`experiments/phase2/results/`](experiments/phase2/results/).

**Recommendation (chat, TTFT p95 ≤ 500 ms, ≤ $1/h, ≤ 2-point accuracy drop):** fp16 on the T4 at concurrency 16. AWQ is faster and cheaper per request but is rejected for accuracy ([full output](experiments/phase1/results/recommend_chat_t4.md); the T4 price in it is synthetic).

## Budget tracker

The total budget for the whole project is **under $30**. Development runs on free Colab/Kaggle T4 GPUs, and about $20 is set aside for the final L4 validation.

| Date | Provider | GPU | Hours | Cost (USD) |
|---|---|---|---|---|
| | | | | |
| **Total** | | | | **$0.00** |

## Repository layout

```
inferscout/        Python package
  fingerprint/     Phase 0: hardware microbenchmarks, GPU spec sheets
  harness/         Phase 1: benchmark harness (workloads, streaming client, metrics)
  quality/         Phase 2: quality eval and baseline comparison
  predictor/       Phase 3: roofline latency predictor and error report
  recommender/     Phase 4: search, pricing, break-even, recommendation
  report/          Phase 5: T4 vs L4 comparison and write-up draft
data/              Model configs (from Hugging Face), eval data, synthetic example prices
experiments/       Per-phase experiment scripts and results
examples/          Example inputs (synthetic)
notebooks/         Colab notebooks for GPU sessions
tests/             Tests (CPU only; run in GitHub Actions)
docs/              Plan, design docs, learning log, session notes
```

## License

[MIT](LICENSE) © 2026 Ashritha

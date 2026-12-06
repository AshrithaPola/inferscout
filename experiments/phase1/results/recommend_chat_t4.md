# recommend output with the real T4 fp16 and AWQ results (2026-12-05)

**Caveat (old harness).** This run sent the same prompts at every concurrency level while vLLM's prefix cache was on, so TTFT is reliable only for the first concurrency level of each workload (chat c = 1, rag c = 1, batch c = 32), minus the first 4 requests of that level, which the warm-up had already sent. ITL and throughput are fine for chat and batch (short prompts). For rag c = 4, throughput, TPOT and ITL p95 are optimistic too, because the skipped ~150 ms prefills would otherwise share the GPU with decode. See the Phase 1 entry in `docs/learning-log.md`. The chat limit used here (TTFT p95 <= 500 ms) is far above every measured TTFT, so the cached prompts don't change which configs pass.

Quality drops and the T4 price are still synthetic (no Phase 2 results yet; no verified paid T4 price), so this is not a real recommendation.

```
python -m inferscout recommend --workload chat --p95-ttft-ms 500 --max-usd-per-hour 1.0 --max-quality-drop 2 --gpus t4 --models Qwen2.5-0.5B-Instruct Qwen2.5-0.5B-Instruct-AWQ --results Qwen2.5-0.5B-Instruct:t4:experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl Qwen2.5-0.5B-Instruct-AWQ:t4:experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl

InferScout recommendation: chat (160 prompt / 192 output tokens)
Limits: TTFT p95 <= 500.0 ms, <= $1.0/GPU-hour, accuracy drop <= 2.0 points

SYNTHETIC: quality drops, T4 price. Not a real recommendation until these are replaced.

Pick: Qwen2.5-0.5B-Instruct-AWQ on T4, concurrency 16
    TTFT p95 103.1 ms | ITL p95 19.25 ms | 1,807 output tok/s | accuracy drop 1.5 pts
    $0.0103 per 1k requests at full load ($0.35/h, price synthetic)
Runner-up (different model or GPU): Qwen2.5-0.5B-Instruct on T4, concurrency 16
    TTFT p95 97.3 ms | ITL p95 18.85 ms | 1,533 output tok/s | accuracy drop 0.0 pts
    $0.0122 per 1k requests at full load ($0.35/h, price synthetic)

Why (bottleneck):
  - Decode is memory-bound: each step reads 458 MB of weights + 51 MB of KV cache at 241.9 GB/s = 2.10 ms, while its math needs 0.79 ms. It becomes compute-bound around batch 52 (now 16), so more concurrency still adds throughput until then.
  - The fp16 embedding/lm_head matrix is 59% of the weight bytes read per decode step (272 MB for a 151,936-token vocabulary). Quantizing the block weights cannot shrink this part.
  - Measured ITL p95 is 9.2x the roofline floor: ~89% of each decode step is overhead (launches, scheduling, sampling, HTTP), not memory or math.

Break-even vs APIs (one always-on T4, synthetic):
  - OpenAI gpt-5-nano ($0.05/$0.4 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 3,012,972 requests/month (1.15 req/s average)
  - OpenAI gpt-4o-mini ($0.15/$0.6 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 1,835,489 requests/month (0.70 req/s average)
  - DeepInfra Meta-Llama-3.1-8B-Instruct-Turbo ($0.02/$0.04 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 23,483,456 requests/month (8.94 req/s average)
  - DeepInfra Qwen3.5-9B ($0.1/$0.15 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 5,703,125 requests/month (2.17 req/s average)
  - Together AI Qwen3.5 9B ($0.17/$0.25 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 3,397,606 requests/month (1.29 req/s average)
  (These APIs serve different, mostly larger models: break-even assumes their answers are good enough for your task. Phase 2 quality is measured only for the self-hosted models.)

Search: 14 candidates; 0 failed quality, 0 over budget, 0 pruned by the predictor without GPU time; 576 requests measured in 4 successive-halving rounds.
```

# recommend output with the real T4 fp16 results (2026-12-05)

```
python -m inferscout recommend --workload chat --p95-ttft-ms 500 --max-usd-per-hour 1.0 --max-quality-drop 2 --gpus t4 --models Qwen2.5-0.5B-Instruct --results Qwen2.5-0.5B-Instruct:t4:experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl

InferScout recommendation: chat (160 prompt / 192 output tokens)
Limits: TTFT p95 <= 500.0 ms, <= $1.0/GPU-hour, accuracy drop <= 2.0 points

SYNTHETIC: quality drops, T4 price. Not a real recommendation until these are replaced.

Pick: Qwen2.5-0.5B-Instruct on T4, concurrency 16
    TTFT p95 97.3 ms | ITL p95 18.85 ms | 1,533 output tok/s | accuracy drop 0.0 pts
    $0.0122 per 1k requests at full load ($0.35/h, price synthetic)

Why (bottleneck):
  - Decode is memory-bound: each step reads 988 MB of weights + 51 MB of KV cache at 241.9 GB/s = 4.29 ms, while its math needs 0.79 ms. It becomes compute-bound around batch 113 (now 16), so more concurrency still adds throughput until then.
  - Measured ITL p95 is 4.4x the roofline floor: ~77% of each decode step is overhead (launches, scheduling, sampling, HTTP), not memory or math.

Break-even vs APIs (one always-on T4, synthetic):
  - OpenAI gpt-5-nano ($0.05/$0.4 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 3,012,972 requests/month (1.15 req/s average)
  - OpenAI gpt-4o-mini ($0.15/$0.6 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 1,835,489 requests/month (0.70 req/s average)
  - DeepInfra Meta-Llama-3.1-8B-Instruct-Turbo ($0.02/$0.04 per 1M in/out, checked 2026-12-05): never on one GPU ($0.0122 vs $0.0109 per 1k requests at full load)
  - DeepInfra Qwen3.5-9B ($0.1/$0.15 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 5,703,125 requests/month (2.17 req/s average)
  - Together AI Qwen3.5 9B ($0.17/$0.25 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 3,397,606 requests/month (1.29 req/s average)
  (These APIs serve different, mostly larger models: break-even assumes their answers are good enough for your task. Phase 2 quality is measured only for the self-hosted models.)

Search: 7 candidates; 0 failed quality, 0 over budget, 0 pruned by the predictor without GPU time; 240 requests measured in 3 successive-halving rounds.
```

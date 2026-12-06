# recommend output: real T4 measurements + real Phase 2 quality (2026-12-05)

Inputs: the clean Phase 1 rerun (fresh prompts at every level) for fp16 and AWQ Qwen2.5-0.5B-Instruct, and the Phase 2 GSM8K comparison (`experiments/phase2/results/awq_vs_fp16_compare.json`: AWQ 11.0 points below fp16, 95% CI 3.4–18.6). Only the T4 price is synthetic: no provider in `data/pricing.yaml` has a verified paid T4 price.

Result: AWQ is rejected by the quality gate, and fp16 at concurrency 16 is picked. The earlier run with synthetic quality drops (AWQ assumed 1.5 points) picked AWQ.

```
python -m inferscout recommend --workload chat --p95-ttft-ms 500 --max-usd-per-hour 1.0 --max-quality-drop 2 --gpus t4 --models Qwen2.5-0.5B-Instruct Qwen2.5-0.5B-Instruct-AWQ --results Qwen2.5-0.5B-Instruct:t4:experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl Qwen2.5-0.5B-Instruct-AWQ:t4:experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl --quality-compare experiments/phase2/results/awq_vs_fp16_compare.json

InferScout recommendation: chat (160 prompt / 192 output tokens)
Limits: TTFT p95 <= 500.0 ms, <= $1.0/GPU-hour, accuracy drop <= 2.0 points

SYNTHETIC: T4 price. Not a real recommendation until these are replaced.

Pick: Qwen2.5-0.5B-Instruct on T4, concurrency 16
    TTFT p95 169.5 ms | ITL p95 17.26 ms | 1,501 output tok/s | accuracy drop 0.0 pts
    $0.0124 per 1k requests at full load ($0.35/h, price synthetic)

Rejected by the quality gate:
  - Qwen2.5-0.5B-Instruct-AWQ: accuracy drop 11.0 pts > 2 allowed

Why (bottleneck):
  - Decode is memory-bound: each step reads 988 MB of weights + 51 MB of KV cache at 241.9 GB/s = 4.29 ms, while its math needs 0.79 ms. It becomes compute-bound around batch 113 (now 16), so more concurrency still adds throughput until then.
  - Measured ITL p95 is 4.0x the roofline floor: ~75% of each decode step is overhead (launches, scheduling, sampling, HTTP), not memory or math.

Break-even vs APIs (one always-on T4, synthetic):
  - OpenAI gpt-5-nano ($0.05/$0.4 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 3,012,972 requests/month (1.15 req/s average)
  - OpenAI gpt-4o-mini ($0.15/$0.6 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 1,835,489 requests/month (0.70 req/s average)
  - DeepInfra Meta-Llama-3.1-8B-Instruct-Turbo ($0.02/$0.04 per 1M in/out, checked 2026-12-05): never on one GPU ($0.0124 vs $0.0109 per 1k requests at full load)
  - DeepInfra Qwen3.5-9B ($0.1/$0.15 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 5,703,125 requests/month (2.17 req/s average)
  - Together AI Qwen3.5 9B ($0.17/$0.25 per 1M in/out, checked 2026-12-05): self-hosting is cheaper above 3,397,606 requests/month (1.29 req/s average)
  (These APIs serve different, mostly larger models: break-even assumes their answers are good enough for your task. Phase 2 quality is measured only for the self-hosted models.)

Search: 14 candidates; 7 failed quality, 0 over budget, 0 pruned by the predictor without GPU time; 240 requests measured in 3 successive-halving rounds.
```

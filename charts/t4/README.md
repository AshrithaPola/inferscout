# T4 charts (real measurements)

Made with:

```bash
python scripts/make_charts.py --out charts/t4 \
  --summary "fp16 T4=experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl" \
  --summary "AWQ T4=experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl" \
  --predict "fp16 T4=Qwen2.5-0.5B-Instruct:t4" --predict "AWQ T4=Qwen2.5-0.5B-Instruct-AWQ:t4" \
  --quality experiments/phase2/results/awq_vs_fp16_compare.json
```

- Latency, throughput and predicted-vs-measured: chat workload, clean Phase 1 rerun (fresh prompts at every concurrency level, so no prefix-cache hits), Qwen2.5-0.5B-Instruct fp16 and AWQ, vLLM 0.34.0, free Colab T4, 2026-12-06 UTC. The predicted-vs-measured chart uses the pure roofline floor (no per-step overhead).
- Accuracy: Phase 2, 200 GSM8K test questions, temperature 0, same T4 session type. Error bars are 95% Wilson intervals for each accuracy on its own; the paired drop (11.0 points, 95% CI 3.4–18.6, McNemar p = 0.007) is the tighter test.

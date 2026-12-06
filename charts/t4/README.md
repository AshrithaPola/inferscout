# T4 charts (real measurements)

Made with:

```bash
python scripts/make_charts.py --out charts/t4 \
  --summary "fp16 T4=experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl" \
  --summary "AWQ T4=experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl" \
  --predict "fp16 T4=Qwen2.5-0.5B-Instruct:t4" --predict "AWQ T4=Qwen2.5-0.5B-Instruct-AWQ:t4"
```

Workload: chat. Model: Qwen2.5-0.5B-Instruct (fp16 and AWQ) on vLLM 0.34.0, free Colab T4, 2026-12-06 UTC. The predicted-vs-measured chart uses the pure roofline floor (no per-step overhead).

**Caveat (old harness).** This run sent the same prompts at every concurrency level while vLLM's prefix cache was on, so TTFT is reliable only for the first concurrency level of each workload (chat c = 1, rag c = 1, batch c = 32), minus the first 4 requests of that level, which the warm-up had already sent. ITL and throughput are fine for chat and batch (short prompts). For rag c = 4, throughput, TPOT and ITL p95 are optimistic too, because the skipped ~150 ms prefills would otherwise share the GPU with decode. See the Phase 1 entry in `docs/learning-log.md`. In the latency chart, the TTFT points at c = 4 and 16 are therefore from cached prompts. The ITL and throughput charts are unaffected.

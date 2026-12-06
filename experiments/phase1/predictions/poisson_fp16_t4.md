# Predictions on record: open-loop (Poisson) traffic, Qwen2.5-0.5B-Instruct fp16, Colab T4

**Status: PREDICTION, not measured.** Committed on 2026-12-06, before the open-loop run ([`notebooks/phase1_poisson.ipynb`](../../../notebooks/phase1_poisson.ipynb)) has ever been executed. The predictor's parent commit is `e5cefbf`. `tests/test_open_loop.py::test_committed_predictions_match_the_simulator` fails if the simulator's output for these levels changes, so a later model change can't silently move them.

Generated with the continuous-batching simulator, every constant fitted on the earlier closed-loop T4 runs (no open-loop data was used):

```
python -m inferscout.predictor.simulator --workload chat --arrival-rate 2 8 14 --num-requests 256 \
    --model Qwen2.5-0.5B-Instruct --label fp16 --kv-capacity 913408 --json experiments/phase1/predictions/poisson_chat_fp16_t4.json
python -m inferscout.predictor.simulator --workload rag --arrival-rate 1 2 3 4 --num-requests 128 \
    --model Qwen2.5-0.5B-Instruct --label fp16 --kv-capacity 913408 --json experiments/phase1/predictions/poisson_rag_fp16_t4.json
```

Constants: step overhead 2.25 ms, 0.191 ms per running sequence beyond the first, prefill attention at 2.75% of the sustained 20.5 TFLOPS (matmul at 100%), client-side latency 17.4 ms, KV cache 913,408 tokens, token budget 2048 (assumption). The simulated requests have the exact lengths and Poisson send times the harness will use (same seed, 1234).

## Predicted numbers

| workload | rate | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | TPOT mean (ms) | e2e p95 (s) | out tok/s | max in flight | max waiting |
|---|---|---|---|---|---|---|---|---|
| chat | 2 req/s | 30.8 / 37.9 | 6.76 / 7.57 | 6.92 | 1.76 | 378 | 10 | 0 |
| chat | 8 req/s | 34.8 / 43.7 | 8.82 / 11.91 | 9.39 | 2.53 | 1,391 | 29 | 0 |
| chat | 14 req/s | 45.8 / 67.6 | 15.75 / 24.65 | 16.38 | 4.39 | 2,503 | 61 | 0 |
| rag | 1 req/s | 196.5 / 284.7 | 6.41 / 6.95 | 7.92 | 0.94 | 45 | 4 | 0 |
| rag | 2 req/s | 211.6 / 379.1 | 6.88 / 7.67 | 10.97 | 1.23 | 104 | 7 | 1 |
| rag | 3 req/s | 250.9 / 776.4 | 7.95 / 172.16 | 23.54 | 3.10 | 157 | 19 | 2 |
| rag | 4 req/s | 375.1 / 940.4 | 8.50 / 263.86 | 37.12 | 6.25 | 186 | 36 | 3 |

"max in flight" = requests sent and not yet finished at the same time; "max waiting" = requests the engine had not started at all.

## Claims to check

1. **Chat does not queue, it slows down.** At 14 req/s about 60 requests are in flight, yet none waits for admission: continuous batching takes every request into the running batch at once. The cost appears in ITL instead (6.8 → 15.8 ms p50), because each extra running sequence adds ~0.19 ms to every step. TTFT stays below 70 ms at p95.
2. **Rag TTFT rises sharply between 2 and 3 req/s.** One ~1,260-token prefill takes ~170 ms of GPU time here, so 3 req/s keeps the GPU about half busy with prefills alone, and arrivals that land close together wait for each other: TTFT p95 doubles from 379 to 776 ms.
3. **Rag ITL p95 jumps from ~8 ms to ~170 ms at 3 req/s.** Once prefills often overlap with other requests' decoding, more than 5% of token gaps contain a whole ~170 ms prefill, so p95 lands on those stalls. This is the effect chunked prefill is meant to limit; with a 2048-token budget a 1,260-token prompt fits in one step, so it is not split.
4. **Throughput tracks the offered load until rag saturates.** Below saturation, output tokens/s ≈ rate × mean output length (chat ~190 tokens, rag ~48), because every request is served. The predicted rag 4 req/s level reaches only 3.76 req/s served over the run: the queue is still draining when the last request arrives.

## How these could be wrong

- **The token budget is an assumption (2048).** If vLLM used a larger budget, nothing changes for these prompt sizes. If it used a smaller one, long rag prompts would be split across steps: ITL p95 lower, TTFT higher.
- **Open-loop client timing.** The harness sends from one Python event loop. At 14 req/s with ~60 open streams, late sends or slow reads would inflate measured TTFT. The recorded send times show this (`start` per request), and the validation replays them.
- **The per-sequence overhead was fitted on closed-loop runs up to 32 sequences.** Chat at 14 req/s goes to ~60, so that level extrapolates.
- **Prefill attention at 2.75% of peak is fitted, not explained.** If its cause depends on batch composition, mixed batches under open load can behave differently from the closed-loop runs.

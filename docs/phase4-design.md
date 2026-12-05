# Phase 4 design: recommender

**Goal:** given a model family, a workload, latency limits, a budget and a minimum quality, recommend the cheapest serving config and explain why, while spending as little real GPU time as possible on the search.

**Status (2026-12-05):** code and CPU tests done (built ahead with the owner's approval). Every number it has produced so far comes from the **SyntheticEvaluator** (roofline × fixed factors) and **synthetic prices**. No real recommendation exists yet.

Code: [`inferscout/recommender/`](../inferscout/recommender/): `pricing.py`, `search.py`, `evaluators.py`, `recommend.py`. Tests: [`tests/test_recommender.py`](../tests/test_recommender.py). Example spec: [`examples/recommend_synthetic.json`](../examples/recommend_synthetic.json).

## Pipeline

1. **Candidates:** every model variant × GPU × concurrency in the spec. The demo has 7 variants × 2 GPUs × 4 concurrency levels = 56.
2. **Quality gate (Phase 2):** drop variants whose verdict is `fail` / `fail (inconclusive)`, and variants with no verdict unless `allow_missing_quality`. `pass (inconclusive)` is accepted by default (`allow_inconclusive_quality`) and shown in the report.
3. **Hourly budget:** drop GPUs whose price is above `max_gpu_hourly_usd`.
4. **Predictor pruning (Phase 3):** the roofline gives a latency floor and a throughput ceiling. A candidate is dropped only if its floor already breaks a latency limit or its ceiling is below the required throughput, because then no measurement can pass. Example: Qwen2.5-0.5B on the T4 at concurrency 1 has a ceiling of 244 output tokens/s, so with `min_output_tokens_per_s: 500` it is pruned without spending any GPU time.
5. **Successive halving:** measure all survivors with a few requests, rank them by cost per 1M output tokens (a candidate that breaks a limit ranks last), keep the best 1/eta, multiply the requests by eta, and repeat. Example with eta 2: 8 survivors × 16 requests, then 4 × 32, 2 × 64, 1 × 128 = 512 requests, instead of 1,024 to measure all 8 at full size (unit test). `max_gpu_seconds` stops the search early and returns the best config measured so far.
6. **Explanation:** the predictor's bottleneck statements (memory- vs compute-bound decode, prefill share, KV pressure, the fp16 embedding share for quantized models), plus the gap between measured ITL and the roofline floor.
7. **Break-even vs API:** see below.

## Evaluators (where measurements come from)

| Evaluator | Use | Source label |
|---|---|---|
| `SyntheticEvaluator` | tests and demos only | `synthetic` |
| `ResultsEvaluator` | rerun the search offline over real Phase 1 `summary.jsonl` files | from the file (`measured`) |
| `HarnessEvaluator` | live: sends requests with the Phase 1 client to the running server for each (model, GPU) | `measured` |

On a single Colab T4, only one vLLM server runs at a time, so a live search covers concurrency levels (and settings) of one model per server start. The practical flow: run Phase 1 sweeps for each variant, then `ResultsEvaluator` over the saved files.

## Cost and break-even

Prices are **inputs**. The committed [`data/pricing/synthetic_example_prices.json`](../data/pricing/synthetic_example_prices.json) is synthetic (`"source": "synthetic"`), and every report says so. Replace it with prices you looked up, with date and URL, before reading any cost figure.

- Cost per 1M output tokens at full load = hourly price / (tokens/s × 3600) × 1e6. Example: $0.35/h at 1,000 tok/s → $0.097.
- Break-even with one always-on GPU (730 h/month): requests/month = hourly × 730 / API cost per request. It only counts if one GPU can serve that many requests (capacity = requests/s × seconds/month). Otherwise the report says it never breaks even.
- Example (synthetic prices): $0.35/h → $255.50/month. A request with 200 prompt + 200 output tokens costs $0.00015 on the example API → break-even at 1,703,333 requests/month (0.65 requests/s on average). The arithmetic is a unit test.

## Run the demo

```bash
python -m inferscout.recommender.recommend examples/recommend_synthetic.json        # markdown report
python -m inferscout.recommender.recommend examples/recommend_synthetic.json --json # full result
```

The report starts with a **SYNTHETIC** banner whenever measurements or prices are synthetic.

## Known limits

- The objective is cost per token at full load. Real traffic is rarely at full load; the break-even section covers average load.
- One workload per run; a mixed workload needs a weighted objective.
- Quality verdicts are per model variant, not per GPU (assumes the same kernels give the same outputs, which vLLM batching does not guarantee exactly).
- Pruning trusts the roofline to be optimistic. If calibration ever makes it pessimistic for a config, pruning could drop a feasible one. Pruning uses the uncalibrated floor for this reason.

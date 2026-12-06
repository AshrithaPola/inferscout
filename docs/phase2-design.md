# Phase 2 design: quality eval

**Goal:** give every quantization setting a quality score on a real task, and reject settings that lose too much accuracy compared with the fp16 baseline. The Phase 4 recommender uses the verdict as a hard constraint.

**Status (2026-12-05):** code and CPU tests done (built ahead with the owner's approval); no GPU run yet. Code: [`inferscout/quality/`](../inferscout/quality/). Tests: [`tests/test_quality.py`](../tests/test_quality.py) (all model outputs in the tests are synthetic).

## Task and data

- **GSM8K** grade-school math word problems, 200 questions randomly sampled from the test split: [`data/quality/gsm8k_test_sample200.jsonl`](../data/quality/gsm8k_test_sample200.jsonl), source and license in [`data/quality/README.md`](../data/quality/README.md).
- Each answer is a single number, so scoring is exact match on the final number: no judge model, no API.
- Multi-step arithmetic is sensitive to small numeric errors, which is the kind of damage aggressive quantization can do.
- To use your own task: write a JSONL file in the same format (`id`, `question`, `answer`, `source`) and pass `--data`. Scoring assumes numeric answers; other answer types need a new scorer.

## How a run works

1. Each question is wrapped in a fixed zero-shot prompt that asks for a final line `Answer: <number>` ([`data.py`](../inferscout/quality/data.py)).
2. The Phase 1 harness client sends it to `/v1/chat/completions` (the server applies the model's chat template), with temperature 0 and `max_tokens` 512, at concurrency 8 by default. Same client, same error handling: a failed request is recorded, not raised.
3. [`scoring.py`](../inferscout/quality/scoring.py) extracts the final number: the last `Answer: N`, else `#### N`, else `\boxed{N}`, else the last number in the text. Numbers are compared as decimals after removing `,`, `$` and `%`, so `$1,250.00` matches `1250`.
4. Accuracy is computed over answered questions with a 95% Wilson interval. Failed requests are counted separately, not scored as wrong, so a server problem can't look like a quality loss.

## Comparing against the baseline: why paired

All settings answer the same 200 questions. [`compare.py`](../inferscout/quality/compare.py) counts:

| | candidate right | candidate wrong |
|---|---|---|
| **baseline right** | both | b (lost by quantizing) |
| **baseline wrong** | c (gained) | |

- Accuracy drop = (b − c) / n, in percentage points.
- A 95% interval for the drop (normal approximation for paired proportions), and McNemar's exact test p-value on b and c.
- Example: baseline 50%, candidate 46%, all 8 changes are "lost" (b = 8, c = 0). The two separate accuracy intervals (±7 points each) overlap, but the paired drop is 4.0 points with a 95% interval of 1.3–6.7 and p = 0.0078. That's a real drop. (This exact case is a unit test.)

**Gate:** pass if drop ≤ `--max-drop` (default 3 points). The verdict also says whether the data is conclusive: plain `pass`/`fail` when the whole interval is on one side of the threshold, `pass (inconclusive)`/`fail (inconclusive)` otherwise. With 200 questions, inconclusive verdicts will be common; that is the honest result, and the fix is more questions, not a looser reading.

## Commands (for a GPU session)

```bash
# with a vLLM server running the fp16 model:
python -m inferscout.quality.runner --model Qwen/Qwen2.5-0.5B-Instruct --label fp16 --out experiments/phase2/results/qwen2.5-0.5b_fp16_t4
# restart the server with the quantized model, then:
python -m inferscout.quality.runner --model Qwen/Qwen2.5-0.5B-Instruct-AWQ --label awq --out experiments/phase2/results/qwen2.5-0.5b_awq_t4
python -m inferscout.quality.compare experiments/phase2/results/qwen2.5-0.5b_fp16_t4 experiments/phase2/results/qwen2.5-0.5b_awq_t4 --max-drop 3
```

Output files: `items.jsonl` (per question: gold, extracted answer, correct, error, full text) and `summary.json` (accuracy, interval, counts, prompt template, timestamp).

Expected time on a T4 for 200 questions at up to 512 output tokens: a few minutes per setting for a 0.5B model (not measured yet).

## Known limits

- One task. GSM8K measures arithmetic reasoning; a quantization setting can pass here and still hurt, e.g., long-context retrieval.
- Greedy decoding (temperature 0) gives one answer per question. vLLM batching can make greedy outputs differ slightly between runs; rerunning the baseline twice measures that run-to-run noise and is a cheap first check.
- The answer extractor can misread unusual output. `num_no_answer_found` in the summary and the saved full text make that visible.

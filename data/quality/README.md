# Quality eval data

| File | What | Source | License |
|---|---|---|---|
| `gsm8k_test_sample200.jsonl` | 200 grade-school math word problems; `answer` is the final number only | Random sample (Python `random.Random(0).sample`, 200 of 1319) of the GSM8K **test** split, from `https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl`, downloaded 2026-12-05. The line number in the original file is in `id` (`gsm8k-test-<index>`, 0-based). | MIT, Copyright (c) 2021 OpenAI |

Why GSM8K: the answer is a single number, so scoring is exact-match with no judge model, and quantization damage to multi-step reasoning shows up as wrong final numbers. Qwen2.5-0.5B-Instruct is weak at it, which leaves room to see accuracy drop.

Sample size caveat: with 200 items, a 95% confidence interval on accuracy is roughly ±7 percentage points at 50% accuracy. Differences between quantization settings smaller than that need the paired comparison in `inferscout/quality/compare.py`, not two separate accuracy numbers.

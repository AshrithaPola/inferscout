# Phase 5 runbook: L4 validation and write-up

**Status (2026-12-05):** prepared, not run. The code it uses is built and CPU-tested ([`inferscout/report/`](../inferscout/report/), plus Phases 0–4). Nothing in this runbook has been executed on an L4.

## Cost: needs your explicit OK before renting anything

This is the project's only planned paid step. CLAUDE.md caps the whole project at $30, with ~$20 reserved for this.

- **Estimated GPU time:** ~3 hours of L4 (plan below: ~2.5 h of work plus slack).
- **Estimated price:** on-demand L4 instances at GPU clouds have been roughly **$0.40–$1.00 per hour**. This range is from Claude's general knowledge, **not checked against any provider today**. Look up the current price on the provider's pricing page before renting.
- **Estimated cost:** 3 h × $0.40–$1.00 = **~$1.20–$3.00**, well inside the $20 reserve. Even at 3× the high estimate it stays under $10.
- **Biggest real risk: paying for an idle instance.** Set a timer, and stop the instance as soon as the results are downloaded.
- Log the session in the README budget tracker (date / provider / GPU / hours / cost).

## Before renting (free, on Colab T4)

1. PRs merged; T4 Phase 0 complete, including the step 5 rerun; Phase 1, 2 and 4 work on T4 data.
2. Quality (Phase 2) runs on the free T4, not the L4. The same model weights give essentially the same answers on either GPU, so paying to rerun GSM8K on the L4 adds little.
3. Decide which model variants to benchmark on the L4: the T4 recommendation plus the top 2–3 alternatives from its search log.
4. Write predictions for the L4 **from the L4 spec** (`--gpu l4` uses spec values until an L4 fingerprint exists), e.g. `python -m inferscout.predictor.cli --model Qwen2.5-0.5B-Instruct-AWQ --gpu l4 --prompt 160 --output 192 -c 1 4 16 64`. Save the output in the learning log. These predictions, made before the run, are what Phase 5 validates.

## On the L4 (~2.5 h)

| Step | Time | Commands | Output |
|---|---|---|---|
| Setup | 10 min | `git clone https://github.com/AshrithaPola/inferscout.git && cd inferscout && pip install -r requirements-gpu.txt` | |
| Fingerprint | 15 min | `python experiments/phase0/02_device_info.py`, `03_bandwidth.py`, `04_matmul.py`, `05_memory.py` (each a fresh process) | `experiments/phase0/results/*_nvidia_l4.json` |
| Serving sweeps | 90 min | for each chosen variant: `vllm serve <model> --dtype half --max-model-len 2048 --gpu-memory-utilization 0.85`, then `python -m inferscout.harness.run --workload chat` / `rag` / `batch` with `--label <variant> --out experiments/phase1/results/<variant>_l4` | `summary.jsonl`, `requests.jsonl` |
| Slack | 20 min | reruns of anything that failed | |
| Download + stop | 5 min | zip `experiments/` and download, **then stop the instance** | |

Notes:
- **Use fp16 on the L4 too**, even though it supports bf16, so the T4 and L4 results compare the same arithmetic.
- The Phase 0 scripts look up the spec by GPU name (`inferscout/fingerprint/specs.py`), so they run unchanged on the L4. `04_matmul.py` takes the clock that the spec assumes from `nvidia-smi --query-gpu=clocks.max.sm`.
- The L4 is also a ~72 W card. Phase 0 found that the T4's 70 W cap cut sustained fp16 to ~32% of spec. Check the L4's sustained-vs-burst gap the same way before trusting any L4 prediction.

## After the run (free, on your machine)

1. **Prediction error on the L4, before and after fingerprinting:**
   - spec-based: `python -m inferscout.predictor.error experiments/phase1/results/<variant>_l4/summary.jsonl --model <variant> --gpu l4-spec`
   - fingerprint-based: same with `--gpu l4` (it now picks up `fingerprint_nvidia_l4.json`)
   - The difference between the two is the value of measuring instead of trusting the spec sheet. It's a headline result for the write-up.
2. **Recommender validation:** rerun the recommender with a `results` evaluator over the T4 and L4 summary files. Check (a) whether the config it recommended from T4 data + L4 spec is still the best once L4 is measured, and (b) the cost per 1M tokens and break-even with **real prices you looked up**, recorded with date and URL in a price JSON.
3. **Write-up draft:**

   ```bash
   python -m inferscout.report.writeup --out docs/writeup-draft.md \
     --fingerprint experiments/phase0/results/fingerprint_tesla_t4.json \
     --fingerprint experiments/phase0/results/fingerprint_nvidia_l4.json \
     --serving t4=experiments/phase1/results/<variant>_t4/summary.jsonl \
     --serving l4=experiments/phase1/results/<variant>_l4/summary.jsonl \
     --quality experiments/phase2/<variant>_compare.json \
     --recommendation recommendation.md --prices data/pricing/<your_real_prices>.json
   ```

   The draft marks every missing piece as "Not measured yet", and puts a SYNTHETIC warning at the top if any input is synthetic. "Lessons learned" is left for you to write.

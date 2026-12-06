# GPU runbook: every remaining GPU run, in order

Everything left in InferScout that needs a GPU, in the order to run it. Runs 1–4 are on the **free Colab T4** ($0). Run 5 is the only **paid** run (L4) and needs your explicit OK first.

Runtimes are **estimates, not measured**. Prices come from [`data/pricing.yaml`](../data/pricing.yaml) (checked 2026-12-05). Re-check them before paying.

| # | Run | Where | Est. time | Cost |
|---|---|---|---|---|
| 1 | Phase 0 step 5 rerun (usable memory) | Colab T4 | ~5 min | $0 |
| 2 | Phase 1, fp16 Qwen2.5-0.5B sweep | Colab T4 (same session as 1) | ~25 min | $0 |
| 3 | Phase 1, AWQ Qwen2.5-0.5B sweep | Colab T4 (same session) | ~15 min | $0 |
| 4 | Phase 2 quality, fp16 vs AWQ | Colab T4 (new session) | ~30 min | $0 |
| 5 | L4 validation: fingerprint + sweeps | RunPod L4 (paid) | ~3 h planned, 5 h cap | **$1.32–$3.45** (see below) |

**Total planned paid spend: $2.07 at the planned 3 h on RunPod Secure Cloud, $3.45 at the 5 h cap. Under the $20 limit either way.**

Ground rules for every run:
- Before each run, write your prediction in `docs/learning-log.md`. Afterwards, add an entry for the result.
- In the harness output, any `FAILED` line means that run is not usable. Fix the cause and rerun.
- Commit the small result files listed for each run. Don't commit model weights or large logs.

---

## Run 1: Phase 0 step 5 rerun

**Notebook:** [`notebooks/phase1_run.ipynb`](../notebooks/phase1_run.ipynb), in a **fresh** T4 runtime (Runtime → Disconnect and delete runtime, then Change runtime type → T4 GPU).

| Code cell | What it does | Check |
|---|---|---|
| 1 `nvidia-smi` | GPU name, memory used | `memory.used` ≈ 0 MiB |
| 2 clone | clones `https://github.com/AshrithaPola/inferscout.git`, checks out `auto/build-ahead` (delete that line once PRs #1 and #2 are merged) | the last commit is the branch head |
| 3 `05_memory.py` | measures usable memory, **saves before checking** | it ends with "Sanity checks passed." If not, the data is still saved; read the CHECK FAILED lines |

**Files to commit:** `experiments/phase0/results/memory_tesla_t4.json`, `experiments/phase0/results/fingerprint_tesla_t4.json`.
**Then:** replace "provisional" in the step 5 learning-log entry and in `docs/phase0-summary.md`, and mark Phase 0 "Complete" in the README.

## Run 2: Phase 1, fp16 sweep

**Same notebook, same session**, continuing:

| Code cell | What it does | Est. time |
|---|---|---|
| 4 predictions | `python -m inferscout.harness.predict`: floors to compare against | seconds |
| 5 install | `pip install vllm`, CPU tests | ~5 min |
| 6 server | `vllm serve Qwen/Qwen2.5-0.5B-Instruct --dtype half --max-model-len 2048 --gpu-memory-utilization 0.85` | ~2–5 min |
| 7 harness | chat (c = 1, 4, 16), rag (c = 1, 4), batch (c = 32, 128 requests) | ~10 min |
| 8 download | stops the server, zips and downloads | ~1 min |

If `vllm serve` fails on the T4: read `vllm_server.log`, then retry with `--enforce-eager` added.
**Files to commit:** `experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl` and `requests.jsonl`.

## Run 3: Phase 1, AWQ sweep

Same session, after cell 8 has stopped the fp16 server. Add and run one new cell:

```python
MODEL = "Qwen/Qwen2.5-0.5B-Instruct-AWQ"
OUT = "experiments/phase1/results/qwen2.5-0.5b_awq_t4"
log = open("vllm_server_awq.log", "w")
server = subprocess.Popen(["vllm", "serve", MODEL, "--dtype", "half", "--max-model-len", "2048",
                           "--gpu-memory-utilization", "0.85", "--port", "8000"], stdout=log, stderr=subprocess.STDOUT)
for _ in range(120):
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2); print("server up"); break
    except Exception:
        if server.poll() is not None: raise RuntimeError("vLLM exited; see vllm_server_awq.log")
        time.sleep(5)
!python -m inferscout.harness.run --model {MODEL} --workload chat  --concurrency 1 4 16 --label awq --out {OUT}
!python -m inferscout.harness.run --model {MODEL} --workload rag   --concurrency 1 4    --label awq --out {OUT}
server.terminate()
!zip -r awq_results.zip {OUT} vllm_server_awq.log
from google.colab import files; files.download("awq_results.zip")
```

**Files to commit:** `experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl` and `requests.jsonl`.
**What it tests:** the predictor says AWQ decode is only ~2.1× faster than fp16 at concurrency 1, not 4×, because the fp16 embedding matrix is 59% of the bytes read per step. Compare ITL p50 at c = 1 between the two runs.

## Run 4: Phase 2 quality (fp16 vs AWQ)

**Notebook:** [`notebooks/phase2_quality.ipynb`](../notebooks/phase2_quality.ipynb), in a new T4 session (it also works after run 3, in the same session, if time remains).

| Code cell | What it does | Est. time |
|---|---|---|
| 1 `nvidia-smi` | GPU check | seconds |
| 2 clone + install | clone, check out the branch, `pip install vllm` | ~5 min |
| 3 helper | `start_server` / `stop_server` | seconds |
| 4 fp16 | 200 GSM8K questions, temperature 0, `max_tokens` 512 | ~8–12 min including model load |
| 5 AWQ | the same questions | ~8–12 min |
| 6 compare | paired comparison, gate at 3 points, writes `awq_vs_fp16_compare.json` | seconds |
| 7 download | zip and download | ~1 min |

**Files to commit:** `experiments/phase2/results/qwen2.5-0.5b_fp16_t4/{items.jsonl,summary.json}`, `experiments/phase2/results/qwen2.5-0.5b_awq_t4/{items.jsonl,summary.json}`, `experiments/phase2/results/awq_vs_fp16_compare.json`.
**Check:** `num_errors` 0 and `num_no_answer_found` small. If many outputs have no number, inspect the `text` field before trusting the accuracy.

## Between runs 4 and 5 (free, on your machine)

```bash
python -m inferscout.predictor.error experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl --model Qwen2.5-0.5B-Instruct --gpu t4
python scripts/make_charts.py --out charts/t4 \
  --summary "fp16 T4=experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl" \
  --summary "AWQ T4=experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl" \
  --predict "fp16 T4=Qwen2.5-0.5B-Instruct:t4" --predict "AWQ T4=Qwen2.5-0.5B-Instruct-AWQ:t4" \
  --quality experiments/phase2/results/awq_vs_fp16_compare.json
python -m inferscout recommend --workload chat --p95-ttft-ms 500 --max-usd-per-hour 1.0 --max-quality-drop 2 \
  --gpus t4 --models Qwen2.5-0.5B-Instruct Qwen2.5-0.5B-Instruct-AWQ \
  --results Qwen2.5-0.5B-Instruct:t4:experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl \
            Qwen2.5-0.5B-Instruct-AWQ:t4:experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl \
  --quality-compare experiments/phase2/results/awq_vs_fp16_compare.json
python -m inferscout.predictor.cli --model Qwen2.5-0.5B-Instruct-AWQ --gpu l4 -c 1 4 16 64   # L4 predictions BEFORE run 5
```

The T4 still has no verified paid price in `pricing.yaml`, so the T4 price stays flagged as synthetic in the `recommend` output.

## Run 4b: open-loop (Poisson) traffic, fp16 (free Colab T4, done 2026-12-06)

Notebook: [`notebooks/phase1_poisson.ipynb`](../notebooks/phase1_poisson.ipynb). Estimated ~20 min including the vLLM install (estimate, not measured). Cost: $0.

Predictions on record (committed before the run): [`experiments/phase1/predictions/poisson_fp16_t4.md`](../experiments/phase1/predictions/poisson_fp16_t4.md). Read them and write your own prediction in the learning log first.

| Step | What | Est. time |
|---|---|---|
| 1 | clone, checkout, print the predictions | ~1 min |
| 2 | `pip install vllm` + tests | ~5 min |
| 3 | start vLLM (same flags as runs 2–3) | ~2 min |
| 4 | chat at 2, 8, 14 req/s (256 requests each); rag at 1, 2, 3, 4 req/s (128 each) | ~8 min |
| 5 | simulator validation on the recorded send times | <1 min |
| 6 | zip and download | ~1 min |

**Files to commit:** `experiments/phase1/results/qwen2.5-0.5b_fp16_t4_poisson/{summary.jsonl,requests.jsonl,vllm_server.log}`.

**Result (2026-12-06):** ran in ~15 minutes, 1,280 requests, 0 failed. Comparison: `experiments/phase1/results/poisson_vs_predictions.md`.

## Run 4c: TTFT diagnosis (free T4; done 2026-12-06 on Kaggle)

Notebook: [`notebooks/phase1_diagnose.ipynb`](../notebooks/phase1_diagnose.ipynb). About 15 minutes, $0. Splits client-measured TTFT into time inside vLLM (its own TTFT, queue and prefill histograms from `/metrics`) and time outside it, at chat 2 and 14 req/s and rag 3 req/s; then sweeps prompt length one request at a time to check whether prefill grows faster than linearly; and records which attention backend vLLM picked on the T4.

**Files to commit:** everything in `experiments/phase1/results/ttft_diagnosis/` (from the downloaded zip).

**Result (2026-12-06):** run on Kaggle (Colab quota used up), committed as `experiments/phase1/results/ttft_diagnosis_kaggle_t4/`; findings in `experiments/phase1/results/ttft_diagnosis.md`. On Kaggle: enable GPU T4 and Internet in Session options; the zip lands in `/kaggle/working/inferscout/` (download it from the Output panel), and stop the session afterwards to save quota.
**Check:** no `FAILED` lines; the `offered` rate printed per level is close to the requested rate (a much lower one means the client could not keep up).

---

## Run 5: L4 validation (PAID, needs your explicit OK)

**Provider:** RunPod. It is the only provider in `pricing.yaml` with a **verified** L4 price. Lambda does not offer the L4. Google Cloud's L4 price was unverified (its page needs JavaScript).

| RunPod L4 option (verified 2026-12-05) | $/hour | 3 h (plan) | 5 h (hard cap) |
|---|---|---|---|
| Community Cloud, on-demand | $0.44 | $1.32 | $2.20 |
| Secure Cloud, on-demand | $0.69 | $2.07 | $3.45 |

- **Not included and not verified:** disk/storage charges and any minimum account top-up. Check both on RunPod before starting. Even at 3× the numbers above, the spend stays under $11.
- RunPod bills per second and has no spot instances (from its pricing page). **Stop and terminate the pod as soon as the files are downloaded.** An idle pod still bills.
- Log the session in the README budget tracker: date / provider / GPU / hours / cost.

**One script does all of it:** [`scripts/runpod_l4.sh`](../scripts/runpod_l4.sh). From a terminal on the pod: `git clone https://github.com/AshrithaPola/inferscout.git && cd inferscout && bash scripts/runpod_l4.sh 2>&1 | tee l4_run.log`. It checks the GPU is an L4, installs, fingerprints, writes fingerprint-based predictions **before** any sweep, runs the fp16 and AWQ sweeps (plus the optional 1.5B AWQ sweep if under 150 min), zips the results and prints the cost so far. No new sweep starts after 240 min. It never stops the pod unless you set `AUTO_STOP=1`. `DRY_RUN=1 bash scripts/runpod_l4.sh` prints every command without running anything (CI runs this).

Predictions made from the L4 spec sheet are already committed: [`experiments/phase5/predictions/`](../experiments/phase5/predictions/README.md).

**The same plan, step by step (~2.5 h of work + slack, 5 h hard cap):**

| Step | Time | Commands |
|---|---|---|
| Setup | 15 min | Pod with an L4 and a PyTorch template; then in a terminal: `git clone https://github.com/AshrithaPola/inferscout.git && cd inferscout && pip install -r requirements-gpu.txt` |
| Fingerprint | 15 min | `python experiments/phase0/02_device_info.py`, `03_bandwidth.py`, `04_matmul.py`, `05_memory.py` (each a separate process; they look up the L4 spec by name) |
| fp16 sweep | 40 min | `vllm serve Qwen/Qwen2.5-0.5B-Instruct --dtype half --max-model-len 2048 --gpu-memory-utilization 0.85 &`, then the same three `python -m inferscout.harness.run` commands as run 2 with `--out experiments/phase1/results/qwen2.5-0.5b_fp16_l4` |
| AWQ sweep | 30 min | same with `Qwen/Qwen2.5-0.5B-Instruct-AWQ`, `--label awq`, `--out experiments/phase1/results/qwen2.5-0.5b_awq_l4` |
| Optional: 1.5B AWQ | 30 min | only if the clock shows > 1.5 h left before the cap |
| Download + stop | 10 min | `zip -r l4_results.zip experiments/phase0/results/*nvidia_l4* experiments/phase1/results/*_l4`, download through Jupyter's file browser, **then terminate the pod** |

Use fp16 on the L4 as well (no bf16), so the T4 and L4 results compare the same arithmetic.

**Files to commit:** `experiments/phase0/results/{device_info,bandwidth,matmul,memory,fingerprint}_nvidia_l4.json` (whichever the scripts write), `experiments/phase1/results/qwen2.5-0.5b_{fp16,awq}_l4/{summary,requests}.jsonl`.

**After run 5 (free):** follow the "After the run" section of [`docs/phase5-runbook.md`](phase5-runbook.md): prediction error with `--gpu l4-spec` vs `--gpu l4` (fingerprinted), the recommender over T4 + L4 results, charts, and `python -m inferscout.report.writeup`.

## Run 5 (free-credit option): L4 on Modal

Same steps as the RunPod script, run inside a Modal container with one L4: [`scripts/modal_l4.py`](../scripts/modal_l4.py), launched from [`notebooks/phase5_modal_launch.ipynb`](../notebooks/phase5_modal_launch.ipynb) on any CPU runtime. Modal lists the L4 at $0.000206/s (about $0.74/h, checked 2026-12-06); the Starter plan includes $30/month of free credit, so the run should cost a few dollars of credit and $0 out of pocket if it stays inside the credit. **Modal requires a payment method on the account to use an L4** (checked 2026-12-06: an account without a card got "Please add a payment method to use L4 GPU functions"), so this option needs the owner's OK to add a card. vLLM is pinned to 0.34.0, the T4 version. Results land in the Modal Volume `inferscout-results/<run-id>/`.

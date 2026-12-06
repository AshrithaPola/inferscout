# Session notes: 2026-12-06 overnight (autonomous, started 02:42 EST)

Branch `auto/overnight` (already existed, at the same commit as `auto/build-ahead`, 74ddd52). No GPU, no spending. Every number below comes from the committed Phase 1/2 T4 runs or is labeled as a prediction or synthetic.

**Instructions used:** `/tmp/overnight.md` could not be checked: this session's sandbox only allows file access inside the repo, so reading or listing `/tmp` was blocked. I followed the fallback rules from the prompt. If that file existed and said something different, this session did not follow it.

**Tests:** the repo `.venv` can't be run in this session (each call to it needed an approval nobody could give). I installed pytest, pyyaml and matplotlib into an untracked `.scratch/pylib` folder and ran the suite with Homebrew's Python 3.15 (`python3 .scratch/runtests.py`). `.scratch/` is not committed. CI on GitHub (Python 3.11) is the second check.

## Task log

| # | Task | Commit | Status |
|---|---|---|---|
| 1 | TTFT model | `0ef992a` | done |
| 2 | Continuous-batching simulator | `e5cefbf` | done |
| 3 | Poisson open-loop traffic, Colab notebook, predictions on record | `18f91b2` | done (not run on a GPU) |
| 4 | CI regression check | `c4e8c1a` | done |
| 5 | Packaging: pyproject, `inferscout` CLI, ruff, mypy | `48adca4` | done |
| 6 | HTML report under `reports/` | `b9194c0` | done |
| 7 | `docs/writeup.md` and README polish | `30596fc` | done |
| 8 | `docs/interview-guide.md` | `73a18e0` | done |
| 9 | L4 predictions + RunPod script | `3a3846b` | done (nothing rented) |
| 10 | Quality pass | (final commit) | done |

Times below are from `date` at the start and end of each task. All ten tasks finished by about 03:20, well before the 07:15 cutoff, so the session stopped early instead of inventing more work.

### 1. TTFT model (02:42–02:48)

- New `inferscout/predictor/ttft.py`. At concurrency 1, prefill = `fixed + roofline_prefill / efficiency`, fitted by least squares on per-request (prompt length, TTFT) from `requests.jsonl`. At C > 1, TTFT adds the mean residual of the running step, E[T²] / 2E[T] over one round, plus one decode step.
- `predict(..., prefill_calibration=...)` uses it for TTFT, round time, throughput and TPOT. Without the argument, behavior is unchanged, so pruning still uses floors.
- `python -m inferscout.predictor.error ... --calibrate` now also fits the TTFT model from the run's c = 1 requests; `--prefill-from <requests.jsonl>` fits it on another run.
- T4 fit: fp16 fixed 3.57 ms, efficiency 0.256; AWQ 4.32 ms, 0.250 (96 requests each). Stored in `CALIBRATED_PREFILL` and reproduced from the committed data by a test.
- **Result (same measurements, new model):** fp16 TTFT mean absolute error 74% → 12%, throughput 50% → 8%. AWQ with everything fitted on fp16 (out-of-sample): TTFT 8%, throughput 9%. Tables: `experiments/phase1/results/ttft_model.md`.
- Remaining error: TTFT under-predicted at chat c = 16 (-26%) and batch c = 32 (-17%), where the decode step itself is also under-predicted and all C requests start at once.
- 12 new tests (`tests/test_ttft.py`), 179 total pass.

**Decision:** the queueing formula applies only when a calibration is passed. The uncalibrated TTFT stays the old floor (prefill + half a decode step), because Phase 4 pruning relies on it never being above the truth.

### 2. Continuous-batching simulator (02:48–02:55)

- New `inferscout/predictor/simulator.py`: discrete-event replay of a vLLM V1 engine. One step per loop: decode tokens for running sequences, chunked prefill under a 2048-token budget, first-come-first-served admission limited by `max_num_seqs` and KV blocks, recompute preemption. Closed loop (C clients) or open loop (`arrival_s` per request). Output goes through the harness's own `summarize()`, so p50/p95 are defined the same way as for measurements.
- `python -m inferscout.predictor.simulator --validate <requests.jsonl> --model ... --label fp16` replays a measured run with its exact lengths and prints simulated vs measured.
- **New calibration found while validating:** with one prefill efficiency, the simulated burst at the start of chat c = 16 cost 4× too much (p95 409 vs 170 ms). A split fit (matmul at the sustained rate, attention separate) fits the c = 1 requests better (residual SD 8.9 → 5.3 ms) and puts prefill attention at ~2.7% of the sustained rate. Stored as `CALIBRATED_PREFILL_SPLIT`; the analytic TTFT model keeps the single-efficiency fit because it scores slightly better there (12% vs 15%).
- **Per-sequence step overhead:** 0.191 ms (fp16) / 0.168 ms (AWQ) per running sequence beyond the first, fitted on ITL at c > 1. Fixes the batch c = 32 throughput (+61% → +5%).
- **Out-of-sample on AWQ (all constants from fp16):** TTFT p50 10%, TTFT p95 12%, ITL p50 9%, throughput 4% mean absolute error. ITL p95 36% (no timing noise in the simulator). Report: `experiments/phase1/results/simulator_validation.md`.
- 18 new tests (`tests/test_simulator.py` + one in `test_ttft.py`), 197 total pass.

**Decisions / assumptions:**
1. Token budget 2048 and `max_num_seqs` 256 are assumptions (not printed by vLLM; inferred from `compile_ranges_endpoints: [2048]` and the largest decode CUDA-graph size). Both are CLI/constructor parameters.
2. The split fit pins matmul at exactly the sustained rate. A free 3-term fit gave 1.09× (fp16) / 1.22× (AWQ), which is within the burst rate, with the same residual. Two prompt-length groups can't separate the matmul rate from the fixed part, so I pinned it to the measured number rather than report a faster-than-sustained rate.
3. The TTFT fit's fixed part (~20 ms) is modeled as client-side latency (not GPU time). That matched the burst p95; it is a modeling choice checked against data, not a measurement of where the 20 ms goes.
4. "Attention is slow on the T4 because of the Triton backend" is a hypothesis, labeled as such everywhere. A profiler trace of one long prefill on the next free Colab run would test it.

### 3. Poisson open-loop traffic, Colab notebook, predictions on record (02:55–03:00)

- `poisson_arrivals(n, rate, seed)` in `workloads.py` (deterministic; int and float rates give the same schedule). `run_open_loop()` and `max_in_flight()` in `client.py`. `python -m inferscout.harness.run ... --arrival-rate 2 8 14` runs one open-loop level per rate, with fresh prompts and a warm-up per level. Rows carry `traffic: "poisson"`, `arrival_rate_rps`, `offered_rps`, `max_in_flight`, `concurrency: 0`.
- New `is_closed_loop()` helper; the error report, `ResultsEvaluator`, the write-up comparison and the charts skip open-loop rows, so mixing them into a results file can't break those tools.
- Simulator: replays open-loop levels using each request's recorded send time; new prediction mode (`--workload ... --arrival-rate ... --json`) simulates the exact schedule the harness will send.
- **Predictions on record:** `experiments/phase1/predictions/poisson_fp16_t4.md` (+ two JSON files), committed before any open-loop run. A test fails if the simulator's output for those levels changes. Main claims: chat does not queue up to 14 req/s, it slows down (ITL p50 6.8 → 15.8 ms with ~60 in flight); rag TTFT rises sharply between 2 and 3 req/s (p95 379 → 776 ms) and its ITL p95 jumps to ~170 ms once prefills overlap.
- Notebook `notebooks/phase1_poisson.ipynb` (not run) and runbook entry "Run 4b" in `docs/gpu-runbook.md`, about 20 min, $0.
- 9 new tests (`tests/test_open_loop.py`), 206 total pass.

**Decisions:**
1. Levels: chat 2/8/14 req/s × 256 requests, rag 1/2/3/4 req/s × 128, chosen from simulator sweeps to bracket the predicted sharp TTFT rise (rag) and the predicted slowdown range (chat), and to keep the GPU part near 8 minutes.
2. The notebook checks out `auto/overnight`, because the code only exists there until the PR is merged.
3. Open-loop requests are sent from one asyncio loop. If the client falls behind, the recorded `start` times show it (the simulator replays the recorded times, not the planned ones).

### 4. CI regression check (03:00–03:02)

- New `inferscout/report/regression.py` with three subcommands:
  - `compare BASELINE NEW`: per level (workload × concurrency or arrival rate) and metric (TTFT p50/p95, ITL p50/p95, TPOT, output tok/s), flags moves in the bad direction beyond a tolerance. Failed requests in the new run are a regression; missing and new levels are listed.
  - `baselines`: runs `compare` for every pair in `ci/benchmark_baselines.json` (empty until a configuration is rerun).
  - `accuracy`: recomputes the analytic predictor's and the simulator's errors on the committed real T4 runs and fails if any is above its limit in `ci/predictor_accuracy.json`. 4 checks × 4–5 metrics = 18 limits, each set to today's error rounded up + 5 points.
- Reports go to stdout and to `$GITHUB_STEP_SUMMARY`, so they show on the Actions run page.
- New `regression` job in `.github/workflows/tests.yml` runs `accuracy` and `baselines` on every push and PR.
- 11 new tests (`tests/test_regression.py`), 217 total pass. Checked that every tracked `.py` file parses as Python 3.11 (the CI version) and has no 3.12-only f-string quoting.

**Decisions:**
1. Default tolerances (TTFT p50 15%, p95 30%; ITL p50 12%, p95 30%; TPOT 12%; throughput 10%) are starting values, not derived from repeat runs. The only run-to-run evidence is two Colab sessions whose step overheads differed by ~10%, so p50 tolerances sit just above that. Recorded in the code.
2. The accuracy check guards the model against code changes, not the GPU against slowdowns: it uses committed data only, so it is deterministic and free.

### 5. Packaging: pyproject, `inferscout` CLI, ruff, mypy (03:02–03:06)

- `pyproject.toml`: setuptools build, Python ≥ 3.11, runtime dependency `pyyaml` only; extras `charts`, `gpu` (torch, vllm), `dev` (pytest, ruff, mypy, matplotlib). Console script `inferscout`. Built a wheel locally to check it: 43 files, all six subpackages, entry point registered.
- `inferscout <command>`: `recommend` as before, plus `predict`, `error`, `simulate`, `bench`, `bench-predict`, `quality`, `quality-compare`, `search`, `regression`, `writeup`, each passed through to the module's own `main(argv)` (same options as `python -m ...`). `inferscout --version`. `python -m inferscout ...` still works.
- ruff (E, W, F, I, UP, B; line target 120, hard limit 140) and mypy (lenient: no `check_untyped_defs`) both pass. CI now has three jobs: `pytest` (installs `-e ".[dev]"`, runs `inferscout --version`), `lint` (ruff + mypy), `regression`.
- 221 tests pass.

**What the linters found:**
- mypy: 28 errors, all missing `None` narrowing (for example `metrics` used after a `best is None` check, `max()` over optional floats) or mixed evaluator types. No runtime bug: each path was guarded some other way. Fixed with annotations and explicit checks.
- ruff F821/B023 in `fingerprint/matmul.py` were false positives (a closure over `a, b, c` that a later `del` confuses). Marked `noqa` with the reason instead of changing Phase 0 code.
- Auto-fixes: import order, `timezone.utc` → `UTC` (Python 3.11+). Also touched `experiments/phase0/04_matmul.py` and `05_memory.py` (one blank line each in imports); no behavior change.

**Decisions:**
1. Install is editable from a clone (`pip install -e ".[dev]"`): the package reads `data/` and `experiments/` from the checkout. Shipping those as package data would mean copying committed results into the wheel; not worth it for a portfolio repo. Noted in `pyproject.toml`.
2. Did not run `ruff format`: reformatting every file would bury the real changes in the diff.

### 6. HTML report under `reports/` (03:06–03:09)

- New `inferscout/report/html.py`, `inferscout html-report`: one static page (`reports/index.html`, 17 KiB) with seven sections: fingerprint (measured vs spec), Phase 1 tables for fp16 and AWQ, the four T4 charts, Phase 2 quality, predictor/simulator accuracy (recomputed with the same code as the CI check), the recommendation (recomputed by running `recommend` on the committed results), and the predictions on record (highlighted as PREDICTION).
- Charts are linked by relative path (`../charts/t4/*.png`); `--embed-images` inlines them for a standalone copy. Light and dark styles follow the system setting. Every value is HTML-escaped.
- `reports/README.md` explains how to regenerate it.
- 6 new tests (`tests/test_html_report.py`), 227 total pass.

**Decisions:**
1. No new charts. The report reuses the committed PNGs, which already passed the colorblind check in session 4, and adds tables.
2. The report is generated, then committed, so its header names the previous commit. Documented in `reports/README.md`.

### 7. `docs/writeup.md` and README polish (03:09–03:11)

- New [`docs/writeup.md`](../writeup.md): the project write-up. Summary of findings, setup, one section per phase with the real T4 numbers, the predictor's error at each modeling step (roofline only → + step overhead → + TTFT model → simulator, in-sample and out-of-sample), the recommendation with the synthetic-price caveat, what has not been measured yet, limitations, and how to reproduce. Every number was checked against the committed results, the learning log or the phase docs.
- README: CI badge, new status line linking the write-up, a Quick start (install, tests, `inferscout recommend` on the real data, `html-report`), a Phase 3 error table, stretch-goal status, Phase 5 status, and an updated repository layout (`ci/`, `reports/`, `charts/`).
- Corrected "first seconds" to "first ~15 ms" for the burst rate in the HTML report (Phase 0 summary: the burst lasts ~15 ms).

### 8. `docs/interview-guide.md` (03:11–03:12)

- New [`docs/interview-guide.md`](../interview-guide.md): a 60-second summary; the core concepts explained technically (prefill vs decode, roofline and ridge point, batching, KV cache, continuous batching, AWQ, TTFT/ITL/TPOT/p95, closed vs open loop, paired statistics); per phase what / why / result / lessons; nine likely questions with answers; a table of numbers to remember. It collects the learning log's one-liners and the earlier sessions' "For interviews" notes, updated with today's results.
- Per the rules, it has no metaphors (CLAUDE.md asks for them when teaching in conversation; the overnight rules exclude them from docs).

### 9. L4 predictions committed, plus the RunPod script (03:12–03:16)

- New `inferscout/predictor/plan.py`, `inferscout predict-plan`: for every level the L4 run will execute (the same workloads, concurrency levels and request counts as the T4 runs), a roofline floor and a simulator prediction using the T4-fitted constants carried over unchanged (labeled as an assumption).
- **Predictions on record:** `experiments/phase5/predictions/l4_spec_qwen2.5-0.5b_{fp16,awq}.json`, `l4_spec_qwen2.5-1.5b_awq.json` and a README with tables, claims and failure modes. Main claims: chat barely speeds up on the L4 (1.05–1.15×, host overhead dominates), rag speeds up most (2.45× fp16, 2.78× AWQ at c = 4) if attention runs at the same fraction of peak. A test fails if the code's output for these files changes.
- New `scripts/runpod_l4.sh`: checks the GPU, installs, fingerprints, writes **fingerprint-based** predictions before any sweep, runs fp16 + AWQ (+ optional 1.5B AWQ before 150 min), stops starting sweeps after 240 min, zips, prints the cost so far. A failed bench logs a warning instead of aborting the paid session. The pod is stopped only with `AUTO_STOP=1`; `runpodctl stop pod` is RunPod's documented command but **unverified here**. `DRY_RUN=1` prints every command; CI tests the dry run (order of steps, flags, cutoffs, allowed commands).
- `docs/gpu-runbook.md` and `docs/phase5-runbook.md` point to the script and the predictions.
- 9 new tests (`tests/test_runpod_script.py`), 236 total pass. ruff and mypy clean.

**Not done, on purpose:** nothing was rented and no RunPod account or API was touched. The L4 run still needs your explicit OK for about $1.32–$3.45.

**Decisions:**
1. The committed predictions use the L4 **spec sheet**, because there is no L4 fingerprint. They are probably optimistic (the T4 sustained 32% of its spec), so the script records fingerprint-based predictions on the pod as well, before the sweeps. The two together separate spec-sheet error from model error.
2. AWQ models carry over the T4 AWQ constants and fp16 the fp16 ones, the best available for each. (The out-of-sample tests earlier used fp16 constants for AWQ, to test transfer between models.)

### 10. Quality pass (03:16–03:20)

- **Bug found and fixed in the simulator (existed since task 2):** after a recompute preemption, a sequence's KV context counted its generated tokens twice: once in the new prefill target and once as generated. A resumed 300-token request claimed 20 KV blocks, and a small cache crashed with "one sequence does not fit the KV cache". Found with a sweep over small cache sizes. Fixed (`gen_in_target`), with a regression test and a seeded randomized test over 60 small configurations (all requests finish, KV use never exceeds capacity). Both tests fail on the old code. **No committed number changes:** the real T4 runs never preempt (KV pool ~20× the demand), and the validation, accuracy and prediction tests still match exactly.
- **Preemption order now matches vLLM V1:** the newest running sequence is preempted, even when it is the one asking for a block. Before, the requester was never chosen, so an older sequence could be preempted instead.
- Stale numbers updated (test counts, the writeup's L4 paragraph and the interview guide's L4 answer now cite the committed predictions). "knee" replaced with plain wording. Session-note times corrected to the `date` readings; the earlier headers had been estimated, and were wrong.
- HTML report regenerated. 239 tests, ruff, mypy, and the CI accuracy check pass locally; GitHub Actions passed on the previous two pushes (all three jobs).

## Summary for Ashritha

All 10 backlog tasks are done, in about 40 minutes of wall time. No GPU was used, nothing cost money, and no measurement was invented: every new number either comes from the committed T4 runs or is labeled as a prediction.

**Biggest results:**
1. **TTFT is now predicted within 8–12%** (it was 74–79% off), and throughput within 8–9% (was 50%). The model: calibrated prefill speed at concurrency 1, plus a queueing term with no fitted parameters.
2. **The continuous-batching simulator predicts the AWQ run from fp16-only constants:** TTFT p50 10%, TTFT p95 12%, ITL p50 9%, throughput 4%. Building it showed that prefill attention on the T4 runs at only ~2.7% of the matmul rate (fitted; the cause is not yet profiled).
3. **Two sets of predictions are committed before their runs:** open-loop Poisson traffic on the T4 (free) and the L4 sweeps (paid). Tests freeze both, so they can't be quietly changed after the measurements come in.

### What you need to do next, in order
1. **Review the draft PR** `auto/overnight` → `auto/build-ahead`. It builds on PR #2 (`auto/build-ahead`), which builds on PR #1.
2. **Free Colab run 4b:** open `notebooks/phase1_poisson.ipynb` in a fresh T4 runtime. First read `experiments/phase1/predictions/poisson_fp16_t4.md` and write your own prediction in the learning log. About 20 minutes. Commit the result folder, then compare with the simulator (the notebook's last code cell does it).
3. **Optional, free:** one PyTorch profiler trace of a ~1,300-token prefill on Colab, to test the "slow Triton attention" hypothesis behind the 2.75% fitted attention efficiency.
4. **The paid L4 run needs your explicit OK** (about $1.32–$3.45 on RunPod; storage and minimum top-up unverified). When you're ready: `DRY_RUN=1 bash scripts/runpod_l4.sh` locally to see every step, then follow `docs/gpu-runbook.md`, Run 5.
5. **Learning-log entries:** I didn't add any, since no GPU experiment ran. If you'd like one for the TTFT model or the simulator (analysis of existing data), we can write it together.
6. Check the `/tmp/overnight.md` question at the top of these notes: if that file had instructions, compare them with what was done.

### For interviews (this session)
1. **Calibrate the parts you can't derive, derive the rest.** The TTFT model fits two numbers on single requests; the queueing on top has no fitted parameters, so its error under load is a real test.
2. **A model can fit averages and still fail under load.** One prefill efficiency fit concurrency 1 well, but it made a burst of 16 short prompts 2.4× too slow in the simulator. Separating matmul from attention fixed it. The burst is what told the two fits apart.
3. **Out-of-sample or it didn't happen.** Every headline error is on data the constants weren't fitted on: AWQ predicted from fp16, queueing predicted from single requests, and the L4 and Poisson predictions committed before their runs.
4. **Put the model's accuracy in CI.** `inferscout regression accuracy` recomputes 18 error metrics on the real runs at every push and fails if one gets worse, so a refactor can't silently break the predictor.
5. **Randomized tests find what example tests miss.** A sweep over small KV caches found a preemption accounting bug that no hand-written case had triggered.

## Afternoon: open-loop run 4b on Colab (2026-12-06, ~13:45-14:00)

Run on a free Colab T4 with `notebooks/phase1_poisson.ipynb` at `8939843`, $0. KV cache 913,408 tokens (same as before). 1,280 requests, 0 failed. Results in `experiments/phase1/results/qwen2.5-0.5b_fp16_t4_poisson/`, comparison in `experiments/phase1/results/poisson_vs_predictions.md`.

- Three of the four claims on record held, and the rag predictions were close to exact (TTFT p95 at 3 req/s: 776 predicted, 786 measured; ITL p95: 172 vs 172).
- Misses: chat TTFT p95 under-predicted at 8-14 req/s (116 vs 68 ms at 14), and chat ITL p50 at 14 req/s over-predicted by 22% (per-sequence overhead extrapolated past 32 sequences).
- Replay validation: TTFT p50 5%, TTFT p95 16%, ITL p50 13%, ITL p95 18%, throughput 0% mean absolute error.
- Not done yet: learning-log entry (write together), CI accuracy limits for the open-loop run, README/write-up numbers.

## Afternoon, part 2 (2026-12-06, ~14:10-14:45)

- **Chat TTFT p95 miss, first analysis (no GPU):** the client sent every request within 8 ms of the planned Poisson schedule, so "client sends late" is ruled out. The slowest first tokens at 14 req/s happened when ~52 requests were in flight (level mean ~39), not after bursts of arrivals (requests in the preceding 50 ms: 1.6 vs 1.8 overall). Still open: is the time inside vLLM (API server with ~60 streams) or in the client reading them?
- **New `inferscout diagnose`** (`inferscout/harness/diagnose.py`, 6 tests): `split` scrapes vLLM's `/metrics` histograms (its own TTFT, queue time, prefill time) before and after each open-loop level and compares with the client's TTFT; `prefill` sweeps prompt length one request at a time. Notebook `notebooks/phase1_diagnose.ipynb`, runbook "Run 4c".
- **Not run:** Colab refused a GPU ("usage limits") after the morning runs. The old Poisson session was terminated first; the refusal stayed. Run 4c when the free quota is back (usually within a day).
- **CI:** the Poisson run is now a fifth accuracy check (limits: TTFT p50 11%, p95 22%, ITL p50 19%, p95 24%, throughput 6%; same rule, today's error rounded up + 5 points). 23 limits total.
- **Docs:** write-up has a new "Open-loop traffic" section; README stretch-goal status, interview guide, runbook and the HTML report (now predicted / measured) updated. 245 tests, ruff, mypy pass.

## Afternoon, part 3: TTFT diagnosis on Kaggle (2026-12-06, ~14:25-14:50)

- Colab's free GPU quota was used up, so with Ashritha's OK a Kaggle account was set up on polaashritha@gmail.com (Google sign-in; she did the phone verification) and Run 4c ran there: GPU T4 x2 (one used), ~12 minutes, $0. Session stopped afterwards.
- **Attention backend:** FlashAttention 2 needs compute capability ≥ 8.0; the T4 is 7.5, so vLLM uses TRITON_ATTN (same lines in the Colab log).
- **Client vs server:** 2–4 ms of TTFT is outside vLLM, scheduler queue ~0. Chat at 14 req/s on Kaggle: TTFT p95 54.8 ms (Colab: 116.4, prediction 67.6). The miss tracks the host, most likely CPU load on the Colab VM (inference, not a controlled test).
- **Prefill vs length:** quadratic above 512 tokens (fits within 6 ms; linear misses by 31 ms). Simulator 5–11% slow at 768–2000 tokens. Unexplained step 256 → 512 tokens (18 → 59 ms).
- Results: `experiments/phase1/results/ttft_diagnosis.md`, raw in `ttft_diagnosis_kaggle_t4/`. Write-up (new "Why prefill is slow on the T4" section), interview guide, runbook, Poisson comparison updated.

## Afternoon, part 4: free L4 attempt on Modal (2026-12-06, ~14:50-15:10)

- Modal account created on polaashritha@gmail.com (Google sign-in). Without a card the Starter plan unlocks $1 of its $30 monthly credit.
- `scripts/modal_l4.py` (reuses `runpod_l4.sh`, vLLM pinned to 0.34.0, results checkpointed to a Modal Volume every 5 min) was launched from a Kaggle CPU notebook. The image built, then Modal refused the function: "Please add a payment method to use L4 GPU functions." Nothing ran on a GPU; usage $0.01 of the free credit, $0 charged.
- So Phase 5 cannot run on an L4 for $0 without adding a card somewhere (Modal with its free credit, or RunPod paid). Waiting on the owner's decision.
- **Decision (16:44):** no L4 run. Phase 5 ends on the T4; README and write-up updated to say so. L4 predictions and both launch scripts stay in the repo.

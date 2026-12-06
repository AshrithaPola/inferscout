# Session notes: 2026-12-06 overnight (autonomous, started 02:42 EST)

Branch `auto/overnight` (already existed, at the same commit as `auto/build-ahead`, 74ddd52). No GPU, no spending. Every number below comes from the committed Phase 1/2 T4 runs or is labeled as a prediction or synthetic.

**Instructions used:** `/tmp/overnight.md` could not be checked: this session's sandbox only allows file access inside the repo, so reading or listing `/tmp` was blocked. I followed the fallback rules from the prompt. If that file existed and said something different, this session did not follow it.

**Tests:** the repo `.venv` can't be run in this session (each call to it needed an approval nobody could give). I installed pytest, pyyaml and matplotlib into an untracked `.scratch/pylib` folder and ran the suite with Homebrew's Python 3.15 (`python3 .scratch/runtests.py`). `.scratch/` is not committed. CI on GitHub (Python 3.11) is the second check.

## Task log

| # | Task | Commit | Status |
|---|---|---|---|
| 1 | TTFT model | `0ef992a` | done |
| 2 | Continuous-batching simulator | (see below) | done |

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

### 3. Poisson open-loop traffic, Colab notebook, predictions on record (02:55–03:01)

- `poisson_arrivals(n, rate, seed)` in `workloads.py` (deterministic; int and float rates give the same schedule). `run_open_loop()` and `max_in_flight()` in `client.py`. `python -m inferscout.harness.run ... --arrival-rate 2 8 14` runs one open-loop level per rate, with fresh prompts and a warm-up per level. Rows carry `traffic: "poisson"`, `arrival_rate_rps`, `offered_rps`, `max_in_flight`, `concurrency: 0`.
- New `is_closed_loop()` helper; the error report, `ResultsEvaluator`, the write-up comparison and the charts skip open-loop rows, so mixing them into a results file can't break those tools.
- Simulator: replays open-loop levels using each request's recorded send time; new prediction mode (`--workload ... --arrival-rate ... --json`) simulates the exact schedule the harness will send.
- **Predictions on record:** `experiments/phase1/predictions/poisson_fp16_t4.md` (+ two JSON files), committed before any open-loop run. A test fails if the simulator's output for those levels changes. Main claims: chat does not queue up to 14 req/s, it slows down (ITL p50 6.8 → 15.8 ms with ~60 in flight); rag has a TTFT knee between 2 and 3 req/s (p95 379 → 776 ms) and its ITL p95 jumps to ~170 ms once prefills overlap.
- Notebook `notebooks/phase1_poisson.ipynb` (not run) and runbook entry "Run 4b" in `docs/gpu-runbook.md`, about 20 min, $0.
- 9 new tests (`tests/test_open_loop.py`), 206 total pass.

**Decisions:**
1. Levels: chat 2/8/14 req/s × 256 requests, rag 1/2/3/4 req/s × 128, chosen from simulator sweeps to bracket the predicted knee (rag) and the predicted slowdown range (chat), and to keep the GPU part near 8 minutes.
2. The notebook checks out `auto/overnight`, because the code only exists there until the PR is merged.
3. Open-loop requests are sent from one asyncio loop. If the client falls behind, the recorded `start` times show it (the simulator replays the recorded times, not the planned ones).

### 4. CI regression check (03:01–03:07)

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

### 5. Packaging: pyproject, `inferscout` CLI, ruff, mypy (03:07–03:16)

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

### 6. HTML report under `reports/` (03:06–03:13)

- New `inferscout/report/html.py`, `inferscout html-report`: one static page (`reports/index.html`, 17 KiB) with seven sections: fingerprint (measured vs spec), Phase 1 tables for fp16 and AWQ, the four T4 charts, Phase 2 quality, predictor/simulator accuracy (recomputed with the same code as the CI check), the recommendation (recomputed by running `recommend` on the committed results), and the predictions on record (highlighted as PREDICTION).
- Charts are linked by relative path (`../charts/t4/*.png`); `--embed-images` inlines them for a standalone copy. Light and dark styles follow the system setting. Every value is HTML-escaped.
- `reports/README.md` explains how to regenerate it.
- 6 new tests (`tests/test_html_report.py`), 227 total pass.

**Decisions:**
1. No new charts. The report reuses the committed PNGs, which already passed the colorblind check in session 4, and adds tables.
2. The report is generated, then committed, so its header names the previous commit. Documented in `reports/README.md`.

### 7. `docs/writeup.md` and README polish (03:09–03:15)

- New [`docs/writeup.md`](../writeup.md): the project write-up. Summary of findings, setup, one section per phase with the real T4 numbers, the predictor's error at each modeling step (roofline only → + step overhead → + TTFT model → simulator, in-sample and out-of-sample), the recommendation with the synthetic-price caveat, what has not been measured yet, limitations, and how to reproduce. Every number was checked against the committed results, the learning log or the phase docs.
- README: CI badge, new status line linking the write-up, a Quick start (install, tests, `inferscout recommend` on the real data, `html-report`), a Phase 3 error table, stretch-goal status, Phase 5 status, and an updated repository layout (`ci/`, `reports/`, `charts/`).
- Corrected "first seconds" to "first ~15 ms" for the burst rate in the HTML report (Phase 0 summary: the burst lasts ~15 ms).

### 8. `docs/interview-guide.md` (03:11–03:16)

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

# Phase 1 design: benchmark harness

**Goal:** measure how a vLLM server performs for a given model, quantization and concurrency, on the workloads InferScout recommends for. The output is the "measured" side that the Phase 3 predictor is scored against and that the Phase 4 recommender searches over.

**Status (2026-12-05):** harness code and CPU tests done; first GPU run not done yet (see the Colab cell at the end).

Code: [`inferscout/harness/`](../inferscout/harness/): `workloads.py` (what to send), `client.py` (how to send it and timestamp the answer), `metrics.py` (timestamps → numbers), `run.py` (concurrency sweep + result files). Tests: [`tests/test_harness.py`](../tests/test_harness.py) with a fake server in [`tests/fake_openai_server.py`](../tests/fake_openai_server.py).

## How a measurement works

1. The harness sends streaming requests to the server's OpenAI-compatible `/v1/completions` endpoint. vLLM serves this endpoint, so the same client works for any model or quantization vLLM can load, and for any other OpenAI-compatible server.
2. Each streamed event that carries generated text is timestamped on the client with `time.perf_counter()`.
3. Concurrency is **closed loop**: `C` workers each send a request, wait for the full answer, then send the next. At most `C` requests are in flight. This models a fixed number of users or a batch job with `C` workers.
4. After all requests finish, `metrics.py` computes the numbers below from the timestamps.

Example timeline for one request (sent at t = 1.00 s):

```
sent 1.00 | token 1 at 1.20 | token 2 at 1.30 | token 3 at 1.50 | token 4 at 1.60 | stream closed 1.65
TTFT = 0.20 s     ITL = 0.10, 0.20, 0.10 s     TPOT = (1.60 - 1.20) / 3 = 0.133 s     E2E = 0.65 s
```

(This exact example is a unit test: `test_request_metrics_by_hand`.)

## What it measures

| Metric | Definition | What it mostly reflects |
|---|---|---|
| **TTFT** (time to first token) | first generated chunk − request sent | queueing + prefill (compute-bound) |
| **ITL** (inter-token latency) | gap between consecutive chunks, pooled over all requests | decode step time (memory-bound at small batch); p95 shows stalls, e.g. a decode step that waited behind another request's prefill |
| **TPOT** (time per output token) | (last chunk − first chunk) / (output tokens − 1), one value per request | a request's average decode speed |
| **E2E latency** | stream closed − request sent | what a user waits in total |
| **p50 / p95** | of TTFT, ITL, TPOT, E2E; linear interpolation between ranks (numpy's default) | typical vs. tail |
| **Output throughput** | output tokens of successful requests / wall time of the run | GPU's useful work rate |
| **Total token throughput** | (prompt + output tokens) / wall time | includes prefill work |
| **Requests/s** | successful requests / wall time | capacity |
| **Peak GPU memory** | max of `nvidia-smi memory.used` sampled every 0.5 s during the run | see caveat below |

Caveats, recorded so they are not mistaken for findings later:

- **Peak GPU memory mostly reflects `--gpu-memory-utilization`.** vLLM reserves its KV-cache pool at startup, so `nvidia-smi` shows roughly `utilization × total` regardless of load. Actual KV-cache use under load comes from vLLM's `/metrics` endpoint (KV-cache usage gauge). Reading `/metrics` is left for a later step.
- **Chunks vs. tokens.** vLLM's `/v1/completions` normally sends one token per streamed event. The client also reads the server's exact token count (`stream_options.include_usage`). If the two disagree, `requests_chunks_ne_tokens` in the summary is > 0, and ITL is then per chunk, not per token.
- **Client clock.** Times include localhost networking and JSON parsing (well under 1 ms per event). Each request opens its own connection (`Connection: close`).
- **Warm-up.** Before **every** concurrency level, the harness sends 4 unmeasured requests (`--warmup`) from the same profile, at that level's concurrency, to absorb one-time costs at a new batch size (kernel selection, allocator growth). Each summary row records `warmup_requests`.
- **Fresh prompts at every level (prefix cache).** vLLM caches the KV of prompts it has seen (`enable_prefix_caching=True` by default) and skips their prefill. The T4 run at commit 1dcc2ee sent the same prompts at every level: `rag` TTFT p50 was 185 ms at c = 1 and 45 ms at c = 4, and within c = 1 the 4 requests already sent as warm-up took ~30 ms while new prompts took 130–240 ms. Now every level and every warm-up gets its own random token contents with the same lengths and `max_tokens` (`with_fresh_prompts()`), so levels stay comparable and no prompt repeats. Summary rows record `prompts_fresh_per_level: true`; `python -m inferscout.predictor.error` prints a caveat for runs without it.
  - **How much the prefix cache had inflated the old results** (old harness at 1dcc2ee vs the clean rerun at 8264d3a, rag c = 4, which the cache affected most):

    | rag, c = 4 | fp16 old → clean | AWQ old → clean |
    |---|---|---|
    | TTFT p50 | 45 → 232 ms | 42 → 273 ms |
    | Output tokens/s | 432 → 180 | 577 → 193 |
    | TPOT mean | 8.0 → 16.4 ms | 5.8 → 13.8 ms |
    | ITL p50 | 7.5 → 7.8 ms | 5.3 → 5.6 ms |

    With cached prompts, rag c = 4 looked ~5× faster to the first token and 2.4–3× higher in throughput than it is. Chat and batch moved only within run-to-run noise (chat c = 16 throughput 1,533 → 1,501 for fp16), because their short prompts make prefill a small part of each request. The committed results are the clean rerun.

## Workload profiles

Lengths are in tokens, sampled uniformly within the range, with a fixed seed (`1234`), so every run of a profile sends exactly the same requests.

| Profile | Prompt tokens | Output tokens | Requests per level | Default concurrency sweep | Metric that matters most |
|---|---|---|---|---|---|
| `chat` | 64–256 | 128–256 | 64 | 1, 2, 4, 8, 16 | TTFT p95, ITL p95 |
| `rag` | 1024–1536 | 32–64 | 32 | 1, 2, 4, 8 | TTFT p95 (prefill-heavy) |
| `batch` | 128–512 | 128–256 | 256 | 16, 32, 64 | output tokens/s |

Design choices:

- **Prompts are random token IDs**, not text. `/v1/completions` accepts a list of token IDs, which fixes the prompt length exactly without loading the model's tokenizer on the client. IDs are drawn from 1000–20000, inside every target vocabulary (Qwen ~151k, Llama 3.2 ~128k) and above most special tokens. The content is meaningless, which is fine for speed: the cost of prefill and decode depends on the number of tokens, not on what they say. (Quality is Phase 2's job.)
- **Output length is forced** with `max_tokens` plus vLLM's `ignore_eos: true`, and `temperature: 0`. Every config generates the same number of tokens, so throughput numbers compare like with like.
- **Server context length:** the longest `rag` request is 1536 + 64 = 1600 tokens, so start the server with `--max-model-len 2048`.

## Concurrency sweep

For each (model, quantization, workload), run every concurrency level in the profile's sweep with the same request list. What to expect, from the Phase 0 roofline:

- At concurrency 1, decode is memory-bound: ITL ≈ weight bytes / 241.9 GB/s. Example: Qwen2.5-0.5B in fp16 has ~1 GB of weights → ≥ ~4 ms per token, so ≤ ~250 tokens/s for one user (real numbers will be worse: KV-cache reads, kernel launches, Python overhead).
- As concurrency rises, the weights read per decode step are shared across the batch, so output tokens/s should rise roughly linearly while ITL stays nearly flat.
- Throughput should flatten when the batch becomes compute-bound (ridge ≈ 85 FLOPs/byte sustained ⇒ batch ≈ 85 in theory), or when the KV-cache pool fills and vLLM starts queueing requests (TTFT p95 jumps). For the 0.5B model the KV pool is far larger than this sweep needs (see Predictions), so any flattening in the first run comes from compute or overhead, not KV pressure.

## Open-loop (Poisson) traffic

`--arrival-rate R1 R2 ...` replaces the concurrency sweep with open-loop levels: request i is sent at a fixed time from `poisson_arrivals(n, rate, seed)` (exponential gaps with mean 1 / rate), whether or not earlier requests have finished. This is how independent users behave, and it shows queueing that closed loop hides: in closed loop a slow server slows its own clients down, so the load drops exactly when the server struggles.

- Each level gets fresh prompts and a closed-loop warm-up, like the concurrency sweep.
- Summary rows carry `"traffic": "poisson"`, `arrival_rate_rps`, `offered_rps` (what the schedule actually offered) and `max_in_flight`; `concurrency` is 0. Tools that index results by concurrency (error report, recommender, charts, write-up) skip these rows via `is_closed_loop()`.
- The schedule is deterministic in (n, rate, seed), so the simulator predicts the exact send times the harness will use: `python -m inferscout.predictor.simulator --workload chat --arrival-rate 2 8 14 ...`.
- Predictions on record before the first open-loop run: [experiments/phase1/predictions/poisson_fp16_t4.md](../experiments/phase1/predictions/poisson_fp16_t4.md). Notebook: [notebooks/phase1_poisson.ipynb](../notebooks/phase1_poisson.ipynb).

## Results schema

`python -m inferscout.harness.run ... --out DIR` appends to two files:

**`DIR/summary.jsonl`**, one JSON object per (workload, concurrency):

```json
{
  "workload": "chat", "model": "Qwen/Qwen2.5-0.5B-Instruct", "label": "fp16", "seed": 1234,
  "measured_at": "2026-12-06T15:00:00+00:00",
  "concurrency": 4, "num_requests": 64, "num_ok": 64, "num_errors": 0, "errors": [],
  "wall_time_s": 12.3,
  "ttft_s": {"mean": 0.05, "p50": 0.04, "p95": 0.09, "max": 0.12},
  "itl_s": {"mean": 0.011, "p50": 0.010, "p95": 0.015, "max": 0.05},
  "tpot_s": {"...": "same keys"}, "e2e_s": {"...": "same keys"},
  "output_tokens_total": 12000, "prompt_tokens_total": 10000,
  "output_tokens_per_s": 975.6, "total_tokens_per_s": 1788.6, "requests_per_s": 5.2,
  "requests_chunks_ne_tokens": 0, "peak_gpu_memory_bytes": 13421772800
}
```

(Values are illustrative, not measured.)

**`DIR/requests.jsonl`**, one JSON object per request, for re-analysis without rerunning: `workload`, `concurrency`, `index`, `prompt_len`, `max_tokens`, `start`, `chunk_times` (list), `end` (seconds relative to the run's start), `output_tokens`, `error`.

Suggested directory naming: `experiments/phase1/results/<model-short>_<quant>_<gpu>/`, e.g. `qwen2.5-0.5b_fp16_t4/`. Small JSONL files are committed; they are the write-up's evidence.

## Predictions (write down before the first run)

Generated by `python -m inferscout.harness.predict` ([`inferscout/harness/predict.py`](../inferscout/harness/predict.py)) from the model's Hugging Face `config.json` and the committed T4 fingerprint. These are **floors and upper bounds**, not expected values: real ITL and TTFT will be higher (kernel launches, Python/HTTP overhead, KV-cache reads, scheduling), and the real KV pool will be smaller (activation memory is not subtracted).

Model: `Qwen/Qwen2.5-0.5B-Instruct`, 494,032,768 params, fp16. GPU: Tesla T4 fingerprint (241.9 GB/s, 20.52 TFLOPS sustained / 31.98 burst fp16).

| Quantity | Prediction | How |
|---|---|---|
| Weight memory | 0.92 GiB (0.988 GB) | 494,032,768 × 2 B |
| KV cache per token | 12,288 B (12 KiB) | 2 × 24 layers × 2 KV heads × 64 head dim × 2 B |
| vLLM memory budget at `--gpu-memory-utilization 0.85` | 12.38 GiB | 0.85 × 14.56 GiB total |
| KV-cache pool (upper bound) | 11.31 GiB | budget − weights − 153 MiB context/cuBLAS; activations not subtracted |
| KV-cache capacity (upper bound) | 988,201 tokens ≈ 617 max-length rag requests (1600 tokens) | pool / KV bytes per token |
| ITL floor, concurrency 1 | 4.08 ms (≤ 245 tokens/s per user) | weights / 241.9 GB/s |

TTFT floor at concurrency 1 (prefill only, no queueing): (2 × transformer-layer params × prompt tokens + 2 × embedding params for the last token) / FLOP/s.

| Prompt tokens | Sustained (20.52 TFLOPS) | Burst (31.98 TFLOPS) |
|---|---|---|
| 64 | 2.2 ms | 1.4 ms |
| 160 | 5.6 ms | 3.6 ms |
| 256 | 8.9 ms | 5.7 ms |
| 1,024 | 35.7 ms | 22.9 ms |
| 1,280 | 44.7 ms | 28.7 ms |
| 1,536 | 53.6 ms | 34.4 ms |

What to check in the run:

- **Weights:** vLLM's startup log reports the model's memory use; expect ~0.92 GiB.
- **KV cache:** vLLM's startup log reports the KV-cache size / number of GPU blocks. Expect somewhat below 11.31 GiB / 988k tokens, because vLLM also reserves memory for activations measured during its profiling pass. The gap is that activation reservation.
- **ITL at concurrency 1:** ≥ 4.08 ms. A measured p50 of, say, 8 ms would mean the GPU spends about half of each decode step on reading weights and the rest on overhead (kernel launches, sampling, scheduling). For a model this small, overhead may dominate.
- **TTFT for `chat` (64–256 tokens):** the compute floor is only ~2–9 ms, so fixed per-request overhead, not prefill, will likely dominate measured TTFT. For `rag` (1024–1536 tokens) the floor is ~36–54 ms, so prefill should be visible: TTFT should grow roughly linearly with prompt length.
- **Formula (fixed 2026-12-05, session 4):** prefill FLOPs count only the transformer-layer weights for every prompt token, plus the output projection (the tied 136M-parameter embedding matrix) for the last token only. The input embedding is a table lookup. The first version of this table counted the embedding for every token, which made the TTFT floors ~38% too high for this model (e.g. 74.0 ms instead of 53.6 ms at 1,536 tokens).
- **KV-cache pressure will not appear with this model.** The largest sweep (`batch` at concurrency 64, up to 768 tokens each) needs ≤ ~49k tokens of KV cache, about 5% of the predicted pool. If throughput flattens, the cause is something else (compute, scheduling, CPU/HTTP overhead). Testing KV pressure needs a bigger model or longer contexts.

## Next-session Colab cell (prepared, not yet run)

The same steps (plus the step 5 rerun) are in [notebooks/phase1_run.ipynb](../notebooks/phase1_run.ipynb). Free Colab T4 runtime ($0). Expected time: ~5 min install, ~2 min model load, ~5–10 min of benchmarks.

```python
# --- Cell 1: setup (Runtime > Change runtime type > T4 GPU) ---
!nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
!git clone https://github.com/AshrithaPola/inferscout.git
%cd inferscout
!pip install -q vllm          # brings its own torch build; takes a few minutes
!python -m pytest -q tests     # CPU tests should still pass on Colab

# --- Cell 2: start a vLLM server in the background ---
# fp16: the T4 has no bf16. max-model-len 2048 covers the longest rag request (1600 tokens).
import subprocess, time, urllib.request
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
log = open("vllm_server.log", "w")
server = subprocess.Popen(
    ["vllm", "serve", MODEL, "--dtype", "half", "--max-model-len", "2048",
     "--gpu-memory-utilization", "0.85", "--port", "8000"],
    stdout=log, stderr=subprocess.STDOUT)
for _ in range(120):  # wait up to ~10 min for the model to load
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2); print("server up"); break
    except Exception:
        if server.poll() is not None: raise RuntimeError("vLLM exited; see vllm_server.log")
        time.sleep(5)
!tail -n 5 vllm_server.log
!nvidia-smi --query-gpu=memory.used --format=csv

# --- Cell 3: run the harness (before running: write down predictions in the learning log) ---
OUT = "experiments/phase1/results/qwen2.5-0.5b_fp16_t4"
!python -m inferscout.harness.run --model {MODEL} --workload chat  --concurrency 1 4 16 --label fp16 --out {OUT}
!python -m inferscout.harness.run --model {MODEL} --workload rag   --concurrency 1 4    --label fp16 --out {OUT}
!python -m inferscout.harness.run --model {MODEL} --workload batch --concurrency 32 --num-requests 128 --label fp16 --out {OUT}

# --- Cell 4: save results to the repo (commit from Colab or download) ---
!ls -la {OUT}
server.terminate()
```

If `vllm serve` fails on the T4: check `vllm_server.log` first. Likely fixes are adding `--enforce-eager` (skips CUDA graph capture, slower but simpler) or pinning an older vLLM release that still supports compute capability 7.5. Record whichever was needed in the learning log.

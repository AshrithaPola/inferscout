# Continuous-batching simulator: validation against the T4 runs

Generated 2026-12-06. The simulator ([`inferscout/predictor/simulator.py`](../../../inferscout/predictor/simulator.py)) replays each measured (workload, concurrency) level of the clean Phase 1 runs with the exact prompt and output lengths from `requests.jsonl` and compares its per-request latencies with the measured summary. No new GPU run.

## What the simulator does

Each loop iteration is one GPU step, as in a vLLM V1 engine. Running sequences get one decode token each, prefills continue in chunks up to the token budget, and waiting requests are admitted first come, first served while there are free sequence slots and KV blocks. When KV blocks run out, the newest sequence is preempted and recomputed later. Step time is the roofline (FLOPs vs bytes) plus calibrated overheads:

| Constant | fp16 value | Fitted on |
|---|---|---|
| step overhead | 2.25 ms | ITL p50 at c = 1 (existing calibration) |
| per running sequence beyond the first | 0.191 ms | ITL p50 at c > 1 (`fit_per_seq_overhead`) |
| prefill linear layers | 1.0 × sustained 20.5 TFLOPS (pinned) | - |
| prefill attention | 0.0275 × sustained rate | TTFT at c = 1, split fit |
| client-side latency per token | 17.4 ms (TTFT fixed part 19.7 ms minus the step overhead) | TTFT at c = 1, split fit |
| token budget per step | 2048 (ASSUMPTION: not printed in the vLLM log) | - |
| KV capacity | 913,408 tokens (fp16), 954,368 (AWQ) | vLLM startup log |

## Results

### fp16, constants fitted on the same run (in-sample for ITL at c > 1 and TTFT at c = 1)

| workload | C | TTFT p50 sim / meas (ms) | TTFT p95 sim / meas (ms) | ITL p50 sim / meas (ms) | ITL p95 sim / meas (ms) | out tok/s sim / meas |
|---|---|---|---|---|---|---|
| batch | 32 | 68.2 / 84.4 (-19%) | 687.1 / 664.3 (+3%) | 12.9 / 13.3 (-2%) | 32.6 / 30.6 (+6%) | 1,912 / 1,824 (+5%) |
| chat | 1 | 27.9 / 25.8 (+8%) | 33.2 / 40.3 (-18%) | 6.3 / 6.1 (+5%) | 6.4 / 7.8 (-19%) | 155 / 161 (-4%) |
| chat | 4 | 31.6 / 32.4 (-2%) | 56.3 / 83.4 (-33%) | 7.0 / 6.4 (+9%) | 7.0 / 8.5 (-18%) | 541 / 574 (-6%) |
| chat | 16 | 35.5 / 52.2 (-32%) | 173.1 / 169.5 (+2%) | 9.4 / 8.7 (+8%) | 9.5 / 17.3 (-45%) | 1,482 / 1,501 (-1%) |
| rag | 1 | 188.5 / 186.1 (+1%) | 241.7 / 242.0 (-0%) | 6.4 / 6.7 (-4%) | 6.4 / 8.3 (-23%) | 99 / 96 (+2%) |
| rag | 4 | 233.1 / 232.4 (+0%) | 506.9 / 540.6 (-6%) | 7.2 / 7.8 (-8%) | 70.2 / 41.9 (+68%) | 186 / 180 (+4%) |

Mean absolute relative error: TTFT p50 11%, TTFT p95 10%, ITL p50 6%, ITL p95 30%, out tok/s 4%.

### AWQ, every constant taken from fp16 (out-of-sample)

| workload | C | TTFT p50 sim / meas (ms) | TTFT p95 sim / meas (ms) | ITL p50 sim / meas (ms) | ITL p95 sim / meas (ms) | out tok/s sim / meas |
|---|---|---|---|---|---|---|
| batch | 32 | 63.9 / 78.9 (-19%) | 687.1 / 730.6 (-6%) | 10.8 / 10.4 (+3%) | 32.6 / 33.0 (-1%) | 2,208 / 2,107 (+5%) |
| chat | 1 | 27.9 / 27.1 (+3%) | 33.2 / 36.7 (-10%) | 4.2 / 4.0 (+3%) | 4.2 / 5.9 (-29%) | 234 / 237 (-2%) |
| chat | 4 | 29.7 / 32.5 (-9%) | 56.0 / 65.1 (-14%) | 4.8 / 4.2 (+13%) | 4.8 / 6.7 (-29%) | 777 / 822 (-5%) |
| chat | 16 | 38.1 / 48.6 (-22%) | 173.1 / 233.0 (-26%) | 7.2 / 6.2 (+16%) | 9.5 / 16.5 (-42%) | 1,896 / 1,945 (-3%) |
| rag | 1 | 188.5 / 194.1 (-3%) | 241.7 / 248.3 (-3%) | 4.2 / 4.5 (-5%) | 4.2 / 6.3 (-33%) | 125 / 120 (+5%) |
| rag | 4 | 251.8 / 272.8 (-8%) | 506.9 / 579.5 (-13%) | 5.0 / 5.6 (-11%) | 8.6 / 42.3 (-80%) | 208 / 193 (+8%) |

Mean absolute relative error: TTFT p50 10%, TTFT p95 12%, ITL p50 9%, ITL p95 36%, out tok/s 4%.

### Ablations (fp16, same run)

| Variant | TTFT p50 | TTFT p95 | ITL p50 | ITL p95 | out tok/s |
|---|---|---|---|---|---|
| full simulator (above) | 11% | 10% | 6% | 30% | 4% |
| no per-sequence overhead | 14% | 10% | 16% | 35% | 18% |
| one prefill efficiency (0.256) instead of the split fit, no per-sequence overhead | 8% | 50% | 16% | 72% | 7% |

## Reading the results

- **The simulator gets TTFT p95 right where the analytic model cannot.** p95 at chat c = 16 is 173 vs 170 ms: it comes from the start of the level, when all 16 clients send at once and their prompts share the first steps. The analytic model has no burst, so it has no p95 at all.
- **The split prefill fit was needed for the burst.** With one efficiency (0.256 for the whole prefill), 16 short prompts in one step cost 4× the roofline, and the simulated p95 was 409 ms against 170 measured. The split fit puts matmul at the measured rate and only attention at ~2.7% of it, so short prompts batch cheaply and long prompts stay slow. For single requests both fits are about equally good; the burst is what tells them apart.
- **Why attention would be that slow is not measured.** vLLM ran the Triton attention backend on the T4 (FlashAttention 2 needs a newer GPU). A PyTorch profiler trace of one long prefill would confirm or reject this.
- **ITL p95 is the weak metric (30-36%).** The simulator has no noise: at c = 1 every step takes the same time, so its p95 equals its p50, while the real GPU has jitter (Python scheduling, clock changes). At rag c = 4 the simulated p95 is too high for fp16 (+68%) and too low for AWQ (-80%): in one round, each of the 4 prefills stalls the other 3 requests once, so about 12 of ~188 token gaps (6%) contain a ~190 ms prefill. p95 sits right at that boundary and lands either on a stall or on an ordinary step. Small timing changes decide which one, so this p95 is unstable in both the simulation and the measurement.
- **TTFT p50 at chat c = 16 is low (-22 to -32%).** Measured p50 sits between the burst (first 16 requests) and the steady state; the simulator's steady state is a little too clean.

## Reproduce

```
python -m inferscout.predictor.simulator --validate experiments/phase1/results/qwen2.5-0.5b_fp16_t4/requests.jsonl \
    --model Qwen2.5-0.5B-Instruct --label fp16 --kv-capacity 913408
python -m inferscout.predictor.simulator --validate experiments/phase1/results/qwen2.5-0.5b_awq_t4/requests.jsonl \
    --model Qwen2.5-0.5B-Instruct-AWQ --label fp16 --kv-capacity 954368
# ablations: add --per-seq-overhead-ms 0, and --single-efficiency
```

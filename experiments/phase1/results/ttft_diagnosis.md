# TTFT diagnosis: where the first-token time goes, and how prefill grows with prompt length

**Measured** on 2026-12-06 with `notebooks/phase1_diagnose.ipynb` (commit `f0208f8`), on a **Kaggle** T4 (free; "GPU T4 x2", only GPU 0 used). Colab's free GPU quota was used up by the Poisson run earlier that day. Same model, same vLLM version (0.34.0), same server flags; KV cache 913,408 tokens, identical to the Colab runs. Raw data: `ttft_diagnosis_kaggle_t4/` (`diagnosis.jsonl`, `metrics_final.txt`, `vllm_server.log`).

**Caveat that matters for everything below:** this is the same GPU model on a **different host machine** (Kaggle vs Colab: different CPUs, different VM). That turns out to be the main finding, but it also means these numbers are not a like-for-like rerun of the Colab measurements.

## 1. Which attention backend vLLM uses on the T4

Both server logs (Colab Poisson run and this Kaggle run) say the same:

```
Cannot use FA version 2 is not supported due to FA2 is only supported on devices with compute capability >= 8
Using TRITON_ATTN attention backend out of potential backends: ['TRITON_ATTN', 'FLEX_ATTENTION'].
```

The T4 is compute capability 7.5 (Turing), so FlashAttention 2 is unavailable and vLLM runs its Triton attention kernel. This confirms the backend part of the earlier hypothesis ("slow prefill attention because of the Triton backend"). It does not by itself prove the Triton kernel is the slow part; section 3 adds the shape of the cost.

## 2. Client vs. server TTFT (open-loop, same Poisson schedules as the Colab run)

vLLM's `/metrics` histograms were scraped before and after each level; the server values are means over the level.

| level | client TTFT mean / p50 / p95 (ms) | vLLM's own TTFT mean (ms) | outside vLLM (ms) | queue mean (ms) | prefill mean (ms) |
|---|---|---|---|---|---|
| chat 2 req/s | 25.8 / 25.4 / 32.0 | 24.0 | 1.8 | 0.0 | 19.3 |
| chat 14 req/s | 41.0 / 39.7 / 54.8 | 36.7 | 4.3 | 0.0 | 28.6 |
| rag 3 req/s | 277.0 / 212.1 / 587.0 | 273.6 | 3.4 | 0.2 | 227.4 |

- **Time outside vLLM (HTTP + client) is small: 2–4 ms.** The client is not where TTFT goes.
- **Nothing waits in vLLM's scheduler queue** (≤ 0.2 ms mean), as the simulator predicted ("max waiting 0" for chat).
- **Prefill gets longer under load** (19.3 → 28.6 ms for chat): at 14 req/s each new prompt is prefilled in the same step as ~40–60 other sequences' decode tokens, so the step is longer. The simulator models this.
- Bucket-based p95 for the queue and prefill histograms is not reported: their buckets in this vLLM version are too coarse to give a usable p95.

### What this says about the Colab miss

On Colab, chat at 14 req/s measured TTFT p50 57.1 / p95 116.4 ms (prediction: 45.8 / 67.6). Here, with the **same GPU model, vLLM version, model, flags and the same Poisson send schedule (seed 1234)**, it measured p50 39.7 / p95 54.8 ms. At 2 req/s the hosts differ by 6 ms at p50 (Colab 31.5, Kaggle 25.4); at 14 req/s by 17 ms at p50 and 62 ms at p95. So the gap grows with load.

The most likely explanation is the host CPU: the vLLM API server, the engine-core process and the benchmark client all run on the VM's CPUs, and per-step CPU work grows with the number of running sequences. This is an inference from a comparison of two machines, not a controlled experiment; the CPU counts of the two VMs were not recorded. A rerun on Colab with this notebook (when the quota allows) would show whether the extra ~60 ms at p95 sits inside vLLM's own TTFT there too.

For the model, this means the per-step and per-sequence overheads are properties of the **host + GPU**, not the GPU alone. The constants fitted on Colab over-predict this Kaggle host's chat TTFT p95 (67.6 predicted vs 54.8).

## 3. Prefill time vs. prompt length (one request at a time, no queueing)

5 requests per length after a warm-up at every length; server-side prefill time is vLLM's own histogram mean. "Simulator" is the calibrated cost model's single-request prefill step (Colab-fitted constants).

| prompt tokens | client TTFT median (ms) | vLLM prefill mean (ms) | simulator step (ms) | measured / simulated |
|---|---|---|---|---|
| 128 | 18.6 | 15.4 | 8.0 | 1.93 |
| 256 | 20.9 | 18.0 | 16.2 | 1.11 |
| 512 | 64.0 | 59.0 | 40.1 | 1.47 |
| 768 | 74.5 | 70.3 | 74.1 | 0.95 |
| 1024 | 111.6 | 107.2 | 118.0 | 0.91 |
| 1280 | 159.5 | 154.0 | 171.9 | 0.90 |
| 1536 | 215.2 | 209.5 | 235.8 | 0.89 |
| 1792 | 280.4 | 274.2 | 309.6 | 0.89 |
| 2000 | 340.0 | 333.9 | 377.0 | 0.89 |

- **Prefill grows with the square of the prompt length above 512 tokens.** A straight line through the 512–2000-token points misses by up to 31 ms; a quadratic fits within 6 ms. A cost that grows with length squared is the attention part of prefill (each token attends to every earlier token); the matmul part grows linearly. Together with section 1, this supports the hypothesis that prefill attention (Triton kernel on a T4) dominates long prefills.
- **The simulator's prefill model has the right shape at 768–2000 tokens** but is 5–11% too slow on this host. That is within the run-to-run spread seen between Colab sessions (~10%) and the host difference, so the fitted 2.75% attention efficiency is roughly right, not exact.
- **There is a step between 256 and 512 tokens (18 → 59 ms)** that the smooth model misses (it predicts 16 → 40 ms). The vLLM config in the log captures prefill CUDA graphs only up to 512 tokens (`max_prefill_cudagraph_capture_tokens: 512`), so one candidate is a change in how prefills near that size are executed. Not tested: lengths 320–500 and 520 would show where the step is.

## What changed in the conclusions

1. Chat TTFT p95 miss: **not the client, not queueing.** On a different host with the same GPU, the measured tail is below the prediction. The likely cause is host CPU load on Colab (unconfirmed).
2. Prefill attention: **the backend is Triton** (FlashAttention 2 needs compute capability ≥ 8.0) and **long-prefill cost is quadratic** in length, consistent with attention dominating.
3. New open item: the 256→512-token step in prefill time.

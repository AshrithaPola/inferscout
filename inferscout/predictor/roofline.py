"""Roofline latency/throughput prediction for vLLM-style serving.

A forward pass takes at least max(FLOPs / FLOP-rate, bytes / bandwidth): the GPU can't finish
before it has done the math or before it has read the data. Plus an optional fixed per-step
overhead (kernel launches, scheduling, sampling), which is 0 until calibrated from measurements.

Serving model (closed loop, C concurrent requests, prompt p tokens, output n tokens each):
- prefill of one request: all p tokens in one pass (weights read once, p x 2 x params FLOPs, plus
  causal attention); writes p tokens of KV cache.
- decode step: one token for each of the C running requests in one pass. Weights are read once and
  shared by the batch, KV cache is read for every request's context (average p + n/2).
- one "round" (every request goes from prompt to last token once) =
  C x prefill + (n - 1) x decode_step. Throughput = C x n / round.
- TTFT = prefill (+ half a decode step of waiting if other requests are running). With a
  prefill_calibration, TTFT uses the calibrated prefill and queueing model in ttft.py instead.
- TPOT = ((n - 1) x decode_step + (C - 1) x prefill) / (n - 1): the request's own decode steps
  plus the other requests' prefills that run in between.
Not modeled: queueing beyond KV capacity (only flagged), chunked-prefill scheduling details,
CPU/HTTP overhead, sampling. AWQ/GPTQ dequantization is a named assumption (DEQUANT_COMPUTE_OVERHEAD).
"""

from dataclasses import asdict, dataclass, field

from inferscout.predictor.gpu import GPU
from inferscout.predictor.model import ModelArch
from inferscout.predictor.ttft import PrefillCalibration, calibrated_compute_memory_s, queued_ttft_s

MB = 1e6

# ASSUMPTION - calibrate with real data. Extra compute time for AWQ/GPTQ kernels, which unpack
# 4/8-bit weights to fp16 before the Tensor Core math, as a fraction of the fp16 compute time:
# 0.0 = no cost, 0.3 = quantized matmuls take 30% longer. It only affects compute-bound passes
# (prefill, large-batch decode); memory-bound decode is unaffected. 0.0 is not a measured value:
# fit it by comparing measured vs predicted TTFT of a quantized model on a long-prompt workload.
DEQUANT_COMPUTE_OVERHEAD = 0.0

# Fixed per-step overhead fitted with calibrate_step_overhead() from measured vLLM runs (pass it as
# predict(..., step_overhead_s=...)). Key: (gpu key, model label). Each value is reproduced from the
# committed summary by tests/test_predictor.py, so it can't drift from the data.
# - ("t4", "fp16"): Qwen2.5-0.5B-Instruct, vLLM 0.34.0, Colab T4, clean rerun 2026-12-06 at 8264d3a
#   (fresh prompts per level; experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl),
#   c=1 rows: chat gap 1.95 ms, rag gap 2.54 ms -> median 2.25 ms.
# - ("t4", "awq"): Qwen2.5-0.5B-Instruct-AWQ, same session and server flags
#   (experiments/phase1/results/qwen2.5-0.5b_awq_t4/summary.jsonl), c=1 rows: chat gap 2.12 ms,
#   rag gap 2.49 ms -> median 2.31 ms. Only ~0.06 ms above fp16, so the AWQ kernels add almost no
#   fixed cost per decode step on the T4.
# The earlier old-harness run (another Colab T4 session) gave 2.06 / 2.20 ms: expect ~10% run-to-run
# variation between machines in this value.
CALIBRATED_STEP_OVERHEAD_S = {
    ("t4", "fp16"): 0.00225,
    ("t4", "awq"): 0.00231,
}


@dataclass(frozen=True)
class Step:
    flops: float
    bytes: float
    compute_s: float
    memory_s: float
    overhead_s: float

    @property
    def time_s(self) -> float:
        return max(self.compute_s, self.memory_s) + self.overhead_s

    @property
    def bound(self) -> str:
        return "compute" if self.compute_s >= self.memory_s else "memory"


def _step(m: ModelArch, flops: float, nbytes: float, gpu: GPU, overhead_s: float, dequant_overhead: float | None) -> Step:
    d = DEQUANT_COMPUTE_OVERHEAD if dequant_overhead is None else dequant_overhead
    factor = 1 + d if m.weight_bits < 16 else 1.0
    return Step(flops, nbytes, factor * flops / (gpu.fp16_tflops * 1e12), nbytes / (gpu.bandwidth_gbps * 1e9), overhead_s)


def prefill(m: ModelArch, gpu: GPU, prompt_len: int, overhead_s: float = 0.0, dequant_overhead: float | None = None) -> Step:
    """FLOPs: block (transformer-layer) linear weights x every prompt token, the output projection
    for the LAST token only, and causal attention. The input embedding is a table lookup: 0 FLOPs."""
    flops = m.matmul_flops(prompt_len, 1) + m.attention_flops(prompt_len, prompt_len * (prompt_len + 1) // 2)
    nbytes = m.bytes_read_per_decode_step + prompt_len * m.kv_bytes_per_token
    return _step(m, flops, nbytes, gpu, overhead_s, dequant_overhead)


def decode_step(m: ModelArch, gpu: GPU, batch: int, avg_context: float, overhead_s: float = 0.0,
                dequant_overhead: float | None = None) -> Step:
    flops = m.matmul_flops(batch, batch) + m.attention_flops(batch, int(batch * avg_context))
    nbytes = m.bytes_read_per_decode_step + batch * (avg_context + 1) * m.kv_bytes_per_token
    return _step(m, flops, nbytes, gpu, overhead_s, dequant_overhead)


def kv_capacity_tokens(m: ModelArch, gpu: GPU, gpu_memory_utilization: float = 0.9) -> int:
    """Upper bound: vLLM's budget minus weights and fixed overhead (activations not subtracted)."""
    free = gpu_memory_utilization * gpu.total_memory_bytes - m.weight_bytes - gpu.fixed_overhead_bytes
    return max(0, int(free // m.kv_bytes_per_token))


def compute_bound_batch(m: ModelArch, gpu: GPU, avg_context: float) -> float:
    """Batch size at which a decode step's compute time catches up with its memory time."""
    flops_per_seq = 2 * (m.linear_params + m.embedding_params) + 4 * m.layers * m.attn_dim * avg_context
    bytes_fixed = m.bytes_read_per_decode_step
    bytes_per_seq = (avg_context + 1) * m.kv_bytes_per_token
    rate_ratio = gpu.fp16_tflops * 1e12 / (gpu.bandwidth_gbps * 1e9)  # FLOPs per byte at the ridge
    denom = flops_per_seq - rate_ratio * bytes_per_seq
    return float("inf") if denom <= 0 else rate_ratio * bytes_fixed / denom


@dataclass
class Prediction:
    model: str
    gpu: str
    gpu_source: str
    prompt_len: int
    output_len: int
    concurrency: int
    effective_concurrency: int
    ttft_s: float
    itl_p50_s: float  # one decode step
    tpot_s: float  # includes other requests' prefills
    e2e_s: float
    output_tokens_per_s: float
    requests_per_s: float
    prefill_share: float  # fraction of GPU time spent on prefill
    decode_bound: str
    kv_demand_tokens: int
    kv_capacity_tokens: int
    weight_bytes: float
    explanations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def predict(m: ModelArch, gpu: GPU, prompt_len: int, output_len: int, concurrency: int,
            step_overhead_s: float = 0.0, gpu_memory_utilization: float = 0.9,
            dequant_overhead: float | None = None,
            prefill_calibration: PrefillCalibration | None = None) -> Prediction:
    """Roofline prediction. Without `prefill_calibration` every latency is a floor and every
    throughput a ceiling (safe for pruning). With it, prefill uses the measured fixed cost and
    efficiency, and TTFT adds the expected wait behind running requests (see ttft.py): an expected
    value, not a floor."""
    if output_len < 1 or concurrency < 1 or prompt_len < 1:
        raise ValueError("prompt_len, output_len and concurrency must be >= 1")
    cap = kv_capacity_tokens(m, gpu, gpu_memory_utilization)
    per_req = prompt_len + output_len
    demand = concurrency * per_req
    c_eff = concurrency if demand <= cap else max(1, cap // per_req) if cap >= per_req else 0
    if c_eff == 0:
        raise ValueError(f"{m.name} on {gpu.name}: one request ({per_req} tokens) does not fit the KV cache ({cap} tokens)")

    pf = prefill(m, gpu, prompt_len, step_overhead_s, dequant_overhead)
    if prefill_calibration is not None:
        comp, mem = calibrated_compute_memory_s(m, gpu, prompt_len, prefill_calibration, dequant_overhead)
        pf = Step(pf.flops, pf.bytes, comp, mem, prefill_calibration.fixed_s)
    avg_ctx = prompt_len + output_len / 2
    ds = decode_step(m, gpu, c_eff, avg_ctx, step_overhead_s, dequant_overhead)
    n1 = output_len - 1
    round_s = c_eff * pf.time_s + n1 * ds.time_s
    if prefill_calibration is not None:
        ttft = queued_ttft_s(c_eff, pf.time_s, ds.time_s, output_len)
    else:
        ttft = pf.time_s + (0.5 * ds.time_s if c_eff > 1 else 0.0)
    tpot = (n1 * ds.time_s + (c_eff - 1) * pf.time_s) / n1 if n1 else 0.0
    if c_eff < concurrency:  # extra requests wait for a free slot: roughly one round per batch ahead
        ttft += round_s * (concurrency - c_eff) / concurrency
    p = Prediction(
        model=m.name, gpu=gpu.name, gpu_source=gpu.source, prompt_len=prompt_len, output_len=output_len,
        concurrency=concurrency, effective_concurrency=c_eff,
        ttft_s=ttft, itl_p50_s=ds.time_s, tpot_s=tpot, e2e_s=ttft + n1 * tpot,
        output_tokens_per_s=c_eff * output_len / round_s, requests_per_s=c_eff / round_s,
        prefill_share=c_eff * pf.time_s / round_s, decode_bound=ds.bound,
        kv_demand_tokens=demand, kv_capacity_tokens=cap, weight_bytes=m.weight_bytes,
    )
    p.explanations = explain(m, gpu, p, pf, ds, avg_ctx, step_overhead_s)
    return p


def explain(m: ModelArch, gpu: GPU, p: Prediction, pf: Step, ds: Step, avg_ctx: float, overhead_s: float) -> list[str]:
    """Plain-language bottleneck statements, each with the numbers behind it."""
    out = []
    w_mb = m.bytes_read_per_decode_step / MB
    kv_mb = (ds.bytes - m.bytes_read_per_decode_step) / MB
    if ds.bound == "memory":
        b_star = compute_bound_batch(m, gpu, avg_ctx)
        if b_star == float("inf"):
            b_txt = (f"At this context length ({avg_ctx:,.0f} tokens) it stays memory-bound at any batch size: "
                     "each added request brings more KV-cache bytes than FLOPs.")
        else:
            b_txt = (f"It becomes compute-bound around batch {b_star:,.0f} (now {p.effective_concurrency}), "
                     "so more concurrency still adds throughput until then.")
        out.append(
            f"Decode is memory-bound: each step reads {w_mb:,.0f} MB of weights + {kv_mb:,.0f} MB of KV cache "
            f"at {gpu.bandwidth_gbps:g} GB/s = {1e3 * ds.memory_s:.2f} ms, while its math needs {1e3 * ds.compute_s:.2f} ms. "
            + b_txt
        )
    else:
        out.append(
            f"Decode is compute-bound at batch {p.effective_concurrency}: math {1e3 * ds.compute_s:.2f} ms vs memory "
            f"{1e3 * ds.memory_s:.2f} ms per step. More concurrency now raises latency more than throughput."
        )
    if p.prefill_share > 0.5:
        out.append(
            f"Prefill-dominated: {100 * p.prefill_share:.0f}% of GPU time is prompt processing "
            f"({p.prompt_len} tokens, {1e3 * pf.time_s:.1f} ms each, {pf.bound}-bound). TTFT and throughput depend on FLOP/s."
        )
    emb_share = 2 * m.embedding_params / m.bytes_read_per_decode_step
    if emb_share > 0.3:
        out.append(
            f"The fp16 embedding/lm_head matrix is {100 * emb_share:.0f}% of the weight bytes read per decode step "
            f"({2 * m.embedding_params / MB:,.0f} MB for a {m.vocab:,}-token vocabulary). "
            + ("Quantizing the block weights cannot shrink this part." if m.weight_bits < 16 else
               "Quantization (which leaves it in fp16) helps less than the bit width suggests.")
        )
    use = p.kv_demand_tokens / p.kv_capacity_tokens if p.kv_capacity_tokens else float("inf")
    if p.effective_concurrency < p.concurrency:
        out.append(
            f"KV-cache-bound: {p.concurrency} requests need {p.kv_demand_tokens:,} tokens of KV cache but only "
            f"{p.kv_capacity_tokens:,} fit, so only {p.effective_concurrency} run at once and the rest queue (TTFT jumps)."
        )
    elif use > 0.8:
        out.append(f"KV cache {100 * use:.0f}% full at this concurrency: close to the point where requests start queueing.")
    if overhead_s > max(ds.compute_s, ds.memory_s):
        out.append(
            f"Per-step overhead ({1e3 * overhead_s:.2f} ms, calibrated) exceeds the roofline time "
            f"({1e3 * max(ds.compute_s, ds.memory_s):.2f} ms): the GPU waits on launches/scheduling, not on memory or math."
        )
    return out


def calibrate_step_overhead(m: ModelArch, gpu: GPU, measured: list[tuple[int, int, int, float]],
                            max_concurrency: int | None = 1) -> float:
    """Fit the fixed per-step overhead from measured (prompt_len, output_len, concurrency, itl_p50_s):
    median of (measured ITL p50 - roofline step time), floored at 0.

    Only rows with concurrency <= max_concurrency are used (if there are none, the rows at the lowest
    concurrency present); None uses every row. Reason: on the T4 the gap grows with the batch
    (Qwen2.5-0.5B fp16, clean run: ~2.0-2.5 ms at c=1, 4.4 ms at c=16, 8.5 ms at c=32), so it is not
    only a fixed cost per step; there is also a cost per running sequence that the roofline does not
    model. Fitting a single constant on all rows would overstate the fixed part.
    """
    if max_concurrency is not None and measured:
        low = [r for r in measured if r[2] <= max_concurrency]
        if not low:
            cmin = min(r[2] for r in measured)
            low = [r for r in measured if r[2] == cmin]
        measured = low
    gaps = sorted(itl - decode_step(m, gpu, c, p + n / 2).time_s for p, n, c, itl in measured)
    if not gaps:
        return 0.0
    mid = len(gaps) // 2
    med = gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2
    return max(0.0, med)

"""TTFT model: calibrated prefill speed plus queueing behind other requests.

The pure roofline puts prefill at the GPU's sustained fp16 FLOP rate. On the T4 that was 3-4x too
fast (Phase 1, clean rerun): measured TTFT at concurrency 1 was 25.8 ms (chat, ~166-token prompts)
and 186 ms (rag, ~1,263-token prompts) against roofline floors of 5.9 and 47.5 ms.

Two parts:

1. Prefill time at concurrency 1 (no other request running):

       prefill_s(p) = fixed_s + roofline_prefill_s(p) / efficiency

   `roofline_prefill_s` is the existing roofline estimate for a p-token prompt, max(FLOPs / FLOP-rate,
   bytes / bandwidth). `fixed_s` covers everything that does not grow with the prompt: HTTP, tokenizer
   bypass, scheduling, sampling the first token, streaming it back. `efficiency` is the fraction of
   the roofline FLOP rate that prefill actually reaches. Both are fitted by least squares on
   per-request (prompt_len, TTFT) pairs measured at concurrency 1 (`fit_prefill`). Prompts of
   different lengths are needed: one length cannot separate the fixed part from the per-token part.

2. Waiting at concurrency C > 1 (closed loop, other requests are running when this one arrives):

       ttft_s = prefill_s(p) + residual_s + decode_step_s

   - `residual_s`: the rest of the GPU step that is already running when the request arrives. In a
     round, the GPU runs C prefills of length P and (n - 1) decode steps of length d. A request that
     arrives at a random moment lands in a step with probability proportional to its length, so the
     expected remaining time is the renewal-theory mean residual E[T^2] / (2 E[T]):
         residual_s = (C P^2 + (n - 1) d^2) / (2 (C P + (n - 1) d))
     Long prefills dominate this: one 190 ms prefill per round adds far more wait than many 7 ms
     decode steps.
   - `decode_step_s`: vLLM schedules the new prompt in the same step as the running requests' decode
     tokens, so the step that produces the first token also carries one decode step's work.

Not modeled: several requests arriving together (the start of each concurrency level, where all C
requests arrive at once), chunked prefill splitting a long prompt across steps, KV-cache preemption.
These push the measured mean and p95 above the prediction; the model targets the p50.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from inferscout.predictor.gpu import GPU
from inferscout.predictor.model import ModelArch


@dataclass(frozen=True)
class PrefillCalibration:
    fixed_s: float
    efficiency: float  # fraction of the roofline prefill rate reached (1.0 = roofline)
    # None: one efficiency for the whole prefill. Set: `efficiency` applies to the linear layers
    # (matmuls) and this to causal attention, which grows with the square of the prompt length.
    attention_efficiency: float | None = None
    n_samples: int = 0
    residual_sd_s: float = 0.0  # spread of the fit's residuals, for judging what an error means
    source: str = ""  # where the samples came from

    def to_dict(self) -> dict:
        return asdict(self)


def roofline_prefill_s(m: ModelArch, gpu: GPU, prompt_len: int, dequant_overhead: float | None = None) -> float:
    from inferscout.predictor.roofline import prefill
    return prefill(m, gpu, prompt_len, 0.0, dequant_overhead).time_s


def prefill_parts_s(m: ModelArch, gpu: GPU, prompt_len: int, dequant_overhead: float | None = None
                    ) -> tuple[float, float, float]:
    """Roofline (linear-layer compute, attention compute, memory) time of a p-token prefill."""
    from inferscout.predictor.roofline import DEQUANT_COMPUTE_OVERHEAD
    d = DEQUANT_COMPUTE_OVERHEAD if dequant_overhead is None else dequant_overhead
    factor = 1 + d if m.weight_bits < 16 else 1.0
    rate = gpu.fp16_tflops * 1e12
    lin = factor * m.matmul_flops(prompt_len, 1) / rate
    att = factor * m.attention_flops(prompt_len, prompt_len * (prompt_len + 1) // 2) / rate
    mem = (m.bytes_read_per_decode_step + prompt_len * m.kv_bytes_per_token) / (gpu.bandwidth_gbps * 1e9)
    return lin, att, mem


def calibrated_compute_memory_s(m: ModelArch, gpu: GPU, prompt_len: int, cal: PrefillCalibration,
                                dequant_overhead: float | None = None) -> tuple[float, float]:
    """(compute, memory) time of a prefill under the calibration, without the fixed part."""
    lin, att, mem = prefill_parts_s(m, gpu, prompt_len, dequant_overhead)
    if cal.attention_efficiency is None:
        return (lin + att) / cal.efficiency, mem / cal.efficiency
    return lin / cal.efficiency + att / cal.attention_efficiency, mem


def prefill_s(m: ModelArch, gpu: GPU, prompt_len: int, cal: PrefillCalibration,
              dequant_overhead: float | None = None) -> float:
    return cal.fixed_s + max(calibrated_compute_memory_s(m, gpu, prompt_len, cal, dequant_overhead))


def residual_s(concurrency: int, prefill_time_s: float, decode_step_s: float, output_len: int) -> float:
    """Mean remaining time of the step running when a request arrives (0 at concurrency 1)."""
    if concurrency <= 1:
        return 0.0
    n1 = max(0, output_len - 1)
    total = concurrency * prefill_time_s + n1 * decode_step_s
    if total <= 0:
        return 0.0
    return (concurrency * prefill_time_s ** 2 + n1 * decode_step_s ** 2) / (2 * total)


def queued_ttft_s(concurrency: int, prefill_time_s: float, decode_step_s: float, output_len: int) -> float:
    if concurrency <= 1:
        return prefill_time_s
    return prefill_time_s + residual_s(concurrency, prefill_time_s, decode_step_s, output_len) + decode_step_s


def ttft_samples(requests: list[dict] | Path | str, concurrency: int = 1, workloads: set[str] | None = None) -> list[tuple[int, float]]:
    """(prompt_len, ttft_s) for every successful request at this concurrency in a Phase 1
    requests.jsonl (path or already-loaded rows). Rows marked "source": "synthetic" are kept (the
    caller decides): the fit's `source` field records it."""
    if not isinstance(requests, list):
        with open(requests) as f:
            requests = [json.loads(line) for line in f if line.strip()]
    out = []
    for r in requests:
        if r.get("concurrency") != concurrency or r.get("error") or not r.get("chunk_times"):
            continue
        if workloads is not None and r.get("workload") not in workloads:
            continue
        out.append((int(r["prompt_len"]), r["chunk_times"][0] - r["start"]))
    return out


def fit_prefill(m: ModelArch, gpu: GPU, samples: list[tuple[int, float]], source: str = "",
                dequant_overhead: float | None = None, split_attention: bool = False) -> PrefillCalibration:
    """Least-squares fit of ttft = fixed + slope x roofline_prefill; efficiency = 1 / slope.

    split_attention=True fits ttft - linear_compute = fixed + slope x attention_compute instead:
    the linear layers are pinned at the fingerprint's sustained FLOP rate (efficiency 1.0) and
    attention gets its own efficiency, 1 / slope. Pinning is needed because prompts in two length
    groups cannot separate the linear rate from the fixed part; on the T4 runs a free three-term fit
    put the linear layers at 1.09x (fp16) and 1.22x (AWQ) the sustained rate, below the 1.56x burst
    rate, with the same residual spread.

    fixed is floored at 0 (refit through the origin if the free fit goes negative). Raises if the
    samples do not span at least two prompt lengths."""
    if len({p for p, _ in samples}) < 2:
        raise ValueError("need samples with at least two different prompt lengths")
    if split_attention:
        parts = [prefill_parts_s(m, gpu, p, dequant_overhead) for p, _ in samples]
        xs = [att for _, att, _ in parts]
        ys = [t - lin for (lin, _, _), (_, t) in zip(parts, samples)]
    else:
        xs = [roofline_prefill_s(m, gpu, p, dequant_overhead) for p, _ in samples]
        ys = [t for _, t in samples]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    fixed = my - slope * mx
    if fixed < 0:
        fixed = 0.0
        slope = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    if slope <= 0:
        raise ValueError("TTFT does not grow with prompt length in these samples; cannot fit")
    res = [y - (fixed + slope * x) for x, y in zip(xs, ys)]
    sd = (sum(r * r for r in res) / n) ** 0.5
    if split_attention:
        return PrefillCalibration(fixed_s=fixed, efficiency=1.0, attention_efficiency=1 / slope, n_samples=n,
                                  residual_sd_s=sd, source=source)
    return PrefillCalibration(fixed_s=fixed, efficiency=1 / slope, n_samples=n, residual_sd_s=sd, source=source)


# Fitted with fit_prefill() on every concurrency-1 request (chat + rag, 96 requests) of the clean
# Phase 1 T4 rerun, 2026-12-06 at 8264d3a, against the measured T4 fingerprint. Reproduced from the
# committed requests.jsonl by tests/test_ttft.py, so they can't drift from the data.
# fp16: experiments/phase1/results/qwen2.5-0.5b_fp16_t4/requests.jsonl
# awq:  experiments/phase1/results/qwen2.5-0.5b_awq_t4/requests.jsonl
# Prefill reaches ~25% of the sustained 20.5 TFLOPS on both: AWQ's 4-bit weights do not speed up
# compute-bound prefill. The ~9-10 ms residual SD is per-request spread around the line.
CALIBRATED_PREFILL = {
    ("t4", "fp16"): PrefillCalibration(fixed_s=0.00357, efficiency=0.256, n_samples=96, residual_sd_s=0.0089,
                                       source="qwen2.5-0.5b_fp16_t4/requests.jsonl, c=1"),
    ("t4", "awq"): PrefillCalibration(fixed_s=0.00432, efficiency=0.250, n_samples=96, residual_sd_s=0.0098,
                                      source="qwen2.5-0.5b_awq_t4/requests.jsonl, c=1"),
}

# Same samples, fitted with split_attention=True: linear layers pinned at the sustained rate,
# attention at ~2.7% of it, and a ~20 ms fixed part per request. Residual SD 5.3-5.4 ms instead of
# 8.9-9.8 ms. The analytic TTFT model in this module is slightly better with the single-efficiency
# fit (mean absolute TTFT error 12% vs 15% on fp16), so CALIBRATED_PREFILL stays its default; the
# simulator uses this one, because a batch of short prompts then costs mostly linear-layer time
# instead of 4x the roofline (see experiments/phase1/results/simulator_validation.md).
# Why attention could be this slow on the T4 is a hypothesis, not measured: vLLM uses the Triton
# attention backend there (no FlashAttention 2 on Turing).
CALIBRATED_PREFILL_SPLIT = {
    ("t4", "fp16"): PrefillCalibration(fixed_s=0.01968, efficiency=1.0, attention_efficiency=0.0275, n_samples=96,
                                       residual_sd_s=0.0053, source="qwen2.5-0.5b_fp16_t4/requests.jsonl, c=1"),
    ("t4", "awq"): PrefillCalibration(fixed_s=0.02028, efficiency=1.0, attention_efficiency=0.0264, n_samples=96,
                                      residual_sd_s=0.0054, source="qwen2.5-0.5b_awq_t4/requests.jsonl, c=1"),
}

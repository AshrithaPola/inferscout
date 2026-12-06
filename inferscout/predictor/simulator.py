"""Discrete-event simulator of vLLM-style continuous batching.

The analytic model in roofline.py / ttft.py describes an average round. This simulator steps
through a run request by request, the way a vLLM V1 engine does, so it can produce what averages
can't: p95 latency, the burst when all C closed-loop clients start at once, queueing under an
open-loop arrival rate, and KV-cache preemption.

Engine model (one loop iteration = one GPU forward pass, a "step"):
1. Every running sequence that has finished its prefill gets one decode token.
2. Running sequences still in prefill continue with as many prompt tokens as the step's token
   budget allows (chunked prefill).
3. Waiting requests are admitted first come, first served while there is token budget, a free
   sequence slot (max_num_seqs) and KV-cache blocks for their first chunk.
4. If a running sequence needs a new KV block and none is free, the most recently admitted
   sequence is preempted: its blocks are freed and it goes back to the front of the queue, to
   recompute its prompt plus the tokens it already generated (vLLM's recompute preemption).
A sequence emits a token at the end of the step that completes its prefill, and at the end of
each decode step after that.

Step time = step_overhead + per_seq_overhead x (running sequences - 1)
            + max(prefill FLOPs / (rate x prefill_efficiency) + decode FLOPs / rate, bytes / bandwidth)
where bytes = weights + KV cache read and written. The constants come from calibrations already
fitted on real runs: step overhead from ITL at concurrency 1 (roofline.CALIBRATED_STEP_OVERHEAD_S),
prefill efficiency and the client-side fixed cost from TTFT at concurrency 1
(ttft.CALIBRATED_PREFILL). per_seq_overhead defaults to 0 and can be fitted with
fit_per_seq_overhead(): on the T4 the ITL gap grows with batch size, which the roofline does not
explain.

The client sees each token client_overhead_s after the step that produced it (HTTP, detokenizing,
streaming). In closed loop, a client sends its next request as soon as it sees the last token.

Assumptions (named, not measured):
- MAX_NUM_BATCHED_TOKENS = 2048: vLLM did not print its token budget in the T4 logs; 2048 is the
  compile range endpoint it did print (`compile_ranges_endpoints: [2048]`).
- MAX_NUM_SEQS = 256: matches the largest decode CUDA-graph batch in the same log.
- Block size 16 tokens (vLLM's default).
Not modeled: prefix caching (the harness sends fresh prompts), CUDA-graph padding, sampling cost
differences, speculative decoding.

    python -m inferscout.predictor.simulator --validate experiments/phase1/results/qwen2.5-0.5b_fp16_t4/requests.jsonl \
        --model Qwen2.5-0.5B-Instruct --gpu t4 --label fp16
"""

import argparse
import heapq
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

from inferscout.harness.client import RequestRecord, RunResult
from inferscout.harness.metrics import summarize
from inferscout.predictor.gpu import GPU, load_gpu
from inferscout.predictor.model import ModelArch, load_model
from inferscout.predictor.roofline import CALIBRATED_STEP_OVERHEAD_S, DEQUANT_COMPUTE_OVERHEAD, kv_capacity_tokens
from inferscout.predictor.ttft import CALIBRATED_PREFILL, CALIBRATED_PREFILL_SPLIT, PrefillCalibration

MAX_NUM_BATCHED_TOKENS = 2048  # ASSUMPTION, see module docstring
MAX_NUM_SEQS = 256  # ASSUMPTION, see module docstring
BLOCK_SIZE = 16

# Fitted with fit_per_seq_overhead() on the clean Phase 1 T4 runs (summary.jsonl rows with c > 1,
# using CostModel.calibrated("t4", label)). Reproduced from the committed data by
# tests/test_simulator.py. Each running sequence beyond the first adds this much to a step.
CALIBRATED_PER_SEQ_OVERHEAD_S = {
    ("t4", "fp16"): 0.000191,
    ("t4", "awq"): 0.000168,
}


@dataclass(frozen=True)
class EngineConfig:
    kv_capacity_tokens: int
    max_num_batched_tokens: int = MAX_NUM_BATCHED_TOKENS
    max_num_seqs: int = MAX_NUM_SEQS
    block_size: int = BLOCK_SIZE

    @property
    def num_blocks(self) -> int:
        return self.kv_capacity_tokens // self.block_size


@dataclass(frozen=True)
class CostModel:
    step_overhead_s: float = 0.0
    per_seq_overhead_s: float = 0.0
    prefill_efficiency: float = 1.0  # linear layers during prefill (and attention, unless set below)
    attention_efficiency: float | None = None  # prefill attention; None = prefill_efficiency
    client_overhead_s: float = 0.0
    dequant_overhead: float | None = None

    @classmethod
    def from_calibration(cls, step_overhead_s: float, cal: PrefillCalibration,
                         per_seq_overhead_s: float = 0.0) -> "CostModel":
        """The TTFT fit's fixed part minus the step overhead (which the simulator already charges
        on the GPU) becomes client-side latency."""
        return cls(step_overhead_s=step_overhead_s, per_seq_overhead_s=per_seq_overhead_s,
                   prefill_efficiency=cal.efficiency, attention_efficiency=cal.attention_efficiency,
                   client_overhead_s=max(0.0, cal.fixed_s - step_overhead_s))

    @classmethod
    def calibrated(cls, gpu_key: str, label: str, per_seq_overhead_s: float | None = None,
                   split_attention: bool = True) -> "CostModel":
        """Constants fitted on the real runs for (gpu, label), e.g. ("t4", "fp16").
        per_seq_overhead_s=None uses CALIBRATED_PER_SEQ_OVERHEAD_S (0 if there is none)."""
        if per_seq_overhead_s is None:
            per_seq_overhead_s = CALIBRATED_PER_SEQ_OVERHEAD_S.get((gpu_key, label), 0.0)
        table = CALIBRATED_PREFILL_SPLIT if split_attention else CALIBRATED_PREFILL
        return cls.from_calibration(CALIBRATED_STEP_OVERHEAD_S[(gpu_key, label)], table[(gpu_key, label)],
                                    per_seq_overhead_s)


@dataclass(frozen=True)
class SimRequest:
    index: int
    prompt_len: int
    output_len: int
    arrival_s: float | None = None  # open loop only


@dataclass
class _Seq:
    req: SimRequest
    send_s: float
    target: int = 0  # tokens to prefill: prompt (+ generated tokens after a preemption)
    prefilled: int = 0
    generated: int = 0
    blocks: int = 0
    order: int = 0
    token_times: list[float] = field(default_factory=list)
    preemptions: int = 0

    @property
    def context(self) -> int:
        return self.prefilled + (self.generated if self.prefilled >= self.target else 0)


@dataclass
class StepLog:
    t_start: float
    duration: float
    prefill_tokens: int
    decode_seqs: int
    running: int
    waiting: int
    kv_used_blocks: int


@dataclass
class SimResult:
    records: list[RequestRecord]
    steps: list[StepLog]
    preemptions: int
    wall_s: float
    concurrency: int | None
    kv_blocks: int = 1

    def summary(self) -> dict:
        run = RunResult(concurrency=self.concurrency or 0, wall_start=0.0, wall_end=self.wall_s, records=self.records)
        s = summarize(run)
        s.update({"source": "simulated", "preemptions": self.preemptions, "steps": len(self.steps),
                  "max_running": max((x.running for x in self.steps), default=0),
                  "max_waiting": max((x.waiting for x in self.steps), default=0),
                  "max_kv_used_fraction": max((x.kv_used_blocks for x in self.steps), default=0) / max(1, self.kv_blocks)})
        return s


def step_time(m: ModelArch, gpu: GPU, cost: CostModel, prefill_chunks: list[tuple[int, int, bool]],
              decode_contexts: list[int]) -> float:
    """prefill_chunks: (chunk tokens, context before the chunk, completes the prefill?);
    decode_contexts: context length of each decoding sequence."""
    rate = gpu.fp16_tflops * 1e12
    d = DEQUANT_COMPUTE_OVERHEAD if cost.dequant_overhead is None else cost.dequant_overhead
    factor = 1 + d if m.weight_bits < 16 else 1.0
    pf_tokens = sum(q for q, _, _ in prefill_chunks)
    pf_linear = m.matmul_flops(pf_tokens, sum(1 for *_, done in prefill_chunks if done))
    pf_attn = sum(m.attention_flops(q, q * c0 + q * (q + 1) // 2) for q, c0, _ in prefill_chunks)
    att_eff = cost.prefill_efficiency if cost.attention_efficiency is None else cost.attention_efficiency
    n_dec = len(decode_contexts)
    dec_flops = m.matmul_flops(n_dec, n_dec) + m.attention_flops(n_dec, sum(decode_contexts))
    kv_tokens = sum(c0 + q for q, c0, _ in prefill_chunks) + sum(c + 1 for c in decode_contexts)
    nbytes = m.bytes_read_per_decode_step + kv_tokens * m.kv_bytes_per_token
    compute = factor * (pf_linear / cost.prefill_efficiency + pf_attn / att_eff + dec_flops) / rate
    memory = nbytes / (gpu.bandwidth_gbps * 1e9)
    running = len(prefill_chunks) + n_dec
    return cost.step_overhead_s + cost.per_seq_overhead_s * max(0, running - 1) + max(compute, memory)


def simulate(m: ModelArch, gpu: GPU, requests: list[SimRequest], engine: EngineConfig, cost: CostModel,
             concurrency: int | None = None, max_steps: int = 5_000_000) -> SimResult:
    """Closed loop with `concurrency` clients (requests sent in index order), or open loop if
    concurrency is None (every request needs arrival_s)."""
    if concurrency is None and any(r.arrival_s is None for r in requests):
        raise ValueError("open loop needs arrival_s on every request")
    if concurrency is not None and concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    longest = max((r.prompt_len + r.output_len for r in requests), default=0)
    if math.ceil(longest / engine.block_size) > engine.num_blocks:
        raise ValueError(f"a request of {longest} tokens does not fit the KV cache ({engine.kv_capacity_tokens} tokens)")

    arrivals: list[tuple[float, int, SimRequest]] = []
    queue_iter = iter(sorted(requests, key=lambda r: r.index))
    if concurrency is None:
        for r in requests:
            heapq.heappush(arrivals, (r.arrival_s, r.index, r))
    else:
        for _ in range(concurrency):
            r = next(queue_iter, None)
            if r is not None:
                heapq.heappush(arrivals, (0.0, r.index, r))

    waiting: list[_Seq] = []
    running: list[_Seq] = []
    done: list[_Seq] = []
    free_blocks = engine.num_blocks
    t, order, preemptions = 0.0, 0, 0
    steps: list[StepLog] = []
    lat = cost.client_overhead_s

    def blocks_for(tokens: int) -> int:
        return math.ceil(tokens / engine.block_size)

    while arrivals or waiting or running:
        while arrivals and arrivals[0][0] <= t + 1e-12:
            send, _, r = heapq.heappop(arrivals)
            waiting.append(_Seq(req=r, send_s=send, target=r.prompt_len))
        if not waiting and not running:
            t = arrivals[0][0]
            continue
        if len(steps) >= max_steps:
            raise RuntimeError("simulation did not finish within max_steps")

        budget = engine.max_num_batched_tokens
        decode: list[_Seq] = []
        chunks: list[tuple[_Seq, int]] = []
        preempted_now = False
        # 1 + 2: running sequences, oldest first
        for s in sorted(running, key=lambda x: x.order):
            if s not in running:  # preempted earlier in this loop
                continue
            in_prefill = s.prefilled < s.target
            want = min(s.target - s.prefilled, budget) if in_prefill else 1
            if want <= 0:
                continue
            need = blocks_for(s.context + want) - s.blocks
            while need > free_blocks:
                victims = [v for v in running if v is not s]
                if not victims:
                    raise RuntimeError("one sequence does not fit the KV cache")
                v = max(victims, key=lambda x: x.order)
                running.remove(v)
                if v in decode:  # already scheduled this step: give its token back
                    decode.remove(v)
                    budget += 1
                budget += sum(q for x, q in chunks if x is v)
                chunks = [(x, q) for x, q in chunks if x is not v]
                free_blocks += v.blocks
                v.blocks, v.prefilled = 0, 0
                v.target = v.req.prompt_len + v.generated
                v.preemptions += 1
                preemptions += 1
                preempted_now = True
                waiting.insert(0, v)
            free_blocks -= need
            s.blocks += need
            budget -= want
            (chunks.append((s, want)) if in_prefill else decode.append(s))
        # 3: admit waiting requests (vLLM skips admission in a step that preempted)
        while not preempted_now and waiting and budget > 0 and len(running) < engine.max_num_seqs:
            s = waiting[0]
            want = min(s.target, budget)
            need = blocks_for(want)
            if need > free_blocks:
                break
            waiting.pop(0)
            free_blocks -= need
            s.blocks, s.order = need, order
            order += 1
            running.append(s)
            budget -= want
            chunks.append((s, want))

        if not chunks and not decode:
            raise RuntimeError("scheduler made no progress")
        pf = [(q, s.prefilled, s.prefilled + q >= s.target) for s, q in chunks]
        dt = step_time(m, gpu, cost, pf, [s.context for s in decode])
        steps.append(StepLog(t, dt, sum(q for _, q in chunks), len(decode), len(running), len(waiting),
                             engine.num_blocks - free_blocks))
        t += dt
        emitting = list(decode)
        for s, q in chunks:
            s.prefilled += q
            if s.prefilled >= s.target:
                emitting.append(s)
        for s in emitting:
            s.generated += 1
            s.token_times.append(t + lat)
            if s.generated >= s.req.output_len:
                running.remove(s)
                free_blocks += s.blocks
                s.blocks = 0
                done.append(s)
                if concurrency is not None:
                    r = next(queue_iter, None)
                    if r is not None:
                        heapq.heappush(arrivals, (t + lat, r.index, r))

    records = [RequestRecord(index=s.req.index, prompt_len=s.req.prompt_len, max_tokens=s.req.output_len,
                             start=s.send_s, chunk_times=s.token_times, end=s.token_times[-1],
                             output_tokens=s.generated) for s in sorted(done, key=lambda x: x.req.index)]
    wall = max((r.end for r in records), default=0.0)
    return SimResult(records=records, steps=steps, preemptions=preemptions, wall_s=wall, concurrency=concurrency,
                     kv_blocks=engine.num_blocks)


def engine_for(m: ModelArch, gpu: GPU, gpu_memory_utilization: float = 0.85, kv_capacity: int | None = None,
               **kw) -> EngineConfig:
    cap = kv_capacity if kv_capacity is not None else kv_capacity_tokens(m, gpu, gpu_memory_utilization)
    return EngineConfig(kv_capacity_tokens=cap, **kw)


def fit_per_seq_overhead(m: ModelArch, gpu: GPU, cost: CostModel,
                         measured: list[tuple[int, int, int, float]]) -> float:
    """Per running sequence overhead from measured (prompt_len, output_len, concurrency, itl_p50_s)
    rows with concurrency > 1: least squares through the origin of (measured ITL - modeled batch-c
    decode step without this term) against c - 1. The step overhead was fitted at concurrency 1,
    so the term is 0 there by construction. Returns 0 if no row has concurrency > 1."""
    base_cost = replace(cost, per_seq_overhead_s=0.0)
    xs, ys = [], []
    for p, n, c, itl in measured:
        if c <= 1:
            continue
        xs.append(c - 1)
        ys.append(itl - step_time(m, gpu, base_cost, [], [int(p + n / 2)] * c))
    if not xs:
        return 0.0
    return max(0.0, sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs))


def load_requests_jsonl(path: Path | str) -> dict[tuple[str, int], list[SimRequest]]:
    """Group a Phase 1 requests.jsonl by (workload, concurrency), keeping each request's real
    prompt length and max_tokens, so the simulator replays the exact lengths."""
    groups: dict[tuple[str, int], list[SimRequest]] = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r.get("workload", "?"), int(r["concurrency"]))
            groups.setdefault(key, []).append(SimRequest(index=int(r["index"]), prompt_len=int(r["prompt_len"]),
                                                         output_len=int(r.get("output_tokens") or r["max_tokens"])))
    return groups


def validate(path: Path | str, m: ModelArch, gpu: GPU, cost: CostModel, engine: EngineConfig,
             summary_path: Path | str | None = None) -> list[dict]:
    """Simulate every (workload, concurrency) group of a measured run and pair it with the measured
    summary row (from summary.jsonl next to requests.jsonl unless given)."""
    path = Path(path)
    summary_path = Path(summary_path) if summary_path else path.parent / "summary.jsonl"
    measured = {}
    with open(summary_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                measured[(r.get("workload"), r["concurrency"])] = r
    out = []
    for (wl, c), reqs in sorted(load_requests_jsonl(path).items(), key=lambda kv: (kv[0][0], kv[0][1])):
        sim = simulate(m, gpu, reqs, engine, cost, concurrency=c).summary()
        out.append({"workload": wl, "concurrency": c, "simulated": sim, "measured": measured.get((wl, c))})
    return out


ROWS = [("TTFT p50", ("ttft_s", "p50"), 1e3), ("TTFT p95", ("ttft_s", "p95"), 1e3),
        ("ITL p50", ("itl_s", "p50"), 1e3), ("ITL p95", ("itl_s", "p95"), 1e3),
        ("out tok/s", ("output_tokens_per_s",), 1)]


def _get(d, path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def validation_markdown(rows: list[dict]) -> tuple[str, dict]:
    head = "| workload | C | " + " | ".join(f"{n} sim / meas" for n, _, _ in ROWS) + " |"
    lines = [head, "|---|---|" + "---|" * len(ROWS)]
    errs: dict[str, list[float]] = {n: [] for n, _, _ in ROWS}
    for r in rows:
        cells = []
        for name, path, scale in ROWS:
            s, mm = _get(r["simulated"], path), _get(r["measured"], path) if r["measured"] else None
            if s is None or mm is None:
                cells.append("-")
                continue
            e = (s - mm) / mm
            errs[name].append(abs(e))
            fmt = "{:,.0f}" if scale == 1 else "{:.1f}"
            cells.append(f"{fmt.format(s * scale)} / {fmt.format(mm * scale)} ({100 * e:+.0f}%)")
        lines.append(f"| {r['workload']} | {r['concurrency']} | " + " | ".join(cells) + " |")
    mare = {k: sum(v) / len(v) for k, v in errs.items() if v}
    lines += ["", "Mean absolute relative error: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in mare.items())]
    return "\n".join(lines), mare


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--validate", type=Path, required=True, help="a Phase 1 requests.jsonl to replay")
    p.add_argument("--model", required=True)
    p.add_argument("--gpu", default="t4")
    p.add_argument("--label", required=True, help="calibration key, e.g. fp16 or awq")
    p.add_argument("--calibration-gpu", default="t4", help="GPU key of the calibration constants")
    p.add_argument("--per-seq-overhead-ms", type=float, help="default: the calibrated value for --label")
    p.add_argument("--fit-per-seq", action="store_true", help="fit the per-sequence overhead on this run's "
                   "summary (in-sample for ITL at concurrency > 1)")
    p.add_argument("--kv-capacity", type=int, help="KV cache tokens (vLLM prints it at startup)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-num-batched-tokens", type=int, default=MAX_NUM_BATCHED_TOKENS)
    p.add_argument("--single-efficiency", action="store_true", help="use the one-efficiency prefill "
                   "calibration instead of the split linear/attention one")
    a = p.parse_args(argv)
    m, gpu = load_model(a.model), load_gpu(a.gpu)
    given = None if a.per_seq_overhead_ms is None else a.per_seq_overhead_ms / 1e3
    cost = CostModel.calibrated(a.calibration_gpu, a.label, given, split_attention=not a.single_efficiency)
    note = f"per-seq overhead {1e3 * cost.per_seq_overhead_s:.3f} ms ({'given' if given is not None else 'calibrated'})"
    if a.fit_per_seq:
        summ = [json.loads(x) for x in (a.validate.parent / "summary.jsonl").read_text().splitlines() if x.strip()]
        from inferscout.predictor.error import mean_lengths
        ps = fit_per_seq_overhead(m, gpu, cost, [(*mean_lengths(r), r["concurrency"], r["itl_s"]["p50"]) for r in summ])
        cost = replace(cost, per_seq_overhead_s=ps)
        note = f"per-seq overhead {1e3 * ps:.3f} ms (fitted in-sample)"
    eng = engine_for(m, gpu, a.gpu_memory_utilization, a.kv_capacity, max_num_batched_tokens=a.max_num_batched_tokens)
    table, _ = validation_markdown(validate(a.validate, m, gpu, cost, eng))
    print(f"Simulated vs measured: {m.name} on {gpu.name} ({gpu.source}); step overhead "
          f"{1e3 * cost.step_overhead_s:.2f} ms, {note}, prefill efficiency {cost.prefill_efficiency:.3f} "
          f"(attention {cost.attention_efficiency or cost.prefill_efficiency:.4f}), "
          f"client overhead {1e3 * cost.client_overhead_s:.2f} ms, KV {eng.kv_capacity_tokens:,} tokens, "
          f"token budget {eng.max_num_batched_tokens}\n")
    print(table)


if __name__ == "__main__":
    main()

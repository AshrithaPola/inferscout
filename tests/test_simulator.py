"""Continuous-batching simulator. Toy setups use synthetic numbers; the validation tests replay the
committed real T4 runs."""

import json
from pathlib import Path

import pytest

from inferscout.predictor.error import mean_lengths
from inferscout.predictor.gpu import GPU, load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.simulator import (
    CALIBRATED_PER_SEQ_OVERHEAD_S,
    CostModel,
    EngineConfig,
    SimRequest,
    fit_per_seq_overhead,
    load_requests_jsonl,
    simulate,
    step_time,
    validate,
    validation_markdown,
)
from inferscout.predictor.simulator import main as sim_main
from inferscout.predictor.ttft import CALIBRATED_PREFILL_SPLIT, fit_prefill, ttft_samples

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/phase1/results"
M = load_model("Qwen2.5-0.5B-Instruct")
T4 = load_gpu("t4")
BIG = EngineConfig(kv_capacity_tokens=1_000_000)
FLAT = CostModel(step_overhead_s=0.002)  # synthetic


def reqs(n, p=100, o=10):
    return [SimRequest(i, p, o) for i in range(n)]


def test_single_request_timeline():
    r = simulate(M, T4, reqs(1, 100, 5), BIG, FLAT, concurrency=1)
    rec = r.records[0]
    assert len(rec.chunk_times) == 5 and rec.output_tokens == 5
    pf = step_time(M, T4, FLAT, [(100, 0, True)], [])
    assert rec.chunk_times[0] == pytest.approx(pf)  # first token at the end of the prefill step
    gaps = [b - a for a, b in zip(rec.chunk_times, rec.chunk_times[1:])]
    assert gaps[0] == pytest.approx(step_time(M, T4, FLAT, [], [101]))
    assert len(r.steps) == 5 and r.preemptions == 0


def test_client_overhead_shifts_tokens_not_gaps():
    a = simulate(M, T4, reqs(2), BIG, FLAT, concurrency=1).records
    b = simulate(M, T4, reqs(2), BIG, CostModel(step_overhead_s=0.002, client_overhead_s=0.01), concurrency=1).records
    assert b[0].chunk_times[0] - b[0].start == pytest.approx(a[0].chunk_times[0] - a[0].start + 0.01)
    # closed loop: the second request is sent when the client sees the first one's last token
    assert b[1].start == pytest.approx(b[0].end)


def test_closed_loop_keeps_concurrency_and_finishes_everything():
    r = simulate(M, T4, reqs(20), BIG, FLAT, concurrency=4)
    assert len(r.records) == 20
    assert max(s.running for s in r.steps) == 4
    assert all(s.waiting == 0 for s in r.steps)


def test_burst_start_queues_on_token_budget():
    eng = EngineConfig(kv_capacity_tokens=1_000_000, max_num_batched_tokens=256)
    r = simulate(M, T4, reqs(4, p=200, o=3), eng, FLAT, concurrency=4)
    ttft = sorted(x.chunk_times[0] - x.start for x in r.records)
    assert ttft[0] < ttft[-1]  # all four sent at t=0, only ~one prompt fits a step
    assert r.steps[0].prefill_tokens == 256  # chunked prefill fills the budget


def test_max_num_seqs_caps_the_batch():
    eng = EngineConfig(kv_capacity_tokens=1_000_000, max_num_seqs=2)
    r = simulate(M, T4, reqs(6), eng, FLAT, concurrency=6)
    assert max(s.running for s in r.steps) == 2
    assert max(s.waiting for s in r.steps) == 4


def test_kv_pressure_preempts_and_still_finishes():
    # synthetic: KV for 40 blocks of 16 tokens; 4 requests of 100 + 200 tokens can't all fit
    eng = EngineConfig(kv_capacity_tokens=640)
    r = simulate(M, T4, reqs(4, p=100, o=200), eng, FLAT, concurrency=4)
    assert r.preemptions > 0
    assert len(r.records) == 4 and all(x.output_tokens == 200 for x in r.records)
    assert max(s.kv_used_blocks for s in r.steps) <= eng.num_blocks
    assert r.summary()["max_kv_used_fraction"] <= 1.0


def test_preemption_hits_the_newest_sequence():
    # synthetic: room for ~1.5 requests; the older request must never be preempted, the newer one is
    eng = EngineConfig(kv_capacity_tokens=480)  # 30 blocks; each request needs up to 19
    r = simulate(M, T4, reqs(2, p=100, o=200), eng, FLAT, concurrency=2)
    assert r.preemptions > 0
    first, second = r.records
    assert first.end < second.end  # the older request runs straight through
    gaps = [b - a for a, b in zip(first.chunk_times, first.chunk_times[1:])]
    assert max(gaps) < 3 * min(gaps)  # no recompute stall for the older one


def test_resumed_sequence_does_not_double_count_generated_tokens():
    # synthetic. Regression: after a recompute preemption, `context` counted the generated tokens
    # twice (once in the new prefill target, once as generated), so a 300-token request claimed
    # 20 blocks and the run crashed with "one sequence does not fit" on a 20-block cache.
    r = simulate(M, T4, reqs(2, p=100, o=200), EngineConfig(kv_capacity_tokens=320), FLAT, concurrency=2)
    assert r.preemptions > 0 and all(x.output_tokens == 200 for x in r.records)


def test_random_small_caches_always_finish_within_capacity():
    import random
    rng = random.Random(7)  # synthetic configurations
    for _ in range(60):
        n, c = rng.randint(1, 6), rng.randint(1, 6)
        rs = [SimRequest(i, rng.randint(1, 150), rng.randint(1, 120)) for i in range(n)]
        longest = max(x.prompt_len + x.output_len for x in rs)
        cap = 16 * (-(-longest // 16) + rng.randint(0, 12))
        eng = EngineConfig(kv_capacity_tokens=cap, max_num_batched_tokens=rng.choice([32, 128, 2048]),
                           max_num_seqs=rng.randint(1, 8))
        res = simulate(M, T4, rs, eng, FLAT, concurrency=c)
        assert [x.output_tokens for x in res.records] == [x.output_len for x in rs]
        assert max(s.kv_used_blocks for s in res.steps) <= eng.num_blocks
        assert all(len(x.chunk_times) == x.output_tokens for x in res.records)


def test_request_too_large_for_kv():
    with pytest.raises(ValueError, match="does not fit"):
        simulate(M, T4, reqs(1, p=1000, o=100), EngineConfig(kv_capacity_tokens=512), FLAT, concurrency=1)


def test_open_loop_waits_for_arrivals():
    rs = [SimRequest(0, 100, 5, arrival_s=0.0), SimRequest(1, 100, 5, arrival_s=10.0)]
    r = simulate(M, T4, rs, BIG, FLAT, concurrency=None)
    assert r.records[1].start == 10.0 and r.records[1].chunk_times[0] > 10.0
    assert r.records[1].chunk_times[0] - 10.0 == pytest.approx(r.records[0].chunk_times[0])
    with pytest.raises(ValueError, match="arrival_s"):
        simulate(M, T4, reqs(1), BIG, FLAT, concurrency=None)


def test_per_seq_overhead_only_beyond_first():
    c = CostModel(step_overhead_s=0.002, per_seq_overhead_s=0.001)
    assert step_time(M, T4, c, [], [100]) == pytest.approx(step_time(M, T4, FLAT, [], [100]))
    assert step_time(M, T4, c, [], [100] * 5) == pytest.approx(step_time(M, T4, FLAT, [], [100] * 5) + 0.004)


def test_attention_efficiency_only_slows_attention():
    slow_att = CostModel(attention_efficiency=0.01)
    short = step_time(M, T4, slow_att, [(16, 0, True)], []) / step_time(M, T4, CostModel(), [(16, 0, True)], [])
    long = step_time(M, T4, slow_att, [(2000, 0, True)], []) / step_time(M, T4, CostModel(), [(2000, 0, True)], [])
    assert 1 <= short < long


def test_fit_per_seq_recovers_synthetic_value():
    cost = CostModel(step_overhead_s=0.002)
    truth = CostModel(step_overhead_s=0.002, per_seq_overhead_s=0.0003)
    rows = [(160, 192, c, step_time(M, T4, truth, [], [256] * c)) for c in (1, 4, 16, 32)]  # synthetic
    assert fit_per_seq_overhead(M, T4, cost, rows) == pytest.approx(0.0003)
    assert fit_per_seq_overhead(M, T4, cost, rows[:1]) == 0.0


@pytest.mark.parametrize("label, model", [("fp16", "Qwen2.5-0.5B-Instruct"), ("awq", "Qwen2.5-0.5B-Instruct-AWQ")])
def test_calibrated_constants_reproduce_from_committed_run(label, model):
    gpu = load_gpu(str(ROOT / "experiments/phase0/results/fingerprint_tesla_t4.json"))
    m = load_model(model)
    d = RUNS / f"qwen2.5-0.5b_{label}_t4"
    split = fit_prefill(m, gpu, ttft_samples(d / "requests.jsonl"), split_attention=True)
    ref = CALIBRATED_PREFILL_SPLIT[("t4", label)]
    assert split.fixed_s == pytest.approx(ref.fixed_s, abs=5e-6)
    assert split.attention_efficiency == pytest.approx(ref.attention_efficiency, abs=5e-5)
    assert split.residual_sd_s == pytest.approx(ref.residual_sd_s, abs=5e-5)
    rows = [json.loads(x) for x in (d / "summary.jsonl").read_text().splitlines() if x.strip()]
    fit = fit_per_seq_overhead(m, gpu, CostModel.calibrated("t4", label),
                               [(*mean_lengths(r), r["concurrency"], r["itl_s"]["p50"]) for r in rows])
    assert fit == pytest.approx(CALIBRATED_PER_SEQ_OVERHEAD_S[("t4", label)], abs=5e-7)


def test_replays_exact_lengths_from_requests_jsonl():
    groups = load_requests_jsonl(RUNS / "qwen2.5-0.5b_fp16_t4/requests.jsonl")
    assert set(groups) == {("chat", 1, None), ("chat", 4, None), ("chat", 16, None), ("rag", 1, None),
                           ("rag", 4, None), ("batch", 32, None)}
    assert len(groups[("chat", 1, None)]) == 64 and len(groups[("batch", 32, None)]) == 128
    assert all(r.arrival_s is None for g in groups.values() for r in g)


def test_out_of_sample_awq_validation():
    """Everything fitted on fp16, replayed on the real AWQ run. Bounds are loose on purpose: they
    catch a broken simulator, not a few points of drift. Values when written: TTFT p50 10%,
    TTFT p95 12%, ITL p50 9%, out tok/s 4%."""
    m = load_model("Qwen2.5-0.5B-Instruct-AWQ")
    rows = validate(RUNS / "qwen2.5-0.5b_awq_t4/requests.jsonl", m, T4, CostModel.calibrated("t4", "fp16"),
                    EngineConfig(kv_capacity_tokens=954_368))
    assert all(r["simulated"]["source"] == "simulated" and r["measured"] for r in rows)
    _, mare = validation_markdown(rows)
    assert mare["TTFT p50"] < 0.2 and mare["TTFT p95"] < 0.25 and mare["ITL p50"] < 0.2 and mare["out tok/s"] < 0.15


def test_cli_prints_table(capsys):
    sim_main(["--validate", str(RUNS / "qwen2.5-0.5b_fp16_t4/requests.jsonl"), "--model", "Qwen2.5-0.5B-Instruct",
              "--label", "fp16", "--kv-capacity", "913408"])
    out = capsys.readouterr().out
    assert "per-seq overhead 0.191 ms (calibrated)" in out and "| rag | 4 |" in out


def test_spec_gpu_works_without_fingerprint():
    spec = GPU(name="toy", fp16_tflops=10, bandwidth_gbps=100, total_memory_bytes=8 * 2**30, source="synthetic")
    r = simulate(M, spec, reqs(3), BIG, FLAT, concurrency=3)
    assert r.summary()["num_ok"] == 3

import asyncio
import shutil

import pytest

from inferscout.harness.client import RequestRecord, RunResult, run_load, send_request
from inferscout.harness.metrics import percentile, request_metrics, summarize
from inferscout.harness.workloads import (PROFILES, Request, generate_requests, max_model_len_needed,
                                          with_fresh_prompts)
from tests.fake_openai_server import FakeServer


# ---------- workloads ----------

def test_requests_are_deterministic_and_in_range():
    for p in PROFILES.values():
        a, b = generate_requests(p), generate_requests(p)
        assert a == b
        assert len(a) == p.num_requests
        assert all(p.prompt_tokens[0] <= r.prompt_len <= p.prompt_tokens[1] for r in a)
        assert all(p.output_tokens[0] <= r.max_tokens <= p.output_tokens[1] for r in a)
    assert generate_requests(PROFILES["chat"], seed=1) != generate_requests(PROFILES["chat"], seed=2)


def test_profiles_have_the_intended_shape():
    chat, rag, batch = PROFILES["chat"], PROFILES["rag"], PROFILES["batch"]
    assert rag.prompt_tokens[0] > chat.prompt_tokens[1]  # RAG prompts are longer than any chat prompt
    assert rag.output_tokens[1] < chat.output_tokens[0]  # ...with shorter answers
    assert batch.num_requests > chat.num_requests and min(batch.concurrency_levels) >= 16
    assert max_model_len_needed(rag) == 1536 + 64


# ---------- metrics, against hand-computed values ----------

def test_percentile_linear_interpolation():
    v = [10, 20, 30, 40, 50]
    assert percentile(v, 50) == 30
    assert percentile(v, 95) == pytest.approx(48.0)  # pos 3.8 -> 40 + 0.8*10
    assert percentile(v, 0) == 10 and percentile(v, 100) == 50
    assert percentile([7], 95) == 7
    assert percentile([4, 1, 3, 2], 50) == pytest.approx(2.5)  # unsorted input, pos 1.5
    assert percentile([], 50) is None


def make_record(i, start, chunks, end, tokens=None):
    return RequestRecord(index=i, prompt_len=100, max_tokens=len(chunks), start=start,
                         chunk_times=chunks, end=end, output_tokens=tokens)


def test_request_metrics_by_hand():
    # sent at 1.0, tokens at 1.2, 1.3, 1.5, 1.6, stream closed at 1.65
    m = request_metrics(make_record(0, 1.0, [1.2, 1.3, 1.5, 1.6], 1.65, tokens=4))
    assert m["ttft_s"] == pytest.approx(0.2)
    assert m["itl_s"] == pytest.approx([0.1, 0.2, 0.1])
    assert m["tpot_s"] == pytest.approx((1.6 - 1.2) / 3)  # 0.1333
    assert m["e2e_s"] == pytest.approx(0.65)


def test_summarize_by_hand():
    # Run from t=0 to t=2.0. Two good requests, one failed.
    r0 = make_record(0, 0.0, [0.5, 0.6, 0.7], 0.7)           # TTFT 0.5, ITL 0.1, 0.1
    r1 = make_record(1, 0.2, [0.4, 0.7, 1.0, 1.3, 1.6], 2.0)  # TTFT 0.2, ITL 0.3 x4
    bad = RequestRecord(index=2, prompt_len=50, max_tokens=3, start=0.1, end=0.2, error="HTTP 500: boom")
    s = summarize(RunResult(concurrency=2, wall_start=0.0, wall_end=2.0, records=[r0, r1, bad]), 123)

    assert (s["num_ok"], s["num_errors"]) == (2, 1)
    assert s["errors"] == ["HTTP 500: boom"]
    assert s["ttft_s"]["mean"] == pytest.approx(0.35)
    assert s["ttft_s"]["p50"] == pytest.approx(0.35)  # 0.2 and 0.5 -> midpoint
    assert s["ttft_s"]["p95"] == pytest.approx(0.485)  # 0.2 + 0.95*0.3
    # Pooled ITL: [0.1, 0.1, 0.3, 0.3, 0.3, 0.3] -> p50 at pos 2.5 = 0.3; p95 at pos 4.75 = 0.3
    assert s["itl_s"]["p50"] == pytest.approx(0.3)
    assert s["itl_s"]["mean"] == pytest.approx(1.4 / 6)
    assert s["tpot_s"]["p50"] == pytest.approx(0.2)  # per-request 0.1 and 0.3
    assert s["e2e_s"]["max"] == pytest.approx(1.8)  # r1: 2.0 - 0.2
    assert s["output_tokens_total"] == 8
    assert s["output_tokens_per_s"] == pytest.approx(4.0)  # 8 tokens / 2.0 s
    assert s["total_tokens_per_s"] == pytest.approx((8 + 200) / 2.0)
    assert s["requests_per_s"] == pytest.approx(1.0)
    assert s["peak_gpu_memory_bytes"] == 123
    assert s["requests_chunks_ne_tokens"] == 0


def test_usage_count_overrides_chunk_count():
    m = request_metrics(make_record(0, 0.0, [0.1, 0.2], 0.2, tokens=4))  # 2 chunks carrying 4 tokens
    assert m["output_tokens"] == 4 and m["chunks"] == 2
    assert m["tpot_s"] == pytest.approx(0.1 / 3)


# ---------- client + metrics end to end against the fake server ----------

def test_single_request_timing_matches_server_delays():
    async def go():
        async with FakeServer(ttft_s=0.10, itl_s=0.02) as srv:
            rec = await send_request(srv.base_url, "fake", Request(0, [1, 2, 3], max_tokens=6))
            return rec, srv.bodies[0]
    rec, body = asyncio.run(go())
    assert rec.ok, rec.error
    assert body["stream"] is True and body["ignore_eos"] is True and body["prompt"] == [1, 2, 3]
    m = request_metrics(rec)
    assert m["output_tokens"] == 6 and m["chunks"] == 6
    assert 0.09 <= m["ttft_s"] < 0.20
    assert all(0.015 <= g < 0.08 for g in m["itl_s"])
    assert m["e2e_s"] >= 0.10 + 5 * 0.02 - 0.01


def test_concurrency_limit_and_throughput():
    reqs = [Request(i, [5] * 10, max_tokens=5) for i in range(12)]

    async def go():
        async with FakeServer(ttft_s=0.05, itl_s=0.01) as srv:
            run = await run_load(srv.base_url, "fake", reqs, concurrency=4)
            return run, srv.peak_in_flight
    run, peak = asyncio.run(go())
    assert peak == 4
    s = summarize(run)
    assert s["num_ok"] == 12 and s["output_tokens_total"] == 60
    # Each request takes ~0.05 + 4*0.01 = 0.09 s; 12 requests / 4 workers = 3 rounds ~ 0.27 s.
    assert 0.25 <= s["wall_time_s"] < 0.8
    assert s["output_tokens_per_s"] == pytest.approx(60 / s["wall_time_s"])
    assert [r.index for r in run.records] == list(range(12))


def test_concurrency_one_is_sequential():
    reqs = [Request(i, [5], max_tokens=2) for i in range(3)]

    async def go():
        async with FakeServer(ttft_s=0.02, itl_s=0.01) as srv:
            run = await run_load(srv.base_url, "fake", reqs, concurrency=1)
            return run, srv.peak_in_flight
    run, peak = asyncio.run(go())
    assert peak == 1
    for a, b in zip(run.records, run.records[1:]):
        assert b.start >= a.end  # next request only after the previous finished


def test_multi_token_chunks_are_flagged():
    async def go():
        async with FakeServer(ttft_s=0.01, itl_s=0.01, tokens_per_chunk=2) as srv:
            return await run_load(srv.base_url, "fake", [Request(0, [1], max_tokens=6)], concurrency=1)
    s = summarize(asyncio.run(go()))
    assert s["output_tokens_total"] == 6  # from usage, not the 3 chunks
    assert s["requests_chunks_ne_tokens"] == 1


def test_no_usage_falls_back_to_chunk_count():
    async def go():
        async with FakeServer(ttft_s=0.01, itl_s=0.01, usage=False) as srv:
            return await send_request(srv.base_url, "fake", Request(0, [1], max_tokens=4))
    rec = asyncio.run(go())
    assert rec.output_tokens is None and request_metrics(rec)["output_tokens"] == 4


def test_http_error_is_recorded_not_raised():
    async def go():
        async with FakeServer(status=400) as srv:
            return await run_load(srv.base_url, "fake", [Request(0, [1], max_tokens=4)], concurrency=1)
    s = summarize(asyncio.run(go()))
    assert s["num_errors"] == 1 and s["errors"][0].startswith("HTTP 400")
    assert s["ttft_s"]["p50"] is None


def test_connection_refused_is_recorded():
    rec = asyncio.run(send_request("http://127.0.0.1:1", "fake", Request(0, [1], max_tokens=1)))
    assert not rec.ok and rec.error


def test_timeout_is_recorded():
    async def go():
        async with FakeServer(ttft_s=1.0) as srv:
            return await send_request(srv.base_url, "fake", Request(0, [1], max_tokens=2), timeout_s=0.1)
    rec = asyncio.run(go())
    assert rec.error and rec.error.startswith("timeout")


def test_sweep_writes_summary_and_requests(tmp_path):
    import json

    from inferscout.harness.run import sweep

    async def go():
        async with FakeServer(ttft_s=0.005, itl_s=0.001) as srv:
            return await sweep(srv.base_url, "fake", "rag", [1, 2], num_requests=3, warmup=1,
                               out_dir=tmp_path, label="test")
    summaries = asyncio.run(go())
    assert [s["concurrency"] for s in summaries] == [1, 2]
    lines = [json.loads(l) for l in (tmp_path / "summary.jsonl").read_text().splitlines()]
    assert [l["concurrency"] for l in lines] == [1, 2] and lines[0]["label"] == "test"
    if shutil.which("nvidia-smi") is None:
        assert lines[0]["peak_gpu_memory_bytes"] is None
    reqs = [json.loads(l) for l in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert len(reqs) == 6 and all(r["chunk_times"][0] >= r["start"] >= 0 for r in reqs)


def test_text_prompt_uses_chat_endpoint_and_captures_text():
    async def go():
        async with FakeServer(ttft_s=0.005, itl_s=0.001, responder=lambda b: "The answer is 42.") as srv:
            rec = await send_request(srv.base_url, "fake", Request(0, [], 64, prompt_text="6 times 7?"))
            return rec, srv.bodies[0], srv.paths[0]
    rec, body, path = asyncio.run(go())
    assert rec.ok, rec.error
    assert path == "/v1/chat/completions"
    assert body["messages"] == [{"role": "user", "content": "6 times 7?"}]
    assert "ignore_eos" not in body and "prompt" not in body
    assert rec.text == "The answer is 42."
    assert len(rec.chunk_times) == 4


def test_token_prompt_still_uses_completions_and_captures_text():
    async def go():
        async with FakeServer(ttft_s=0.005, itl_s=0.001) as srv:
            rec = await send_request(srv.base_url, "fake", Request(0, [1, 2], 3))
            return rec, srv.paths[0]
    rec, path = asyncio.run(go())
    assert path == "/v1/completions" and rec.text == " tok tok tok"


def test_warmup_runs_before_every_level_and_is_not_measured(tmp_path):
    import json

    from inferscout.harness.run import sweep

    async def go():
        async with FakeServer(ttft_s=0.002, itl_s=0.0005) as srv:
            s = await sweep(srv.base_url, "fake", "rag", [1, 3], num_requests=5, warmup=2, out_dir=tmp_path)
            return s, srv.bodies, srv.peak_in_flight
    summaries, bodies, peak = asyncio.run(go())
    assert len(bodies) == 2 * (2 + 5)  # per level: 2 warm-up + 5 measured
    assert [s["num_requests"] for s in summaries] == [5, 5]  # warm-up not in the measured numbers
    assert all(s["warmup_requests"] == 2 for s in summaries)
    reqs = (tmp_path / "requests.jsonl").read_text().splitlines()
    assert len(reqs) == 10 and all(json.loads(r)["concurrency"] in (1, 3) for r in reqs)


def test_fresh_prompts_keep_lengths_and_are_deterministic():
    base = generate_requests(PROFILES["rag"], 6)
    a, b = with_fresh_prompts(base, "x"), with_fresh_prompts(base, "x")
    other = with_fresh_prompts(base, "y")
    assert a == b  # same salt, same prompts
    assert [(r.index, r.prompt_len, r.max_tokens) for r in a] == [(r.index, r.prompt_len, r.max_tokens) for r in base]
    # every prompt differs from its counterparts already in the first token block, so no prefix-cache hit
    for r0, r1, r2 in zip(base, a, other):
        assert len({tuple(r.prompt_token_ids[:16]) for r in (r0, r1, r2)}) == 3
    text = Request(0, [], 8, prompt_text="hi")
    assert with_fresh_prompts([text], "x") == [text]


def test_sweep_never_repeats_a_prompt(tmp_path):
    # vLLM's prefix cache made repeated prompts look ~6x faster to prefill in the first T4 run.
    from inferscout.harness.run import sweep

    async def go():
        async with FakeServer(ttft_s=0.001, itl_s=0.0005) as srv:
            s = await sweep(srv.base_url, "fake", "rag", [1, 2, 4], num_requests=4, warmup=2)
            return s, srv.bodies
    summaries, bodies = asyncio.run(go())
    prompts = [tuple(b["prompt"]) for b in bodies]
    assert len(prompts) == 3 * (2 + 4) and len(set(prompts)) == len(prompts)
    assert all(s["prompts_fresh_per_level"] for s in summaries)
    # lengths are the same at every level, so levels stay comparable
    lens = [len(p) for p in prompts]
    assert lens[2:6] == lens[8:12] == lens[14:18]

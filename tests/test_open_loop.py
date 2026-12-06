"""Open-loop (Poisson) traffic: schedule, client, sweep, and the simulator's matching modes.
All timings here come from a local fake server or are synthetic."""

import asyncio
import json
import math

import pytest

from inferscout.harness.client import RequestRecord, max_in_flight, run_open_loop
from inferscout.harness.metrics import is_closed_loop, summarize
from inferscout.harness.workloads import PROFILES, Request, generate_requests, poisson_arrivals
from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.simulator import (CostModel, EngineConfig, load_requests_jsonl, predict_levels,
                                            prediction_markdown, validate)
from inferscout.predictor.simulator import main as sim_main
from tests.fake_openai_server import FakeServer


def test_poisson_schedule_is_deterministic_and_has_the_right_mean():
    a = poisson_arrivals(5000, 4.0, seed=1)
    assert a == poisson_arrivals(5000, 4, seed=1)  # int and float rates give the same schedule
    assert a != poisson_arrivals(5000, 4.0, seed=2)
    assert a[0] == 0.0 and all(y > x for x, y in zip(a, a[1:]))
    gaps = [y - x for x, y in zip(a, a[1:])]
    mean = sum(gaps) / len(gaps)
    assert mean == pytest.approx(0.25, rel=0.05)
    # exponential gaps: standard deviation equals the mean
    sd = math.sqrt(sum((g - mean) ** 2 for g in gaps) / len(gaps))
    assert sd == pytest.approx(mean, rel=0.08)
    with pytest.raises(ValueError):
        poisson_arrivals(3, 0)


def test_max_in_flight_by_hand():
    recs = [RequestRecord(0, 1, 1, start=0.0, chunk_times=[0.5], end=1.0),
            RequestRecord(1, 1, 1, start=0.2, chunk_times=[0.6], end=0.7),
            RequestRecord(2, 1, 1, start=0.8, chunk_times=[0.9], end=1.2),
            RequestRecord(3, 1, 1, start=1.0, chunk_times=[1.1], end=1.3)]  # starts as #0 ends
    assert max_in_flight(recs) == 2
    assert max_in_flight([]) == 0


def test_open_loop_sends_on_schedule_without_waiting():
    reqs = [Request(i, [5] * 10, max_tokens=5) for i in range(6)]
    times = [0.0, 0.01, 0.02, 0.03, 0.2, 0.21]

    async def go():
        # each request takes ~0.05 + 4 x 0.02 = 0.13 s, longer than the gaps: closed loop would serialize
        async with FakeServer(ttft_s=0.05, itl_s=0.02) as srv:
            run = await run_open_loop(srv.base_url, "fake", reqs, times)
            return run, srv.peak_in_flight
    run, peak = asyncio.run(go())
    assert run.concurrency == 0 and all(r.ok for r in run.records)
    assert peak >= 4  # the first four overlap
    for r, t in zip(run.records, times):
        assert r.start - run.wall_start == pytest.approx(t, abs=0.03)
    assert max_in_flight(run.records) >= 4
    with pytest.raises(ValueError):
        asyncio.run(run_open_loop("http://127.0.0.1:1", "fake", reqs, times[:2]))


def test_open_loop_sweep_writes_rows_that_closed_loop_tools_skip(tmp_path):
    from inferscout.harness.run import sweep_open_loop

    async def go():
        async with FakeServer(ttft_s=0.003, itl_s=0.001) as srv:
            return await sweep_open_loop(srv.base_url, "fake", "rag", [50.0, 100.0], num_requests=6, warmup=1,
                                         out_dir=tmp_path, label="test")
    summaries = asyncio.run(go())
    assert [s["arrival_rate_rps"] for s in summaries] == [50.0, 100.0]
    assert all(s["traffic"] == "poisson" and s["concurrency"] == 0 and s["max_in_flight"] >= 1 for s in summaries)
    assert summaries[0]["offered_rps"] > 0
    rows = [json.loads(x) for x in (tmp_path / "summary.jsonl").read_text().splitlines()]
    assert not any(is_closed_loop(r) for r in rows)
    reqs = [json.loads(x) for x in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert len(reqs) == 12 and {r["arrival_rate_rps"] for r in reqs} == {50.0, 100.0}
    # prompts differ between levels (no prefix-cache hits), lengths are the same
    by_level = {}
    for r in reqs:
        by_level.setdefault(r["arrival_rate_rps"], []).append(r["prompt_len"])
    assert by_level[50.0] == by_level[100.0]
    # the simulator groups open-loop rows by rate and uses the recorded send times as arrivals
    groups = load_requests_jsonl(tmp_path / "requests.jsonl")
    assert set(groups) == {("rag", 0, 50.0), ("rag", 0, 100.0)}
    assert all(r.arrival_s is not None for g in groups.values() for r in g)
    out = validate(tmp_path / "requests.jsonl", load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4"),
                   CostModel.calibrated("t4", "fp16"), EngineConfig(kv_capacity_tokens=900_000))
    assert len(out) == 2 and all(o["measured"] is not None for o in out)


def test_harness_cli_rejects_both_modes_and_bad_rates(capsys):
    from inferscout.harness.run import main
    with pytest.raises(SystemExit):
        main(["--model", "x", "--workload", "chat", "--concurrency", "1", "--arrival-rate", "1"])
    with pytest.raises(SystemExit):
        main(["--model", "x", "--workload", "chat", "--arrival-rate", "0"])


def test_summary_of_open_loop_run_counts_wall_time_from_first_send():
    recs = [RequestRecord(0, 10, 2, start=0.0, chunk_times=[0.1, 0.2], end=0.2, output_tokens=2),
            RequestRecord(1, 10, 2, start=1.0, chunk_times=[1.1, 1.2], end=1.2, output_tokens=2)]
    from inferscout.harness.client import RunResult
    s = summarize(RunResult(concurrency=0, wall_start=0.0, wall_end=1.2, records=recs))
    assert s["output_tokens_per_s"] == pytest.approx(4 / 1.2)


def test_predict_levels_uses_the_harness_schedule():
    m, gpu = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    rows = predict_levels(m, gpu, CostModel.calibrated("t4", "fp16"), EngineConfig(kv_capacity_tokens=900_000),
                          "rag", arrival_rates=[0.5, 4.0], concurrency=[2], num_requests=24)
    assert [r["arrival_rate_rps"] for r in rows] == [0.5, 4.0, None]
    assert all(r["simulated"]["num_ok"] == 24 for r in rows)
    # more load, more waiting: TTFT p95 at 4 req/s is above 0.5 req/s
    assert rows[1]["simulated"]["ttft_s"]["p95"] > rows[0]["simulated"]["ttft_s"]["p95"]
    lens = [r.prompt_len for r in generate_requests(PROFILES["rag"], 24)]
    assert rows[0]["simulated"]["prompt_tokens_total"] == sum(lens)
    md = prediction_markdown(rows)
    assert "| rag | 0.5 req/s |" in md and "| rag | 2 |" in md


def test_simulator_predict_cli_writes_json(tmp_path, capsys):
    out = tmp_path / "p.json"
    sim_main(["--workload", "chat", "--arrival-rate", "2", "--num-requests", "16", "--model", "Qwen2.5-0.5B-Instruct",
              "--label", "fp16", "--json", str(out)])
    text = capsys.readouterr().out
    assert "PREDICTION (not measured)" in text
    data = json.loads(out.read_text())
    assert data["source"].startswith("prediction") and data["levels"][0]["arrival_rate_rps"] == 2.0
    with pytest.raises(SystemExit):
        sim_main(["--workload", "chat", "--model", "Qwen2.5-0.5B-Instruct", "--label", "fp16"])


def test_committed_predictions_match_the_simulator():
    """The predictions on record must be what the committed simulator produces, so a later code
    change can't silently move them. If this fails after an intentional model change, regenerate
    them only before the run they predict, never after."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "experiments/phase1/predictions"
    m, gpu = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    for name, wl, rates, n in (("poisson_chat_fp16_t4.json", "chat", [2.0, 8.0, 14.0], 256),
                               ("poisson_rag_fp16_t4.json", "rag", [1.0, 2.0, 3.0, 4.0], 128)):
        saved = json.loads((root / name).read_text())
        assert saved["source"] == "prediction (simulator), not measured"
        rows = predict_levels(m, gpu, CostModel.calibrated("t4", "fp16"), EngineConfig(kv_capacity_tokens=913_408),
                              wl, arrival_rates=rates, num_requests=n)
        for got, ref in zip(rows, saved["levels"]):
            assert got["simulated"]["ttft_s"]["p95"] == pytest.approx(ref["simulated"]["ttft_s"]["p95"], rel=1e-9)
            assert got["simulated"]["output_tokens_per_s"] == pytest.approx(ref["simulated"]["output_tokens_per_s"],
                                                                            rel=1e-9)

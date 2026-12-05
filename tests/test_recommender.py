"""Phase 4 recommender. All measurements and prices here are synthetic."""

import asyncio
import json
import math

import pytest

from inferscout.predictor.gpu import load_gpu
from inferscout.predictor.model import load_model
from inferscout.predictor.roofline import predict
from inferscout.recommender.evaluators import HarnessEvaluator, ResultsEvaluator, SyntheticEvaluator
from inferscout.recommender.pricing import (Prices, api_cost_per_request, break_even,
                                            cost_per_million_output_tokens)
from inferscout.recommender.recommend import ROOT, recommend, to_markdown
from inferscout.recommender.recommend import main as recommend_main
from inferscout.recommender.search import Candidate, Constraints, Workload, quality_ok, search, violations
from tests.fake_openai_server import FakeServer

PRICES = Prices.load(ROOT / "data/pricing/synthetic_example_prices.json")
CHAT = Workload("chat", 160, 192)


# ---------- pricing, by hand ----------

def test_price_file_is_labeled_synthetic():
    assert PRICES.source == "synthetic" and PRICES.gpu_hourly("T4") == 0.35 and PRICES.gpu_hourly("l4-spec") == 0.80
    with pytest.raises(KeyError):
        PRICES.gpu_hourly("h100")


def test_cost_per_million_by_hand():
    assert cost_per_million_output_tokens(0.35, 1000) == pytest.approx(0.35 / 3.6)  # $0.0972
    assert cost_per_million_output_tokens(0.35, 0) == math.inf


def test_break_even_by_hand():
    assert api_cost_per_request(PRICES, 200, 200) == pytest.approx(0.00015)
    r = break_even(PRICES, "t4", requests_per_s_capacity=10, prompt_tokens=200, output_tokens=200)
    assert r["selfhost_monthly_usd"] == pytest.approx(255.5)
    assert r["break_even_requests_per_month"] == pytest.approx(1_703_333.33, rel=1e-6)
    assert r["capacity_requests_per_month"] == 26_280_000
    assert r["break_even_reachable_on_one_gpu"] and r["price_source"] == "synthetic"


def test_break_even_unreachable():
    r = break_even(PRICES, "t4", requests_per_s_capacity=0.1, prompt_tokens=200, output_tokens=200)
    assert not r["break_even_reachable_on_one_gpu"] and "never breaks even" in r["statement"]


# ---------- constraints and quality gate ----------

def test_violations():
    c = Constraints(ttft_p95_max_s=0.1, itl_p95_max_s=0.02, min_output_tokens_per_s=100)
    assert violations({"ttft_p95_s": 0.05, "itl_p95_s": 0.01, "output_tokens_per_s": 150}, c) == []
    assert len(violations({"ttft_p95_s": 0.2, "itl_p95_s": 0.03, "output_tokens_per_s": 50}, c)) == 3


def test_quality_gate():
    q = {"a": "pass", "b": "pass (inconclusive)", "c": "fail", "d": "fail (inconclusive)"}
    c = Constraints()
    assert quality_ok("a", q, c)[0] and quality_ok("b", q, c)[0]
    assert not quality_ok("c", q, c)[0] and not quality_ok("d", q, c)[0] and not quality_ok("x", q, c)[0]
    assert not quality_ok("b", q, Constraints(allow_inconclusive_quality=False))[0]
    assert quality_ok("x", q, Constraints(allow_missing_quality=True))[0]


# ---------- search mechanics with a scripted evaluator ----------

class Scripted:
    """Fixed throughput per candidate key (synthetic); records every call."""

    def __init__(self, tok_s: dict[str, float], ttft=0.01, itl=0.005):
        self.tok_s, self.ttft, self.itl, self.calls = tok_s, ttft, itl, []

    def evaluate(self, cand, workload, n):
        self.calls.append((cand.key(), n))
        return {"source": "synthetic", "ttft_p95_s": self.ttft, "itl_p95_s": self.itl,
                "output_tokens_per_s": self.tok_s[cand.key()], "gpu_seconds": n * 0.5}


def eight_candidates():
    return [Candidate("Qwen2.5-0.5B-Instruct", "t4", c) for c in (1, 2, 4, 8, 16, 32, 64, 128)]


def test_successive_halving_schedule_and_winner():
    cands = eight_candidates()
    ev = Scripted({c.key(): 100.0 * (i + 1) for i, c in enumerate(cands)})  # higher concurrency = more tok/s
    q = {"Qwen2.5-0.5B-Instruct": "pass"}
    best, m, log = search(cands, CHAT, Constraints(), PRICES, ev, q, eta=2, start_requests=16, max_requests_per_config=128)
    assert best == cands[-1]
    # 8 x 16, 4 x 32, 2 x 64, 1 x 128 = 512 requests (docstring example)
    assert [r["requests_per_config"] for r in log.rounds] == [16, 32, 64, 128]
    assert log.requests_sent == 512 and log.gpu_seconds == pytest.approx(256)
    assert [k for k, n in ev.calls if n == 32] == [c.key() for c in cands[4:]][::-1]


def test_predictor_pruning_only_drops_impossible_configs():
    cands = eight_candidates()
    ev = SyntheticEvaluator()
    c = Constraints(min_output_tokens_per_s=1000)
    best, m, log = search(cands, CHAT, c, PRICES, ev, {"Qwen2.5-0.5B-Instruct": "pass"})
    m05, t4 = load_model("Qwen2.5-0.5B-Instruct"), load_gpu("t4")
    impossible = {x.key() for x in cands if predict(m05, t4, 160, 192, x.concurrency).output_tokens_per_s < 1000}
    assert impossible == {cands[0].key(), cands[1].key(), cands[2].key()}  # c = 1, 2, 4 (ceilings 244 / 482 / 945 tok/s)
    assert set(log.pruned) == impossible
    assert not impossible & {k for k, _ in ev.calls}  # no GPU time spent on pruned configs


def test_quality_and_hourly_budget_drop_before_measuring():
    cands = [Candidate("Qwen2.5-0.5B-Instruct-GPTQ-Int4", "t4", 16), Candidate("Qwen2.5-0.5B-Instruct", "l4", 16),
             Candidate("Qwen2.5-0.5B-Instruct", "t4", 16)]
    ev = SyntheticEvaluator()
    q = {"Qwen2.5-0.5B-Instruct-GPTQ-Int4": "fail", "Qwen2.5-0.5B-Instruct": "pass"}
    best, _, log = search(cands, CHAT, Constraints(max_gpu_hourly_usd=0.5), PRICES, ev, q)
    assert best == cands[2]
    assert list(log.quality_dropped) == [cands[0].key()] and list(log.budget_dropped) == [cands[1].key()]
    assert {k for k, _ in ev.calls} == {cands[2].key()}


def test_no_feasible_config():
    best, m, log = search(eight_candidates()[:2], CHAT, Constraints(itl_p95_max_s=1e-6), PRICES,
                          SyntheticEvaluator(), {"Qwen2.5-0.5B-Instruct": "pass"})
    assert best is None and len(log.pruned) == 2  # even the roofline floor is above 1 microsecond


def test_gpu_time_budget_stops_search():
    cands = eight_candidates()
    ev = Scripted({c.key(): 100.0 * (i + 1) for i, c in enumerate(cands)})
    best, _, log = search(cands, CHAT, Constraints(), PRICES, ev, {"Qwen2.5-0.5B-Instruct": "pass"},
                          start_requests=16, max_gpu_seconds=20)  # each call costs 8 s
    assert log.stopped_by_budget and len(ev.calls) == 3 and best is not None


# ---------- evaluators ----------

def test_synthetic_evaluator_labels_source():
    m = SyntheticEvaluator().evaluate(Candidate("Qwen2.5-0.5B-Instruct", "t4", 4), CHAT, 10)
    assert m["source"] == "synthetic" and m["output_tokens_per_s"] > 0


def test_results_evaluator_from_synthetic_file(tmp_path):
    f = tmp_path / "synthetic_summary.jsonl"
    rows = [{"source": "synthetic", "workload": "chat", "concurrency": c, "num_ok": 5, "ttft_s": {"p95": 0.05},
             "itl_s": {"p95": 0.01}, "output_tokens_per_s": 100.0 * c} for c in (1, 4)]
    rows.append({**rows[0], "workload": "rag"})
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ev = ResultsEvaluator.from_files({("Qwen2.5-0.5B-Instruct", "t4"): f}, "chat")
    assert ev.evaluate(Candidate("Qwen2.5-0.5B-Instruct", "t4", 4), CHAT, 1)["output_tokens_per_s"] == 400
    assert ev.evaluate(Candidate("Qwen2.5-0.5B-Instruct", "t4", 8), CHAT, 1)["source"] == "missing"


def test_harness_evaluator_against_fake_server():
    async def go():
        async with FakeServer(ttft_s=0.005, itl_s=0.001) as srv:
            ev = HarnessEvaluator({("Qwen2.5-0.5B-Instruct", "t4"): srv.base_url})
            m = await asyncio.to_thread(ev.evaluate, Candidate("Qwen2.5-0.5B-Instruct", "t4", 2), Workload("w", 8, 5), 4)
            return m, srv.bodies
    m, bodies = asyncio.run(go())
    assert m["source"] == "measured" and m["output_tokens_per_s"] > 0 and len(bodies) == 4
    assert bodies[0]["model"] == "Qwen/Qwen2.5-0.5B-Instruct" and len(bodies[0]["prompt"]) == 8


# ---------- end to end on the synthetic example spec ----------

def test_recommend_example_spec(capsys):
    spec = json.loads((ROOT / "examples/recommend_synthetic.json").read_text())
    r = recommend(spec)
    rec = r["recommendation"]
    assert rec is not None and rec["measured"]["source"] == "synthetic"
    assert rec["candidate"]["model"] != "Qwen2.5-0.5B-Instruct-GPTQ-Int4"  # failed the quality gate
    assert rec["explanations"] and rec["break_even"]["price_source"] == "synthetic"
    md = to_markdown(r)
    assert "SYNTHETIC" in md and "## Why" in md and "Pruned by predictor" in md
    assert recommend_main([str(ROOT / "examples/recommend_synthetic.json")]) == 0
    assert "Recommendation: chat" in capsys.readouterr().out

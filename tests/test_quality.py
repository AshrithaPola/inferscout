"""Phase 2 quality eval. All model outputs here are synthetic (scripted by the tests)."""

import asyncio
import json

import pytest

from inferscout.quality.compare import compare
from inferscout.quality.compare import main as compare_main
from inferscout.quality.data import DEFAULT_DATA, EvalItem, load_items
from inferscout.quality.runner import main as runner_main
from inferscout.quality.runner import run_eval, summarize_items
from inferscout.quality.scoring import extract_answer, is_correct, normalize_number
from inferscout.quality.stats import mcnemar_exact_p, paired_diff_interval, wilson_interval
from tests.fake_openai_server import FakeServer


# ---------- data ----------

def test_committed_gsm8k_sample():
    items = load_items(DEFAULT_DATA)
    assert len(items) == 200
    assert all(i.id.startswith("gsm8k-test-") and normalize_number(i.answer) is not None for i in items)
    assert "Answer: <number>" in items[0].prompt() and items[0].question in items[0].prompt()
    assert len(load_items(DEFAULT_DATA, limit=5)) == 5


def test_duplicate_ids_rejected(tmp_path):
    p = tmp_path / "dup.jsonl"
    p.write_text('{"id": "a", "question": "q", "answer": "1"}\n' * 2)
    with pytest.raises(ValueError):
        load_items(p)


# ---------- scoring ----------

@pytest.mark.parametrize("text, expected", [
    ("3 + 4 = 7.\nAnswer: 7", "7"),
    ("First 12, then 5.\nAnswer: $1,250", "$1,250"),
    ("The answer is 18.", "18"),
    ("Answer: **42**", "42"),
    ("blah\n#### 18", "18"),
    ("so \\boxed{256}", "256"),
    ("He has 5 apples and buys 3, so 8", "8"),  # fallback: last number
    ("Answer: 3 ... wait, recompute. Answer: 4", "4"),  # last explicit answer wins
    ("no digits here", None),
    ("Answer: -3.5", "-3.5"),
])
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("pred, gold, ok", [
    ("1,000", "1000", True), ("$18", "18", True), ("18.00", "18", True), ("18.", "18", True),
    ("50%", "50", True), ("17", "18", False), (None, "18", False), ("-3", "3", False),
])
def test_is_correct(pred, gold, ok):
    assert is_correct(pred, gold) is ok


# ---------- stats, against hand-computed values ----------

def test_wilson_interval_by_hand():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.40383, abs=1e-4) and hi == pytest.approx(0.59617, abs=1e-4)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == pytest.approx(1.0)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar_by_hand():
    assert mcnemar_exact_p(8, 0) == pytest.approx(2 / 256)  # 0.0078, the docstring example
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(3, 3) == 1.0
    # b=5, c=1: n=6, tail = (C(6,0)+C(6,1))/64 = 7/64, p = 14/64
    assert mcnemar_exact_p(5, 1) == pytest.approx(14 / 64)


def test_paired_diff_interval_by_hand():
    lo, hi = paired_diff_interval(8, 0, 200)
    # d = -0.04; var = (8 - 64/200)/200^2 = 0.000192; half = 1.96 * 0.013856 = 0.027158
    assert lo == pytest.approx(-0.067158, abs=1e-5) and hi == pytest.approx(-0.012842, abs=1e-5)


# ---------- compare / gate ----------

def rows(correct_flags, errors=()):
    return {f"q{i}": {"id": f"q{i}", "correct": c, "error": "boom" if i in errors else None}
            for i, c in enumerate(correct_flags)}


def test_compare_counts_and_gate():
    base = rows([True] * 100 + [False] * 100)                       # 50%
    cand = rows([True] * 92 + [False] * 8 + [False] * 100)          # 46%: lost 8, gained 0
    r = compare(base, cand, max_drop_points=3.0)
    assert (r["baseline_only_correct"], r["candidate_only_correct"], r["both_correct"]) == (8, 0, 92)
    assert r["drop_points"] == pytest.approx(4.0)
    assert r["drop_ci95_points"] == pytest.approx([1.2842, 6.7158], abs=1e-3)
    assert r["mcnemar_p"] == pytest.approx(2 / 256)
    assert r["verdict"] == "fail (inconclusive)"  # 4 > 3, but the interval reaches below 3
    assert compare(base, cand, max_drop_points=0.5)["verdict"] == "fail"  # whole interval above 0.5
    assert compare(base, cand, max_drop_points=5.0)["verdict"] == "pass (inconclusive)"
    assert compare(base, cand, max_drop_points=10.0)["verdict"] == "pass"


def test_compare_skips_failed_requests_on_either_side():
    base = rows([True, True, False], errors={2})
    cand = rows([True, False, True], errors={0})
    r = compare(base, cand, 3.0)
    assert r["num_paired"] == 1 and r["baseline_only_correct"] == 1


def test_compare_no_overlap():
    assert compare(rows([True]), {}, 3.0)["verdict"] == "no data"


# ---------- end to end against the fake server (synthetic answers) ----------

ITEMS = [EvalItem("a", "What is 2+2?", "4"), EvalItem("b", "What is 10*3?", "30"),
         EvalItem("c", "What is 7-2?", "5"), EvalItem("d", "Price of 1,000 items at $2?", "2000")]
SCRIPT = {"2+2": "2 plus 2 is 4.\nAnswer: 4", "10*3": "Answer: 31",  # wrong on purpose
          "7-2": "I am not sure.", "1,000": "1,000 x 2 = 2,000.\nAnswer: $2,000"}


def scripted(body):
    msg = body["messages"][0]["content"]
    return next(v for k, v in SCRIPT.items() if k in msg)


def test_run_eval_end_to_end():
    async def go():
        async with FakeServer(ttft_s=0.002, itl_s=0.0005, responder=scripted) as srv:
            return await run_eval(srv.base_url, "fake", ITEMS, concurrency=2)
    rows_ = asyncio.run(go())
    assert [r["correct"] for r in rows_] == [True, False, False, True]
    assert [r["predicted"] for r in rows_] == ["4", "31", None, "$2,000"]
    s = summarize_items(rows_, label="synthetic")
    assert (s["num_correct"], s["num_answered"], s["num_no_answer_found"]) == (2, 4, 1)
    assert s["accuracy"] == 0.5


def test_failed_requests_not_counted_as_wrong():
    rs = [{"error": None, "correct": True, "predicted": "1"}, {"error": "HTTP 500: x", "correct": False, "predicted": None}]
    s = summarize_items(rs)
    assert s["accuracy"] == 1.0 and s["num_errors"] == 1


def test_cli_runner_and_compare(tmp_path, capsys):
    data = tmp_path / "synthetic_items.jsonl"
    data.write_text("".join(json.dumps({"id": i.id, "question": i.question, "answer": i.answer,
                                        "source": "synthetic"}) + "\n" for i in ITEMS))

    async def go(label, out):
        async with FakeServer(ttft_s=0.002, itl_s=0.0005, responder=scripted) as srv:
            return await asyncio.to_thread(runner_main, ["--base-url", srv.base_url, "--model", "fake",
                                                         "--label", label, "--data", str(data), "--out", str(out)])
    assert asyncio.run(go("fp16", tmp_path / "base")) == 0
    assert asyncio.run(go("awq", tmp_path / "cand")) == 0
    s = json.loads((tmp_path / "base" / "summary.json").read_text())
    assert s["accuracy"] == 0.5 and s["label"] == "fp16"
    assert compare_main([str(tmp_path / "base"), str(tmp_path / "cand"), "--max-drop", "1"]) == 0
    assert '"verdict": "pass"' in capsys.readouterr().out  # identical answers: drop 0 with a zero-width interval

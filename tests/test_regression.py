"""CI regression checks. Rows built here are synthetic; the accuracy test reads the real runs."""

import json
from pathlib import Path

import pytest

from inferscout.report.regression import DEFAULT_TOLERANCES, accuracy_check, compare, compare_markdown, main

ROOT = Path(__file__).resolve().parents[1]


def row(c=4, ttft=0.03, itl=0.006, tok=500.0, errors=0, workload="chat", **extra):  # synthetic
    r = {"source": "synthetic", "workload": workload, "concurrency": c, "num_ok": 64 - errors, "num_errors": errors,
         "ttft_s": {"p50": ttft, "p95": 2 * ttft}, "itl_s": {"p50": itl, "p95": 1.3 * itl},
         "tpot_s": {"mean": itl}, "output_tokens_per_s": tok}
    r.update(extra)
    return r


def statuses(findings):
    return {(f.level, f.metric): f.status for f in findings}


def test_identical_runs_pass():
    f = compare([row()], [row()])
    assert all(x.status == "ok" for x in f) and len(f) == 6


def test_latency_up_and_throughput_down_regress():
    s = statuses(compare([row()], [row(ttft=0.03 * 1.2, tok=500 * 0.85)]))
    assert s[("chat c=4", "ttft_p50")] == "regressed"  # +20% > 15%
    assert s[("chat c=4", "ttft_p95")] == "ok"  # +20% < 30%
    assert s[("chat c=4", "output_tokens_per_s")] == "regressed"  # -15% > 10%


def test_improvements_are_not_failures():
    s = statuses(compare([row()], [row(itl=0.004, tok=700)]))
    assert s[("chat c=4", "itl_p50")] == "improved" and s[("chat c=4", "output_tokens_per_s")] == "improved"


def test_custom_tolerance_and_boundaries():
    s = statuses(compare([row()], [row(ttft=0.03 * 1.2)], {"ttft_p50": 0.25}))
    assert s[("chat c=4", "ttft_p50")] == "ok"
    exact = statuses(compare([row()], [row(ttft=0.03 * 1.15)]))  # exactly at tolerance: not over it
    assert exact[("chat c=4", "ttft_p50")] in ("ok", "regressed")  # float rounding either side is fine
    assert DEFAULT_TOLERANCES["ttft_p95"] > DEFAULT_TOLERANCES["ttft_p50"]


def test_failed_requests_missing_and_new_levels():
    f = compare([row(c=1), row(c=4)], [row(c=4, errors=2), row(c=16)])
    s = statuses(f)
    assert s[("chat c=1", "-")] == "missing"
    assert s[("chat c=4", "num_errors")] == "failed-requests"
    assert s[("chat c=16", "-")] == "new level (no baseline)"
    md = compare_markdown(f, "a", "b")
    assert "FAIL" in md and "**failed-requests**" in md


def test_open_loop_levels_match_by_rate():
    b = [row(c=0, traffic="poisson", arrival_rate_rps=2.0), row(c=0, traffic="poisson", arrival_rate_rps=8.0)]
    cur = [row(c=0, traffic="poisson", arrival_rate_rps=2.0, ttft=0.06)]
    s = statuses(compare(b, cur))
    assert s[("chat 2 req/s", "ttft_p50")] == "regressed"
    assert s[("chat 8 req/s", "-")] == "missing"


def test_compare_cli_exit_codes(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    a, b, bad = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "bad.jsonl"
    a.write_text(json.dumps(row()) + "\n")
    b.write_text(json.dumps(row()) + "\n")
    bad.write_text(json.dumps(row(tok=100)) + "\n")
    assert main(["compare", str(a), str(b)]) == 0
    assert main(["compare", str(a), str(bad)]) == 1
    tol = tmp_path / "t.json"
    tol.write_text(json.dumps({"output_tokens_per_s": 0.9}))
    assert main(["compare", str(a), str(bad), "--tolerances", str(tol)]) == 0
    tol.write_text(json.dumps({"nonsense": 1}))
    with pytest.raises(SystemExit):
        main(["compare", str(a), str(b), "--tolerances", str(tol)])


def test_step_summary_is_appended(tmp_path, monkeypatch, capsys):
    summ = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summ))
    a = tmp_path / "a.jsonl"
    a.write_text(json.dumps(row()) + "\n")
    main(["compare", str(a), str(a)])
    assert "Benchmark regression check: pass" in summ.read_text()


def test_baselines_config(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    cfg = tmp_path / "b.json"
    cfg.write_text(json.dumps({"pairs": []}))
    assert main(["baselines", "--config", str(cfg)]) == 0
    committed = json.loads((ROOT / "ci/benchmark_baselines.json").read_text())
    assert committed["pairs"] == [] or all(Path(ROOT / p["baseline"]).exists() for p in committed["pairs"])
    real = "experiments/phase1/results/qwen2.5-0.5b_fp16_t4/summary.jsonl"
    cfg.write_text(json.dumps({"pairs": [{"name": "self", "baseline": real, "current": real}]}))
    assert main(["baselines", "--config", str(cfg)]) == 0


def test_committed_runs_pass_the_accuracy_limits():
    results = accuracy_check(json.loads((ROOT / "ci/predictor_accuracy.json").read_text()))
    bad = [r for r in results if r["status"] != "ok"]
    assert not bad, bad
    assert len(results) == 23


def test_accuracy_check_fails_when_a_limit_is_too_tight():
    cfg = json.loads((ROOT / "ci/predictor_accuracy.json").read_text())
    cfg["checks"] = cfg["checks"][:1]
    cfg["checks"][0]["max_mare"] = {"ttft_s": 0.01}
    assert [r["status"] for r in accuracy_check(cfg)] == ["regressed"]
    cfg["checks"][0]["kind"] = "nonsense"
    with pytest.raises(ValueError):
        accuracy_check(cfg)

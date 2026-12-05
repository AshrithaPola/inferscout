"""`python -m inferscout recommend` on synthetic inputs (labeled)."""

import json

import pytest

pytest.importorskip("yaml")

from inferscout.__main__ import main  # noqa: E402
from inferscout.recommender.quick import usd_per_1k_requests, workload_for  # noqa: E402

ARGS = ["recommend", "--workload", "chat", "--p95-ttft-ms", "500", "--max-usd-per-hour", "1.0", "--max-quality-drop", "2"]


def test_usd_per_1k_requests_by_hand():
    # 1,920 tok/s / 192 tokens = 10 req/s = 36,000 req/h; $0.44/h -> $0.01222 per 1k requests
    assert usd_per_1k_requests(0.44, 1920, 192) == pytest.approx(0.44 / 36_000 * 1000)
    assert workload_for("chat").prompt_len == 160 and workload_for("rag").output_len == 48


def test_example_command_runs_and_prints_everything(capsys):
    assert main(ARGS) == 0
    out = capsys.readouterr().out
    for part in ("SYNTHETIC: measurements", "quality drops", "T4 price", "Pick:", "Runner-up", "Why (bottleneck)",
                 "per 1k requests", "Break-even vs APIs", "gpt-5-nano", "successive-halving"):
        assert part in out, part
    assert "GPTQ-Int4" not in out.split("Why")[0]  # synthetic drop 3.0 > 2 points: excluded


def test_l4_only_has_no_price_flag(capsys):
    main(ARGS + ["--gpus", "l4"])
    first = capsys.readouterr().out.split("\n\n")[1]
    assert "SYNTHETIC" in first and "price" not in first  # only measurements/quality are synthetic


def test_impossible_limits_exit_1(capsys):
    assert main(["recommend", "--p95-ttft-ms", "0.001", "--max-usd-per-hour", "1", "--max-quality-drop", "2"]) == 1
    assert "No configuration meets the limits" in capsys.readouterr().out


def test_results_files_labeled_synthetic_are_flagged(tmp_path, capsys):
    f = tmp_path / "synthetic_summary.jsonl"
    rows = [{"source": "synthetic", "workload": "chat", "concurrency": c, "num_ok": 5, "ttft_s": {"p95": 0.05},
             "itl_s": {"p95": 0.01}, "output_tokens_per_s": 100.0 * c} for c in (1, 2, 4, 8, 16, 32, 64)]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    code = main(ARGS + ["--gpus", "l4", "--models", "Qwen2.5-0.5B-Instruct", "--results", f"Qwen2.5-0.5B-Instruct:l4:{f}"])
    out = capsys.readouterr().out
    assert code == 0 and "SYNTHETIC: measurements" in out and "concurrency 64" in out

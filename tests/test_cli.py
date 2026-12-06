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
    picked = out.split("Rejected by the quality gate")[0]
    assert "GPTQ-Int4" not in picked  # synthetic drop 3.0 > 2 points: excluded...
    assert "Qwen2.5-0.5B-Instruct-GPTQ-Int4: accuracy drop 3.0 pts > 2 allowed" in out  # ...and says why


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


def _quality_run(tmp_path, label, model, compare=None):
    d = tmp_path / label
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"model": model, "source": "synthetic"}))
    return d


def test_quality_compare_labels_map_to_model_variants(tmp_path):
    # Phase 2 compare files name runs by folder ("qwen2.5-0.5b_awq_t4"), not by model variant. The
    # first real run was silently rejected entirely because the names never matched.
    from inferscout.recommender.quick import load_quality
    _quality_run(tmp_path, "q05_fp16", "Qwen/Qwen2.5-0.5B-Instruct")
    _quality_run(tmp_path, "q05_awq", "Qwen/Qwen2.5-0.5B-Instruct-AWQ")
    f = tmp_path / "synthetic_compare.json"
    f.write_text(json.dumps({"label": "q05_awq", "baseline_label": "q05_fp16", "drop_points": 11.0,
                             "source": "synthetic"}))
    drops, source = load_quality([f])
    assert drops == {"Qwen2.5-0.5B-Instruct-AWQ": 11.0, "Qwen2.5-0.5B-Instruct": 0.0} and source == "measured"
    g = tmp_path / "synthetic_compare_named.json"  # labels that already are variant names still work
    g.write_text(json.dumps({"label": "Qwen2.5-0.5B-Instruct-AWQ", "baseline_label": "Qwen2.5-0.5B-Instruct",
                             "drop_points": 1.0}))
    assert load_quality([g])[0]["Qwen2.5-0.5B-Instruct-AWQ"] == 1.0
    bad = tmp_path / "synthetic_compare_bad.json"
    bad.write_text(json.dumps({"label": "missing_run", "baseline_label": "q05_fp16", "drop_points": 1.0}))
    with pytest.raises(ValueError, match="missing_run"):
        load_quality([bad])


def test_quality_rejection_is_explained(tmp_path, capsys):
    _quality_run(tmp_path, "q05_fp16", "Qwen/Qwen2.5-0.5B-Instruct")
    _quality_run(tmp_path, "q05_awq", "Qwen/Qwen2.5-0.5B-Instruct-AWQ")
    f = tmp_path / "synthetic_compare.json"
    f.write_text(json.dumps({"label": "q05_awq", "baseline_label": "q05_fp16", "drop_points": 11.0}))
    code = main(ARGS + ["--gpus", "t4", "--models", "Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct-AWQ",
                        "--quality-compare", str(f)])
    out = capsys.readouterr().out
    assert code == 0 and "Pick: Qwen2.5-0.5B-Instruct on T4" in out
    assert "Qwen2.5-0.5B-Instruct-AWQ: accuracy drop 11.0 pts > 2 allowed" in out
    # nothing passes: the reasons are still printed
    assert main(ARGS[:4] + ["0.001"] + ARGS[5:] + ["--gpus", "t4", "--models", "Qwen2.5-0.5B-Instruct",
                                                    "Qwen2.5-0.5B-Instruct-AWQ", "--quality-compare", str(f)]) == 1
    out = capsys.readouterr().out
    assert "No configuration meets the limits" in out and "accuracy drop 11.0 pts" in out and "pruned" in out


def test_top_level_help_lists_every_command(capsys):
    from inferscout.__main__ import COMMANDS
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in ["recommend", *COMMANDS])
    assert main([]) == 2


def test_version(capsys):
    from inferscout import __version__
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"inferscout {__version__}"


def test_passthrough_commands_reach_their_module(capsys):
    import sys
    argv_before = list(sys.argv)
    assert main(["predict", "--model", "Qwen2.5-0.5B-Instruct", "--gpu", "t4", "-c", "1"]) == 0
    assert "Qwen2.5-0.5B-Instruct" in capsys.readouterr().out
    assert sys.argv == argv_before  # restored after the call
    assert main(["regression", "baselines"]) == 0
    with pytest.raises(SystemExit):  # the module's own argparse handles bad input
        main(["simulate", "--model", "x"])


def test_every_passthrough_module_has_main():
    import importlib

    from inferscout.__main__ import COMMANDS
    for name, (module, _) in COMMANDS.items():
        assert callable(getattr(importlib.import_module(module), "main", None)), name

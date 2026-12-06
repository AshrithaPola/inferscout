"""scripts/runpod_l4.sh is a paid-run script: check it parses and, in DRY_RUN mode, plans the right
steps in the right order. Nothing here touches a GPU or RunPod."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/runpod_l4.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def run(env_extra=None):
    env = {**os.environ, "DRY_RUN": "1", **(env_extra or {})}
    return subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


def test_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0


def test_dry_run_order_and_contents():
    r = run()
    assert r.returncode == 0, r.stderr
    out = r.stdout
    order = ["pip install -q -r requirements-gpu.txt", "experiments/phase0/02_device_info.py",
             "experiments/phase0/05_memory.py", "predict-plan --model Qwen2.5-0.5B-Instruct ",
             "vllm serve Qwen/Qwen2.5-0.5B-Instruct ", "--workload chat --concurrency 1 4 16",
             "vllm serve Qwen/Qwen2.5-0.5B-Instruct-AWQ", "vllm serve Qwen/Qwen2.5-1.5B-Instruct-AWQ",
             "zip -qr l4_results.zip", "STOP AND TERMINATE THE POD"]
    pos = [out.find(s) for s in order]
    assert all(p >= 0 for p in pos), [s for s, p in zip(order, pos) if p < 0]
    assert pos == sorted(pos)  # fingerprint and predictions strictly before the first sweep
    assert out.count("--dtype half --max-model-len 2048 --gpu-memory-utilization 0.85") == 3  # same flags as T4
    assert "runpodctl" not in out  # never stops the pod unless asked


def test_cutoffs_skip_sweeps():
    r = run({"OPTIONAL_CUTOFF_MIN": "0"})
    assert "SKIP optional 1.5B AWQ" in r.stdout and "Qwen2.5-1.5B-Instruct-AWQ --dtype" not in r.stdout
    r = run({"HARD_CAP_MIN": "0"})
    assert r.stdout.count("SKIP qwen2.5-0.5b") == 2 and "vllm serve" not in r.stdout


def test_auto_stop_only_when_asked():
    r = run({"AUTO_STOP": "1", "RUNPOD_POD_ID": "test-pod"})
    assert "runpodctl stop pod test-pod" in r.stdout


def test_predict_plan_cli_runs_offline(capsys):
    from inferscout.__main__ import main
    assert main(["predict-plan", "--model", "Qwen2.5-0.5B-Instruct", "--gpu", "l4-spec"]) == 0
    assert "PREDICTION (not measured)" in capsys.readouterr().out


def test_only_known_commands_run():
    out = run().stdout
    cmds = [line.removeprefix("DRY_RUN: ").split()[0] for line in out.splitlines() if line.startswith("DRY_RUN: ")]
    assert set(cmds) <= {"pip", "python", "inferscout", "mkdir", "vllm", "zip"}, set(cmds)
    assert not any(line.startswith("DRY_RUN: python -m inferscout.harness") for line in out.splitlines())


@pytest.mark.parametrize("name, model, cal", [
    ("l4_spec_qwen2.5-0.5b_fp16.json", "Qwen2.5-0.5B-Instruct", ("t4", "fp16")),
    ("l4_spec_qwen2.5-0.5b_awq.json", "Qwen2.5-0.5B-Instruct-AWQ", ("t4", "awq")),
    ("l4_spec_qwen2.5-1.5b_awq.json", "Qwen2.5-1.5B-Instruct-AWQ", ("t4", "awq")),
])
def test_committed_l4_predictions_match_the_code(name, model, cal):
    """Predictions made before the L4 run must not move afterwards. If an intentional model change
    breaks this before the run, regenerate; after the run, never (compare against the old file)."""
    import json

    from inferscout.predictor.plan import predict_plan
    saved = json.loads((ROOT / "experiments/phase5/predictions" / name).read_text())
    assert saved["source"] == "prediction, not measured" and saved["gpu_source"].startswith("spec, not measured")
    got = predict_plan(model, "l4-spec", cal)
    for a, b in zip(got["levels"], saved["levels"]):
        assert (a["workload"], a["concurrency"]) == (b["workload"], b["concurrency"])
        assert a["simulator"]["ttft_p50_s"] == pytest.approx(b["simulator"]["ttft_p50_s"], rel=1e-9)
        assert a["floor"]["itl_p50_s"] == pytest.approx(b["floor"]["itl_p50_s"], rel=1e-9)

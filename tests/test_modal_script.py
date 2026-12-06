"""scripts/modal_l4.py launches a paid (free-credit) Modal run. Check its settings without importing
modal or touching Modal: parse the source and read the key values."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "scripts/modal_l4.py").read_text()
TREE = ast.parse(SRC)


def _function(name):
    return next(n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef) and n.name == name)


def _decorator_kwargs(fn):
    for d in fn.decorator_list:
        if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "function":
            return {k.arg: ast.literal_eval(k.value) for k in d.keywords if k.arg in ("gpu", "timeout")}
    return {}


def test_runs_on_one_l4_with_a_timeout():
    kw = _decorator_kwargs(_function("run_l4"))
    assert kw["gpu"] == "L4"
    assert kw["timeout"] <= 4 * 3600  # Modal kills the container after this, so a hang can't run up credit


def test_same_vllm_as_the_t4_runs():
    assert 'VLLM_VERSION = "0.34.0"' in SRC


def test_tighter_caps_than_runpod_defaults():
    fn = _function("run_l4")
    defaults = dict(zip([a.arg for a in fn.args.args][-len(fn.args.defaults):],
                        [ast.literal_eval(d) for d in fn.args.defaults]))
    assert defaults["hard_cap_min"] <= 150 and defaults["optional_cutoff_min"] <= defaults["hard_cap_min"]


def test_reuses_the_runpod_script_and_never_auto_stops():
    assert "scripts/runpod_l4.sh" in SRC and 'AUTO_STOP="0"' in SRC
    assert "pipefail" in SRC  # the script's exit code survives the tee

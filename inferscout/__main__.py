"""InferScout command line: `inferscout <command> ...` (or `python -m inferscout <command> ...`).

`recommend` is defined here. Every other command hands its arguments to an existing module's own
command line, so `inferscout simulate --help` shows the same options as
`python -m inferscout.predictor.simulator --help`.
"""

import argparse
import importlib
import sys

from inferscout.recommender import quick

# command -> (module with a main(argv) function, one-line help). Imported only when used, so
# `inferscout recommend` does not load the harness or the simulator.
COMMANDS = {
    "predict": ("inferscout.predictor.cli", "roofline predictions for a model on a GPU across concurrency levels"),
    "error": ("inferscout.predictor.error", "prediction error against a measured Phase 1 summary"),
    "predict-plan": ("inferscout.predictor.plan", "predictions for the planned sweeps on a GPU, before the run"),
    "simulate": ("inferscout.predictor.simulator", "continuous-batching simulator: validate on a run, or predict"),
    "bench": ("inferscout.harness.run", "benchmark a running vLLM server (closed loop or Poisson)"),
    "diagnose": ("inferscout.harness.diagnose", "TTFT split (client vs server) and prefill-length sweep"),
    "bench-predict": ("inferscout.harness.predict", "Phase 1 floors and KV-cache capacity before a run"),
    "quality": ("inferscout.quality.runner", "run the GSM8K quality eval against a server"),
    "quality-compare": ("inferscout.quality.compare", "paired comparison of two quality runs"),
    "search": ("inferscout.recommender.recommend", "full successive-halving search from a spec file"),
    "regression": ("inferscout.report.regression", "CI checks: predictor accuracy, benchmark baselines"),
    "writeup": ("inferscout.report.writeup", "T4 vs L4 write-up draft from results"),
    "html-report": ("inferscout.report.html", "static HTML report of all results (reports/index.html)"),
}


def _usage() -> str:
    width = max(len(c) for c in ["recommend", *COMMANDS])
    lines = [__doc__.strip(), "", "commands:", f"  {'recommend':<{width}}  recommend a serving config (quick, from results)"]
    lines += [f"  {name:<{width}}  {help_}" for name, (_, help_) in COMMANDS.items()]
    lines += ["", "Run `inferscout <command> --help` for a command's options."]
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0 if argv else 2
    if argv[0] in ("-V", "--version"):
        from inferscout import __version__
        print(f"inferscout {__version__}")
        return 0
    if argv[0] in COMMANDS:
        module = importlib.import_module(COMMANDS[argv[0]][0])
        saved = sys.argv
        sys.argv = [f"inferscout {argv[0]}", *argv[1:]]  # so argparse prints the right program name
        try:
            code = module.main(argv[1:])
        finally:
            sys.argv = saved
        return int(code or 0)
    p = argparse.ArgumentParser(prog="inferscout", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    quick.add_parser(sub)
    a = p.parse_args(argv)
    text, code = a.func(a)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())

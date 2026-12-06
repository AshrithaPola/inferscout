"""Compare a quantized setting against the fp16 baseline on the same questions, and apply the gate.

    python -m inferscout.quality.compare BASELINE_DIR CANDIDATE_DIR --max-drop 3

Gate: the candidate passes if its accuracy drop (baseline - candidate, percentage points, over
questions both answered) is at most --max-drop. The verdict also says whether the data is
conclusive: "pass" / "fail" when the whole 95% interval of the drop is on one side of the
threshold, otherwise "pass (inconclusive)" / "fail (inconclusive)". With 200 questions that
interval is often several points wide, so an inconclusive verdict is common and honest.
"""

import argparse
import json
from pathlib import Path

from inferscout.quality.stats import mcnemar_exact_p, paired_diff_interval


def load_rows(d: Path) -> dict[str, dict]:
    with open(d / "items.jsonl") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def compare(baseline: dict[str, dict], candidate: dict[str, dict], max_drop_points: float) -> dict:
    ids = [i for i in baseline if i in candidate and baseline[i]["error"] is None and candidate[i]["error"] is None]
    n = len(ids)
    both = sum(baseline[i]["correct"] and candidate[i]["correct"] for i in ids)
    b = sum(baseline[i]["correct"] and not candidate[i]["correct"] for i in ids)  # lost by quantizing
    c = sum(not baseline[i]["correct"] and candidate[i]["correct"] for i in ids)  # gained
    base_acc = (both + b) / n if n else None
    cand_acc = (both + c) / n if n else None
    lo, hi = paired_diff_interval(b, c, n)  # candidate - baseline
    drop = 100 * (b - c) / n if n else None
    drop_ci = [-100 * hi, -100 * lo]  # drop = -(diff)
    if n == 0:
        verdict = "no data"
    elif drop is not None and drop <= max_drop_points:
        verdict = "pass" if drop_ci[1] <= max_drop_points else "pass (inconclusive)"
    else:
        verdict = "fail" if drop_ci[0] > max_drop_points else "fail (inconclusive)"
    return {
        "num_paired": n,
        "baseline_accuracy": base_acc,
        "candidate_accuracy": cand_acc,
        "both_correct": both,
        "baseline_only_correct": b,
        "candidate_only_correct": c,
        "drop_points": drop,
        "drop_ci95_points": drop_ci,
        "mcnemar_p": mcnemar_exact_p(b, c),
        "max_drop_points": max_drop_points,
        "verdict": verdict,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--max-drop", type=float, default=3.0, help="allowed accuracy drop, percentage points")
    p.add_argument("--out", type=Path, help="also write the result JSON here (input for inferscout.report.writeup)")
    a = p.parse_args(argv)
    r = compare(load_rows(a.baseline), load_rows(a.candidate), a.max_drop)
    r["label"], r["baseline_label"] = a.candidate.name, a.baseline.name
    print(json.dumps(r, indent=2))
    if a.out:
        a.out.write_text(json.dumps(r, indent=2))
    return 0 if r["verdict"].startswith("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())

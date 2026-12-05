"""Phase 0, step 4: measure matmul throughput (TFLOPS) in fp32 and fp16, plus a 30 s sustained burst.

Saves results/matmul_<gpu>.json (timings and nvidia-smi samples) and adds burst_fp16_tflops,
sustained_fp16_tflops, sustained_fp32_tflops and burst_start_temp_c to results/fingerprint_<gpu>.json.
Run from the repo root: python experiments/phase0/04_matmul.py
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so the script runs without installing the package

import torch

from inferscout.fingerprint import update_fingerprint
from inferscout.fingerprint.matmul import measure_matmul, sustained_burst

from inferscout.fingerprint.specs import lookup, query_max_sm_clock_mhz

# Spec values for this GPU (T4 or L4; "spec, not measured"), looked up by name.
SPEC = lookup(torch.cuda.get_device_name())
SPEC_TFLOPS = {"float16": SPEC["fp16_tflops"], "float32": SPEC["fp32_tflops"]} if SPEC else {}
# The clock the spec numbers assume: the max SM clock nvidia-smi reports (1590 MHz on the T4).
MAX_SM_CLOCK_MHZ = query_max_sm_clock_mhz() or (SPEC or {}).get("spec_clock_mhz")
if not SPEC:
    print(f"No spec on file for {torch.cuda.get_device_name()}: '% spec' columns and the above-spec check are skipped.")

rows = measure_matmul()
# TFLOPS = median over every run (>= 3 s per size); first20 = median of the first 20 runs (the old method).
# %clk = TFLOPS vs. the spec scaled down to the median SM clock actually seen: kernel efficiency at that clock.
print(f"{'dtype':<8} {'N':>5} {'median ms':>10} {'min ms':>8} {'max ms':>8} {'runs':>6} {'TFLOPS':>7} "
      f"{'first20':>7} {'% spec':>7} {'SM MHz':>7} {'power W':>8} {'temp C':>7} {'% clk':>6}")
problems = []
for r in rows:
    spec = SPEC_TFLOPS.get(r["dtype"])
    clk = r["median_sm_clock_mhz"]
    r["pct_of_spec"] = 100 * r["median_tflops"] / spec if spec else None
    r["pct_of_clock_peak"] = (100 * r["median_tflops"] / (spec * clk / MAX_SM_CLOCK_MHZ)
                              if spec and clk and MAX_SM_CLOCK_MHZ else None)
    pct_spec = f"{r['pct_of_spec']:.1f}%" if r["pct_of_spec"] is not None else "None"
    pct_clk = f"{r['pct_of_clock_peak']:.1f}%" if r["pct_of_clock_peak"] is not None else "None"
    print(f"{r['dtype']:<8} {r['n']:>5} {r['median_ms']:>10.3f} {r['min_ms']:>8.3f} {r['max_ms']:>8.3f} "
          f"{r['n_timed']:>6} {r['median_tflops']:>7.2f} {r['first_iters_median_tflops']:>7.2f} "
          f"{pct_spec:>7} {clk!s:>7} {r['median_power_w']!s:>8} {r['median_temp_c']!s:>7} {pct_clk:>6}")
    # Beating the spec sheet means the timing is broken, not that the GPU is magic.
    # Recorded, not asserted: results are saved first, the script exits non-zero at the end.
    if spec and max(r["median_tflops"], r["first_iters_median_tflops"]) >= 1.05 * spec:
        problems.append(f"{r['dtype']} N={r['n']} above spec: timing bug?")

print("\nSustained burst: fp16 N=8192 for 30 s ...")
burst = sustained_burst()
tf = [c["tflops"] for c in burst["chunks"]]
k = max(1, len(tf) // 5)
print(f"TFLOPS first 20%: {statistics.median(tf[:k]):.2f}   last 20%: {statistics.median(tf[-k:]):.2f}   "
      f"min/max: {min(tf):.2f} / {max(tf):.2f}  ({len(tf)} chunks)")
print(f"{'when':<8} {'t_s':>5} {'SM MHz':>7} {'power W':>8} {'temp C':>7}  reasons")
for label, s in [("before", burst["before"]), *[("during", s) for s in burst["during"]], ("after", burst["after"])]:
    print(f"{label:<8} {s.get('t_s', ''):>5} {s['sm_clock_mhz']!s:>7} {s['power_w']!s:>8} {s['temp_c']!s:>7}  "
          f"{s['clock_event_reasons']}")

results = ROOT / "experiments/phase0/results"
gpu = torch.cuda.get_device_name().lower().replace(" ", "_")
(results / f"matmul_{gpu}.json").write_text(
    json.dumps({"spec_tflops": SPEC_TFLOPS, "spec_source": (SPEC or {}).get("source"),
                "max_sm_clock_mhz": MAX_SM_CLOCK_MHZ, "sweep": rows, "burst": burst}, indent=2))
# burst: best first-20 median, before the power cap clamps the clock (depends on what ran just before).
# sustained: the regime of a loaded server. N >= 2048 because smaller fp32 sizes never reach the cap.
burst_fp16 = max(r["first_iters_median_tflops"] for r in rows if r["dtype"] == "float16")
sustained_fp32 = max(r["median_tflops"] for r in rows if r["dtype"] == "float32" and r["n"] >= 2048)
update_fingerprint(results / f"fingerprint_{gpu}.json",
                   burst_fp16_tflops=round(burst_fp16, 2),
                   sustained_fp16_tflops=round(statistics.median(tf[-k:]), 2),
                   sustained_fp32_tflops=round(sustained_fp32, 2),
                   burst_start_temp_c=burst["before"]["temp_c"])
print(f"\nSaved results/matmul_{gpu}.json and updated results/fingerprint_{gpu}.json")
for p in problems:
    print(f"CHECK FAILED: {p}")
if problems:
    sys.exit(1)

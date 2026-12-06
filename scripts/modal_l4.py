"""InferScout Phase 5 on a Modal L4 (paid from Modal's free monthly credits, not by card).

Runs the same steps as scripts/runpod_l4.sh (GPU check, install, Phase 0 fingerprint,
fingerprint-based predictions BEFORE any sweep, fp16 / AWQ / optional 1.5B AWQ sweeps, zip) inside
a Modal container with one NVIDIA L4, then saves the zip and the full log to a Modal Volume.

Cost: L4 is listed at $0.000206/s (about $0.74/h, modal.com/pricing, checked 2026-12-06) plus a
small CPU/memory charge. With HARD_CAP_MIN=150 the GPU part is capped near 2.5 h, about $2,
inside the Starter plan's $30/month free credit. Don't run it without the owner's OK.

NEEDS A CARD ON FILE: on 2026-12-06 Modal refused the L4 for an account without a payment method
("Please add a payment method to use L4 GPU functions"), even with free credit left. With a card,
the Starter plan's $30/month credit covers this run; without one, only $1 of credit is unlocked and
L4 functions are blocked.

Sizing: The T4 sweeps measured only 2-3 min of traffic per variant; with
server start-ups, model downloads and the fingerprint the whole run should take roughly 30 min
(estimate), so it fits:
    modal run --detach scripts/modal_l4.py --ref auto/overnight --hard-cap-min 50 --optional-cutoff-min 30
(no new sweep starts after 50 min; the optional 1.5B sweep only starts before 30 min). Results are checkpointed to the
volume every 5 minutes, so if the credit runs out mid-sweep the finished parts are kept. Without a
card on file Modal cannot charge anything beyond the free credit.

Launch (from any machine or notebook that can reach modal.com; `pip install modal`, `modal setup`):

    modal run --detach scripts/modal_l4.py              # returns at once; the run keeps going
    modal app logs inferscout-l4                         # follow the log (optional)
    modal volume ls inferscout-results                   # see finished runs
    modal volume get inferscout-results <run-id>/l4_results.zip .

`--detach` matters: the run continues even if the launching notebook or laptop disconnects.
"""

import os
import shutil
import subprocess
import threading
import time

import modal

REPO = "https://github.com/AshrithaPola/inferscout.git"
VLLM_VERSION = "0.34.0"  # same as every T4 run, so only the GPU changes

app = modal.App("inferscout-l4")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "zip", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}")
)
results = modal.Volume.from_name("inferscout-results", create_if_missing=True)


@app.function(gpu="L4", image=image, timeout=14400, volumes={"/results": results})
def run_l4(ref: str = "main", hard_cap_min: int = 150, optional_cutoff_min: int = 90,
           checkpoint_every_s: int = 300) -> str:
    """Clone `ref`, run scripts/runpod_l4.sh with tighter time caps, save outputs to the volume.
    Returns the run id (folder name in the volume)."""
    work = "/root/inferscout"
    subprocess.run(["git", "clone", "--quiet", REPO, work], check=True)
    subprocess.run(["git", "checkout", "--quiet", ref], cwd=work, check=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=work, check=True,
                            capture_output=True, text=True).stdout.strip()
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{commit}"
    env = dict(os.environ, HARD_CAP_MIN=str(hard_cap_min), OPTIONAL_CUTOFF_MIN=str(optional_cutoff_min),
               RATE_USD_PER_H="0.74", AUTO_STOP="0")
    out = f"/results/{run_id}"
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()

    def checkpoint() -> None:
        """Copy whatever results exist so far to the volume, so a run cut short (credit used up,
        timeout) still leaves the finished parts behind."""
        subprocess.run(["zip", "-qr", "partial_results.zip", "experiments/phase0/results",
                        "experiments/phase5/predictions", "experiments/phase1/results"], cwd=work, check=False)
        for name in ("partial_results.zip", "l4_run.log"):
            if os.path.exists(f"{work}/{name}"):
                shutil.copy(f"{work}/{name}", f"{out}/{name}")
        results.commit()

    def checkpoint_loop() -> None:
        while not stop.wait(checkpoint_every_s):
            checkpoint()

    threading.Thread(target=checkpoint_loop, daemon=True).start()
    # tee: the log is printed live (modal app logs) and saved; pipefail keeps the script's exit code.
    proc = subprocess.run(["bash", "-c", "set -o pipefail; bash scripts/runpod_l4.sh 2>&1 | tee l4_run.log"],
                          cwd=work, env=env)
    stop.set()
    checkpoint()
    for name in ("l4_results.zip", "l4_run.log"):
        if os.path.exists(f"{work}/{name}"):
            shutil.copy(f"{work}/{name}", f"{out}/{name}")
    with open(f"{out}/exit_code.txt", "w") as f:
        f.write(f"{proc.returncode}\n")
    results.commit()
    print(f"saved to volume inferscout-results at {run_id}/ (exit code {proc.returncode})", flush=True)
    return run_id


@app.local_entrypoint()
def main(ref: str = "main", hard_cap_min: int = 150, optional_cutoff_min: int = 90):
    run_id = run_l4.remote(ref, hard_cap_min, optional_cutoff_min)
    print(f"done: modal volume get inferscout-results {run_id}/l4_results.zip .")

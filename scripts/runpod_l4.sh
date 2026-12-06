#!/usr/bin/env bash
# InferScout Phase 5: L4 validation on a rented RunPod L4 pod.
#
# PAID. Do not start a pod without the owner's explicit OK. Estimated $1.32-$3.45
# (3-5 h at $0.44-$0.69/h, RunPod prices verified 2026-12-05; storage not included).
# See docs/gpu-runbook.md, "Run 5".
#
# Usage, from a terminal on the pod:
#   git clone https://github.com/AshrithaPola/inferscout.git && cd inferscout
#   bash scripts/runpod_l4.sh 2>&1 | tee l4_run.log
#
# What it does, in order, each step logged with the elapsed time:
#   1. checks the GPU is an L4 and records the commit
#   2. installs vLLM and the package
#   3. Phase 0 fingerprint (four scripts, each in a fresh process)
#   4. writes NEW predictions from the measured L4 fingerprint, BEFORE any sweep
#      (experiments/phase5/predictions/l4_fingerprint_*.json), next to the spec-based ones
#      already committed
#   5. serving sweeps, same levels as the T4 runs: fp16, then AWQ, then (optional) 1.5B AWQ
#   6. zips everything and prints the cost so far
#
# Budget guards (minutes since the script started):
#   OPTIONAL_CUTOFF_MIN (default 150): the optional 1.5B AWQ sweep is skipped after this.
#   HARD_CAP_MIN (default 240): no new sweep starts after this; leaves time to download and
#   stop before the 5 h cap.
# The script never stops the pod by itself unless AUTO_STOP=1 (uses `runpodctl stop pod`, which
# RunPod documents for its pods; NOT verified here). Stopping the pod can delete files outside
# the volume, so download the zip first.
#
# DRY_RUN=1 prints every command instead of running it (used by tests/test_runpod_script.py).

set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
OPTIONAL_CUTOFF_MIN="${OPTIONAL_CUTOFF_MIN:-150}"
HARD_CAP_MIN="${HARD_CAP_MIN:-240}"
RATE_USD_PER_H="${RATE_USD_PER_H:-0.69}"   # RunPod Secure Cloud L4, verified 2026-12-05
AUTO_STOP="${AUTO_STOP:-0}"
PORT="${PORT:-8000}"
RESULTS="experiments/phase1/results"
START_S=$(date +%s)
SERVER_PID=""

elapsed_min() { echo $(( ($(date +%s) - START_S) / 60 )); }
log() { echo "[$(date -u +%H:%M:%S) +$(elapsed_min) min] $*"; }
run() {
  if [ "$DRY_RUN" = "1" ]; then echo "DRY_RUN: $*"; else "$@"; fi
}

stop_server() {
  if [ -n "$SERVER_PID" ]; then
    log "stopping vLLM (pid $SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    sleep 10  # let the driver release the GPU memory before the next server starts
  fi
}
trap stop_server EXIT

start_server() {  # $1 = model, $2 = log file
  log "starting vLLM: $1"
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN: vllm serve $1 --dtype half --max-model-len 2048 --gpu-memory-utilization 0.85 --port $PORT"
    return 0
  fi
  vllm serve "$1" --dtype half --max-model-len 2048 --gpu-memory-utilization 0.85 --port "$PORT" > "$2" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 180); do  # up to 15 min for download + load
    if curl -sf "http://localhost:$PORT/health" > /dev/null; then
      log "server up"
      grep -E "GPU KV cache size" "$2" | tail -n 1 || true
      return 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "vLLM exited; last lines of $2:"; tail -n 30 "$2"; SERVER_PID=""; return 1
    fi
    sleep 5
  done
  log "vLLM did not become healthy in 15 min"; return 1
}

sweep() {  # $1 = HF model id, $2 = label, $3 = output dir name
  local out="$RESULTS/$3"
  if [ "$(elapsed_min)" -ge "$HARD_CAP_MIN" ]; then
    log "SKIP $3: past the ${HARD_CAP_MIN}-minute cap"; return 0
  fi
  run mkdir -p "$out"
  if ! start_server "$1" "$out/vllm_server.log"; then
    log "FAILED to start $1; continuing with the next variant"; stop_server; return 0
  fi
  # bench exits 1 if any request failed; log it and keep going instead of losing the paid session
  run inferscout bench --base-url "http://localhost:$PORT" --model "$1" --workload chat --concurrency 1 4 16 \
    --label "$2" --out "$out" || log "WARNING: failed requests in $3 chat (see FAILED lines above)"
  run inferscout bench --base-url "http://localhost:$PORT" --model "$1" --workload rag --concurrency 1 4 \
    --label "$2" --out "$out" || log "WARNING: failed requests in $3 rag"
  run inferscout bench --base-url "http://localhost:$PORT" --model "$1" --workload batch --concurrency 32 \
    --num-requests 128 --label "$2" --out "$out" || log "WARNING: failed requests in $3 batch"
  stop_server
  log "done: $3"
}

# ---- 1. GPU check ----
log "InferScout L4 run; commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ "$DRY_RUN" != "1" ]; then
  GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
  log "GPU: $GPU_NAME"
  case "$GPU_NAME" in
    *L4*) ;;
    *) echo "This script is for an NVIDIA L4, found '$GPU_NAME'. Stop the pod if it is the wrong type."; exit 1 ;;
  esac
fi

# ---- 2. install ----
log "installing vLLM and inferscout"
run pip install -q -r requirements-gpu.txt
run pip install -q -e ".[dev]"
run python -m pytest -q tests

# ---- 3. fingerprint (each script in its own process, as on the T4) ----
for s in 02_device_info 03_bandwidth 04_matmul 05_memory; do
  log "Phase 0: $s"
  run python "experiments/phase0/$s.py"
done

# ---- 4. predictions from the measured fingerprint, before any sweep ----
log "writing fingerprint-based predictions (before the sweeps)"
run inferscout predict-plan --model Qwen2.5-0.5B-Instruct --gpu l4 --calibration t4:fp16 \
  --json experiments/phase5/predictions/l4_fingerprint_qwen2.5-0.5b_fp16.json
run inferscout predict-plan --model Qwen2.5-0.5B-Instruct-AWQ --gpu l4 --calibration t4:awq \
  --json experiments/phase5/predictions/l4_fingerprint_qwen2.5-0.5b_awq.json
run inferscout predict-plan --model Qwen2.5-1.5B-Instruct-AWQ --gpu l4 --calibration t4:awq \
  --json experiments/phase5/predictions/l4_fingerprint_qwen2.5-1.5b_awq.json

# ---- 5. serving sweeps ----
sweep Qwen/Qwen2.5-0.5B-Instruct fp16 qwen2.5-0.5b_fp16_l4
sweep Qwen/Qwen2.5-0.5B-Instruct-AWQ awq qwen2.5-0.5b_awq_l4
if [ "$(elapsed_min)" -lt "$OPTIONAL_CUTOFF_MIN" ]; then
  sweep Qwen/Qwen2.5-1.5B-Instruct-AWQ awq qwen2.5-1.5b_awq_l4
else
  log "SKIP optional 1.5B AWQ: past the ${OPTIONAL_CUTOFF_MIN}-minute cutoff"
fi

# ---- 6. package results ----
log "zipping results"
run zip -qr l4_results.zip experiments/phase0/results experiments/phase5/predictions $RESULTS
MIN=$(elapsed_min)
COST=$(awk -v m="$MIN" -v r="$RATE_USD_PER_H" 'BEGIN { printf "%.2f", m / 60 * r }')
log "finished after $MIN min: about \$$COST at \$$RATE_USD_PER_H/h so far (GPU time only)"
echo
echo "NEXT: download l4_results.zip (Jupyter file browser), then STOP AND TERMINATE THE POD."
echo "Log the session in the README budget tracker: date / RunPod / L4 / hours / cost."
if [ "$AUTO_STOP" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  log "AUTO_STOP=1: stopping pod $RUNPOD_POD_ID in 10 minutes (Ctrl-C to cancel)"
  run sleep 600
  run runpodctl stop pod "$RUNPOD_POD_ID"
fi

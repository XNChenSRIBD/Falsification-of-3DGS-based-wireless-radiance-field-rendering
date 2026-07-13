#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/xnchen/projects/rfid_sample_scale_experiments}"
CONDA="${CONDA:-/home/xnchen/miniconda3/bin/conda}"
ENV_NAME="${ENV_NAME:-gsrf_py310}"
QUEUE_PID="${QUEUE_PID:-}"
POLL_SECONDS="${POLL_SECONDS:-300}"

log_msg() {
  echo "[$(date '+%F %T')] $*"
}

if [[ -n "$QUEUE_PID" ]]; then
  log_msg "Waiting for queue PID $QUEUE_PID"
  while kill -0 "$QUEUE_PID" 2>/dev/null; do
    sleep "$POLL_SECONDS"
  done
else
  log_msg "Waiting until no run_rfid_sample_scale_queue.sh process remains"
  while pgrep -f "run_rfid_sample_scale_queue.sh" >/dev/null 2>&1; do
    sleep "$POLL_SECONDS"
  done
fi

log_msg "Training queue finished or exited; starting timing pass"
bash "$ROOT/run_sample_scale_timing.sh"

log_msg "Timing pass complete; collecting summary tables and figures"
cd "$ROOT"
"$CONDA" run --no-capture-output -n "$ENV_NAME" python "$ROOT/collect_sample_scale_results.py"

log_msg "Sample-scale postprocess finished"

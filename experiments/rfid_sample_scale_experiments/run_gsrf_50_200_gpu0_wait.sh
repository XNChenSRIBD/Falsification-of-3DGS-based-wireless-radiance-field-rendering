#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/xnchen/projects/rfid_sample_scale_experiments"
cd "$ROOT"

echo "[$(date '+%F %T')] Waiting for GPU0 to become free enough for GSRF k0050/k0200"
while true; do
  raw="$(nvidia-smi --id=0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)"
  util="$(echo "$raw" | awk -F, '{gsub(/ /, "", $1); print $1}')"
  mem="$(echo "$raw" | awk -F, '{gsub(/ /, "", $2); print $2}')"
  if [[ "$mem" -lt 1000 && "$util" -lt 20 ]]; then
    echo "[$(date '+%F %T')] GPU0 free: util=${util}%, mem=${mem}MiB"
    break
  fi
  echo "[$(date '+%F %T')] GPU0 busy: util=${util}%, mem=${mem}MiB; sleeping 300s"
  sleep 300
done

export GPU=0
export METHODS="gsrf"
export SIZES="k0050 k0200"
export ITERATIONS=30000
./run_rfid_sample_scale_queue.sh

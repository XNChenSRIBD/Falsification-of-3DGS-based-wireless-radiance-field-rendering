#!/usr/bin/env bash
set -euo pipefail

: "${WRFGS_ROOT:?Set WRFGS_ROOT to the patched clean WRF-GS+ checkout}"
: "${CONFIG:?Set CONFIG to a completed radial-warp YAML file}"
: "${OUTPUT:?Set OUTPUT to a new result directory}"

PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
COUNT="${COUNT:-1225}"
AMPLITUDES="${AMPLITUDES:--0.25 -0.15 -0.08 0.08 0.15 0.25}"
read -r -a amplitude_args <<< "$AMPLITUDES"

cd "$WRFGS_ROOT"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" \
  radial_warp/run_sinusoid_smoke_gt_mse.py \
  --config "$CONFIG" \
  --count "$COUNT" \
  --amplitudes "${amplitude_args[@]}" \
  --progress-every 25 \
  --output "$OUTPUT"

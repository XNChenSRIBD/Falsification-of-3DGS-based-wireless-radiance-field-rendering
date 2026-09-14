#!/usr/bin/env bash
set -euo pipefail

: "${WRFGS_ROOT:?Set WRFGS_ROOT to the patched clean WRF-GS+ checkout}"
: "${DATA_WORKDIR:?Set DATA_WORKDIR to the N=50 WRF-style work directory}"
: "${MODEL_DIR:?Set MODEL_DIR for checkpoints and metrics}"

PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
ITERATIONS="${ITERATIONS:-30000}"

mkdir -p "$MODEL_DIR"
cd "$DATA_WORKDIR"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$WRFGS_ROOT/train_gsrf_metrics.py" \
  --disable_viewer \
  --gpu 0 \
  --iterations "$ITERATIONS" \
  --test_iterations "$ITERATIONS" \
  --save_iterations "$ITERATIONS" \
  --checkpoint_iterations "$ITERATIONS" \
  --model_path "$MODEL_DIR"

latest_summary="$(find "$DATA_WORKDIR/logs" \
  -path "*/$ITERATIONS/gsrf_style_summary.json" \
  -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
if [[ -z "$latest_summary" ]]; then
  echo "Training finished, but no GSRF-style summary was found" >&2
  exit 1
fi

mkdir -p "$MODEL_DIR/eval_gsrf_metrics"
cp "$latest_summary" "$MODEL_DIR/eval_gsrf_metrics/gsrf_style_summary.json"
cp "$(dirname "$latest_summary")/gsrf_style_metrics.csv" \
  "$MODEL_DIR/eval_gsrf_metrics/gsrf_style_metrics.csv"

echo "Gaussian checkpoint: $MODEL_DIR/chkpnt${ITERATIONS}.pth"
echo "Deformation checkpoint: $MODEL_DIR/deform/iteration_${ITERATIONS}/deform.pth"
echo "Baseline metrics: $MODEL_DIR/eval_gsrf_metrics/gsrf_style_summary.json"

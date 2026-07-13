#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/xnchen/projects/sionna_c1_200_800_norm50_benchmark}"
PROJECT="${PROJECT:-/home/xnchen/projects/sionna_nerf2_pseudospectrum}"
CONDA="${CONDA:-/home/xnchen/miniconda3/bin/conda}"
ENV_NAME="${ENV_NAME:-gsrf_py310}"
GSRF_GPU="${GSRF_GPU:-1}"
WRF_GPU="${WRF_GPU:-0}"
ITERATIONS="${ITERATIONS:-30000}"
TAG="${TAG:-k0200}"
GSRF_ROOT="${GSRF_ROOT:-/home/xnchen/projects/GSRF-repro/src}"
WRF_ROOT="${WRF_ROOT:-/home/xnchen/projects/WRF-GSplus}"

mkdir -p "$ROOT/logs" "$ROOT/results/wrfgsplus" "$ROOT/results/gsrf"

log_msg() {
  echo "[$(date '+%F %T')] $*"
}

log_msg "PREPARE C1 200/800 NORM50 DATA"
(
  cd "$PROJECT"
  "$CONDA" run --no-capture-output -n "$ENV_NAME" python prepare_c1_200_800_norm50_benchmark.py
) 2>&1 | tee "$ROOT/logs/prepare.log"

run_wrfgsplus() {
  local workdir="$ROOT/data/wrf/$TAG"
  local model_path="$ROOT/results/wrfgsplus/$TAG"
  local summary="$model_path/eval_gsrf_metrics/gsrf_style_summary.json"
  if [[ -f "$summary" ]]; then
    log_msg "SKIP WRF-GSplus norm50: summary exists"
    return
  fi
  mkdir -p "$model_path"
  log_msg "START WRF-GSplus norm50 on GPU ${WRF_GPU}"
  (
    cd "$workdir"
    CUDA_VISIBLE_DEVICES="$WRF_GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python "$WRF_ROOT/train_gsrf_metrics.py" \
        --disable_viewer \
        --gpu 0 \
        --iterations "$ITERATIONS" \
        --test_iterations "$ITERATIONS" \
        --save_iterations "$ITERATIONS" \
        --checkpoint_iterations "$ITERATIONS" \
        --model_path "$model_path"
    latest_summary="$(find "$workdir/logs" -path "*/$ITERATIONS/gsrf_style_summary.json" -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
    if [[ -z "$latest_summary" ]]; then
      echo "Missing WRF-GSplus summary" >&2
      exit 1
    fi
    mkdir -p "$model_path/eval_gsrf_metrics"
    cp "$latest_summary" "$model_path/eval_gsrf_metrics/gsrf_style_summary.json"
    cp "$(dirname "$latest_summary")/gsrf_style_metrics.csv" "$model_path/eval_gsrf_metrics/gsrf_style_metrics.csv"
  ) 2>&1 | tee "$ROOT/logs/wrfgsplus_${TAG}.log"
  log_msg "DONE WRF-GSplus norm50"
}

run_gsrf() {
  local model_path="$ROOT/results/gsrf/$TAG/scale"
  local summary="$model_path/inference_iter${ITERATIONS}/summary.json"
  if [[ -f "$summary" ]]; then
    log_msg "SKIP GSRF norm50: summary exists"
    return
  fi
  log_msg "START GSRF norm50 on GPU ${GSRF_GPU}"
  (
    cd "$GSRF_ROOT"
    CUDA_VISIBLE_DEVICES="$GSRF_GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python train_rfid.py \
        --config arguments/configs/rfid/exp1.yaml \
        --dataset "$TAG" \
        --input_data_folder "$ROOT/data/pe_gsrf" \
        --log_base_folder "$ROOT/results/gsrf" \
        --exp_name scale \
        --split_method files \
        --iterations "$ITERATIONS"
    CUDA_VISIBLE_DEVICES="$GSRF_GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python inference_rfid.py \
        --config arguments/configs/rfid/exp1.yaml \
        --dataset "$TAG" \
        --input_data_folder "$ROOT/data/pe_gsrf" \
        --log_base_folder "$ROOT/results/gsrf" \
        --exp_name scale \
        --model_path "$model_path" \
        --output_dir "$model_path/inference_iter${ITERATIONS}" \
        --split_method files \
        --iterations "$ITERATIONS"
  ) 2>&1 | tee "$ROOT/logs/gsrf_${TAG}.log"
  log_msg "DONE GSRF norm50"
}

run_wrfgsplus &
wrf_pid=$!
run_gsrf &
gsrf_pid=$!

log_msg "Launched WRF-GSplus PID=${wrf_pid}, GSRF PID=${gsrf_pid}"
wait "$wrf_pid"
wait "$gsrf_pid"
log_msg "ALL C1 200/800 NORM50 RUNS FINISHED"

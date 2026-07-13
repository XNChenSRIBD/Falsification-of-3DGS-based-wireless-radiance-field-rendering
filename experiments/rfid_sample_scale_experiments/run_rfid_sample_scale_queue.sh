#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/xnchen/projects/rfid_sample_scale_experiments}"
CONDA="${CONDA:-/home/xnchen/miniconda3/bin/conda}"
ENV_NAME="${ENV_NAME:-gsrf_py310}"
GPU="${GPU:-0}"
ITERATIONS="${ITERATIONS:-30000}"
PE_ROOT="${PE_ROOT:-/home/xnchen/projects/pe_lrsf_nerf2_rfid}"
GSRF_ROOT="${GSRF_ROOT:-/home/xnchen/projects/GSRF-repro/src}"
WRF_ROOT="${WRF_ROOT:-/home/xnchen/projects/WRF-GSplus}"
PE_CONFIG="${PE_CONFIG:-$PE_ROOT/saved_configs/pe_lrsf_cp_slotmix_R64_M2_K12_active8_bs128_e320_current_best_args_mse0p010008_p500p006230_20260531.yaml}"
SIZES=(${SIZES:-k0800 k1600 k2400 k3200 k4000 k4898_full})
METHODS=(${METHODS:-pe_lrsf wrfgsplus gsrf})

mkdir -p "$ROOT/logs" "$ROOT/results/pe_lrsf" "$ROOT/results/gsrf" "$ROOT/results/wrfgsplus"

log_msg() {
  echo "[$(date '+%F %T')] $*"
}

run_pe_lrsf() {
  local tag="$1"
  local run_name="scale_${tag}_cp_slotmix_R64_M2_K12_top8_raw_bs128_e320_div003"
  local run_dir="$ROOT/results/pe_lrsf/$run_name"
  local summary="$run_dir/eval_gsrf_metrics/summary.json"
  if [[ -f "$summary" ]]; then
    log_msg "SKIP PE-LRSF $tag: $summary exists"
    return
  fi
  log_msg "START PE-LRSF $tag"
  (
    cd "$PE_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python -m pe_lrsf.train_cp_slotmix \
        --config "$PE_CONFIG" \
        --data_dir "$ROOT/data/pe_gsrf/$tag" \
        --results_dir "$ROOT/results/pe_lrsf" \
        --run_name "$run_name"
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python -m pe_lrsf.eval_cp_slotmix \
        --checkpoint "$run_dir/best_mse.pt" \
        --output_dir "$run_dir/eval_gsrf_metrics" \
        --batch_size 128
  ) 2>&1 | tee "$ROOT/logs/pe_lrsf_${tag}.log"
  log_msg "DONE PE-LRSF $tag"
}

run_wrfgsplus() {
  local tag="$1"
  local workdir="$ROOT/data/wrf/$tag"
  local model_path="$ROOT/results/wrfgsplus/$tag"
  local summary="$model_path/eval_gsrf_metrics/gsrf_style_summary.json"
  if [[ -f "$summary" ]]; then
    log_msg "SKIP WRF-GSplus $tag: $summary exists"
    return
  fi
  mkdir -p "$model_path"
  log_msg "START WRF-GSplus $tag"
  (
    cd "$workdir"
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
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
      echo "Missing WRF-GSplus summary for $tag" >&2
      exit 1
    fi
    mkdir -p "$model_path/eval_gsrf_metrics"
    cp "$latest_summary" "$model_path/eval_gsrf_metrics/gsrf_style_summary.json"
    cp "$(dirname "$latest_summary")/gsrf_style_metrics.csv" "$model_path/eval_gsrf_metrics/gsrf_style_metrics.csv"
  ) 2>&1 | tee "$ROOT/logs/wrfgsplus_${tag}.log"
  log_msg "DONE WRF-GSplus $tag"
}

run_gsrf() {
  local tag="$1"
  local model_path="$ROOT/results/gsrf/$tag/scale"
  local summary="$model_path/inference_iter${ITERATIONS}/summary.json"
  if [[ -f "$summary" ]]; then
    log_msg "SKIP GSRF $tag: $summary exists"
    return
  fi
  mkdir -p "$ROOT/results/gsrf"
  log_msg "START GSRF $tag"
  (
    cd "$GSRF_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python train_rfid.py \
        --config arguments/configs/rfid/exp1.yaml \
        --dataset "$tag" \
        --input_data_folder "$ROOT/data/pe_gsrf" \
        --log_base_folder "$ROOT/results/gsrf" \
        --exp_name scale \
        --split_method files \
        --iterations "$ITERATIONS"
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python inference_rfid.py \
        --config arguments/configs/rfid/exp1.yaml \
        --dataset "$tag" \
        --input_data_folder "$ROOT/data/pe_gsrf" \
        --log_base_folder "$ROOT/results/gsrf" \
        --exp_name scale \
        --model_path "$model_path" \
        --output_dir "$model_path/inference_iter${ITERATIONS}" \
        --split_method files \
        --iterations "$ITERATIONS"
  ) 2>&1 | tee "$ROOT/logs/gsrf_${tag}.log"
  log_msg "DONE GSRF $tag"
}

for method in "${METHODS[@]}"; do
  for tag in "${SIZES[@]}"; do
    case "$method" in
      pe_lrsf) run_pe_lrsf "$tag" ;;
      wrfgsplus) run_wrfgsplus "$tag" ;;
      gsrf) run_gsrf "$tag" ;;
      *) echo "Unknown method: $method" >&2; exit 2 ;;
    esac
  done
done

log_msg "ALL REQUESTED SAMPLE-SCALE RUNS FINISHED"

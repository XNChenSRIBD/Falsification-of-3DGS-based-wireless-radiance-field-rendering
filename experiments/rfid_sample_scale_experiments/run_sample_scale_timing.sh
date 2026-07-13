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
SIZES=(${SIZES:-k0800 k1600 k2400 k3200 k4000 k4898_full})
METHODS=(${METHODS:-pe_lrsf wrfgsplus gsrf})
PE_RUN_SUFFIX="${PE_RUN_SUFFIX:-cp_slotmix_R64_M2_K12_top8_raw_bs128_e320_div003}"
WARMUP="${WARMUP:-100}"
REPEATS="${REPEATS:-1000}"

mkdir -p "$ROOT/logs"

log_msg() {
  echo "[$(date '+%F %T')] $*"
}

run_pe_lrsf_timing() {
  local tag="$1"
  local run_dir="$ROOT/results/pe_lrsf/scale_${tag}_${PE_RUN_SUFFIX}"
  local ckpt="$run_dir/best_mse.pt"
  local out="$run_dir/timing/single_tx_timing.json"
  if [[ -f "$out" ]]; then
    log_msg "SKIP PE-LRSF timing $tag"
    return
  fi
  if [[ ! -f "$ckpt" ]]; then
    log_msg "WAIT PE-LRSF timing $tag: missing $ckpt"
    return
  fi
  log_msg "START PE-LRSF timing $tag"
  (
    cd "$PE_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python -m pe_lrsf.benchmark_single_tx \
        --checkpoint "$ckpt" \
        --warmup "$WARMUP" \
        --repeats "$REPEATS" \
        --output "$out"
  ) 2>&1 | tee "$ROOT/logs/timing_pe_lrsf_${tag}.log"
  log_msg "DONE PE-LRSF timing $tag"
}

run_wrfgsplus_timing() {
  local tag="$1"
  local workdir="$ROOT/data/wrf/$tag"
  local model_path="$ROOT/results/wrfgsplus/$tag"
  local out="$model_path/timing/wrfgsplus_single_tx_timing.json"
  local ckpt="$model_path/chkpnt${ITERATIONS}.pth"
  if [[ -f "$out" ]]; then
    log_msg "SKIP WRF-GSplus timing $tag"
    return
  fi
  if [[ ! -f "$ckpt" ]]; then
    ckpt="$(find "$model_path" -maxdepth 2 -name 'chkpnt*.pth' 2>/dev/null | sort | tail -1 || true)"
  fi
  if [[ -z "$ckpt" || ! -f "$ckpt" ]]; then
    log_msg "WAIT WRF-GSplus timing $tag: missing checkpoint"
    return
  fi
  log_msg "START WRF-GSplus timing $tag"
  (
    cd "$workdir"
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python "$WRF_ROOT/wrfgsplus_single_tx_timing.py" \
        --source_path data_test200 \
        --model_path "$model_path" \
        --checkpoint "$ckpt" \
        --warmup "$WARMUP" \
        --repeats "$REPEATS" \
        --include-magnitude \
        --output "$out"
  ) 2>&1 | tee "$ROOT/logs/timing_wrfgsplus_${tag}.log"
  log_msg "DONE WRF-GSplus timing $tag"
}

run_gsrf_timing() {
  local tag="$1"
  local model_path="$ROOT/results/gsrf/$tag/scale"
  local ckpt="$model_path/chkpnt${ITERATIONS}.pth"
  local out="$model_path/timing/single_render_timing.json"
  if [[ -f "$out" ]]; then
    log_msg "SKIP GSRF timing $tag"
    return
  fi
  if [[ ! -f "$ckpt" ]]; then
    log_msg "WAIT GSRF timing $tag: missing $ckpt"
    return
  fi
  log_msg "START GSRF timing $tag"
  (
    cd "$GSRF_ROOT"
    CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
      python gsrf_single_render_benchmark.py \
        --config arguments/configs/rfid/exp1.yaml \
        --dataset "$tag" \
        --input_data_folder "$ROOT/data/pe_gsrf" \
        --model_path "$model_path" \
        --checkpoint "$ckpt" \
        --split_method files \
        --iterations "$ITERATIONS" \
        --warmup "$WARMUP" \
        --repeats "$REPEATS" \
        --output "$out"
  ) 2>&1 | tee "$ROOT/logs/timing_gsrf_${tag}.log"
  log_msg "DONE GSRF timing $tag"
}

for method in "${METHODS[@]}"; do
  for tag in "${SIZES[@]}"; do
    case "$method" in
      pe_lrsf) run_pe_lrsf_timing "$tag" ;;
      wrfgsplus) run_wrfgsplus_timing "$tag" ;;
      gsrf) run_gsrf_timing "$tag" ;;
      *) echo "Unknown method: $method" >&2; exit 2 ;;
    esac
  done
done

log_msg "TIMING PASS FINISHED FOR AVAILABLE CHECKPOINTS"

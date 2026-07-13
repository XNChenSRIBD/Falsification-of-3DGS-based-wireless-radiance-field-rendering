#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT="${ROOT:-${REPO_ROOT}/workdirs/sionna_c1_tx2000}"
GSRF_REPO="${GSRF_REPO:-${REPO_ROOT}/methods/gsrf}"
WRF_REPO="${WRF_REPO:-${REPO_ROOT}/methods/wrfgsplus}"
CONDA="${CONDA:-${HOME}/miniconda3/etc/profile.d/conda.sh}"

mkdir -p "${ROOT}/logs" "${ROOT}/results/gsrf/k0200" "${ROOT}/results/wrfgsplus/k0200"

run_wrfgsplus() {
  source "${CONDA}"
  conda activate gsrf_py310
  export CUDA_VISIBLE_DEVICES=0
  export PYTHONPATH="${WRF_REPO}:${PYTHONPATH:-}"
  cd "${ROOT}/data/wrf/k0200"
  python "${WRF_REPO}/train_gsrf_metrics.py" \
    --source_path "${ROOT}/data/wrf/k0200" \
    --model_path "${ROOT}/results/wrfgsplus/k0200" \
    --iterations 30000 \
    --test_iterations 30000 \
    --save_iterations 30000 \
    --checkpoint_iterations 30000 \
    --disable_viewer \
    --gpu 0

  latest_log=$(find "${ROOT}/data/wrf/k0200/logs" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)
  if [[ -n "${latest_log}" && -f "${latest_log}/30000/gsrf_style_summary.json" ]]; then
    mkdir -p "${ROOT}/results/wrfgsplus/k0200/eval_gsrf_metrics"
    cp "${latest_log}/30000/gsrf_style_summary.json" "${ROOT}/results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_summary.json"
    cp "${latest_log}/30000/gsrf_style_metrics.csv" "${ROOT}/results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_metrics.csv"
  fi
}

run_gsrf() {
  source "${CONDA}"
  conda activate gsrf_py310
  export CUDA_VISIBLE_DEVICES=1
  cd "${GSRF_REPO}"
  python train_rfid.py \
    --config arguments/configs/rfid/exp1.yaml \
    --input_data_folder "${ROOT}/data/pe_gsrf" \
    --log_base_folder "${ROOT}/results/gsrf" \
    --dataset k0200 \
    --exp_name scale \
    --split_method files \
    --train_index_path train_index.txt \
    --test_index_path test_index.txt \
    --data_device cuda:0

  python inference_rfid.py \
    --config arguments/configs/rfid/exp1.yaml \
    --input_data_folder "${ROOT}/data/pe_gsrf" \
    --log_base_folder "${ROOT}/results/gsrf" \
    --dataset k0200 \
    --exp_name scale \
    --split_method files \
    --train_index_path train_index.txt \
    --test_index_path test_index.txt \
    --data_device cuda:0 \
    --output_dir "${ROOT}/results/gsrf/k0200/scale/inference_iter30000"
}

if [[ "${1:-}" == "wrf" ]]; then
  run_wrfgsplus
elif [[ "${1:-}" == "gsrf" ]]; then
  run_gsrf
else
  nohup bash "$0" wrf > "${ROOT}/logs/wrfgsplus_k0200.out" 2>&1 < /dev/null &
  echo $! > "${ROOT}/logs/wrfgsplus_k0200.pid"
  nohup bash "$0" gsrf > "${ROOT}/logs/gsrf_k0200.out" 2>&1 < /dev/null &
  echo $! > "${ROOT}/logs/gsrf_k0200.pid"
  echo "WRF-GSplus PID=$(cat "${ROOT}/logs/wrfgsplus_k0200.pid")"
  echo "GSRF PID=$(cat "${ROOT}/logs/gsrf_k0200.pid")"
fi

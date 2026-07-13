#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/xnchen/miniconda3/envs/gsrf_py310/bin/python}"
DATA_DIR="${DATA_DIR:-/home/xnchen/projects/GSRF-repro/src/data/rfid}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/round3}"
STAGE1_OUT_DIR="${STAGE1_OUT_DIR:-${PROJECT_DIR}/outputs}"
ANGLE_STEPS="${ANGLE_STEPS:-10000}"

EXTRA_ARGS=()
if [[ "${FORCE:-0}" == "1" ]]; then EXTRA_ARGS+=("--force"); fi

cd "${PROJECT_DIR}"
"${PYTHON_BIN}" -m src.run_round3 \
  --data_dir "${DATA_DIR}" \
  --stage1_out_dir "${STAGE1_OUT_DIR}" \
  --out_dir "${OUT_DIR}" \
  --seed 0 \
  --rank 64 \
  --angle_steps "${ANGLE_STEPS}" \
  "${EXTRA_ARGS[@]}"

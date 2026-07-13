#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/xnchen/miniconda3/envs/gsrf_py310/bin/python}"
DATA_DIR="${DATA_DIR:-/home/xnchen/projects/GSRF-repro/src/data/rfid}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs}"
MAX_STEPS="${MAX_STEPS:-8000}"

cd "${PROJECT_DIR}"
"${PYTHON_BIN}" -m src.run_stage0_tier0 \
  --data_dir "${DATA_DIR}" \
  --out_dir "${OUT_DIR}" \
  --seed 0 \
  --max_steps "${MAX_STEPS}"

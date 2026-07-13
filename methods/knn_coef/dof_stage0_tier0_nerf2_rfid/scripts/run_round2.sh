#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/xnchen/miniconda3/envs/gsrf_py310/bin/python}"
DATA_DIR="${DATA_DIR:-/home/xnchen/projects/GSRF-repro/src/data/rfid}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/round2}"
STAGE1_OUT_DIR="${STAGE1_OUT_DIR:-${PROJECT_DIR}/outputs}"
TIER0_STEPS="${TIER0_STEPS:-5000}"
TIER0_STEPS_SMALL="${TIER0_STEPS_SMALL:-4000}"
HASH_STEPS="${HASH_STEPS:-20000}"
HASH_STEPS_DENSITY="${HASH_STEPS_DENSITY:-12000}"

EXTRA_ARGS=()
if [[ "${SKIP_T3:-0}" == "1" ]]; then EXTRA_ARGS+=("--skip_t3"); fi
if [[ "${SKIP_T4:-0}" == "1" ]]; then EXTRA_ARGS+=("--skip_t4"); fi
if [[ "${SKIP_T5:-0}" == "1" ]]; then EXTRA_ARGS+=("--skip_t5"); fi
if [[ "${SKIP_T5_HASH:-0}" == "1" ]]; then EXTRA_ARGS+=("--skip_t5_hash"); fi
if [[ "${SKIP_T6:-0}" == "1" ]]; then EXTRA_ARGS+=("--skip_t6"); fi
if [[ "${FORCE:-0}" == "1" ]]; then EXTRA_ARGS+=("--force"); fi

cd "${PROJECT_DIR}"
"${PYTHON_BIN}" -m src.run_round2 \
  --data_dir "${DATA_DIR}" \
  --out_dir "${OUT_DIR}" \
  --stage1_out_dir "${STAGE1_OUT_DIR}" \
  --seed 0 \
  --tier0_steps "${TIER0_STEPS}" \
  --tier0_steps_small "${TIER0_STEPS_SMALL}" \
  --hash_steps "${HASH_STEPS}" \
  --hash_steps_density "${HASH_STEPS_DENSITY}" \
  "${EXTRA_ARGS[@]}"

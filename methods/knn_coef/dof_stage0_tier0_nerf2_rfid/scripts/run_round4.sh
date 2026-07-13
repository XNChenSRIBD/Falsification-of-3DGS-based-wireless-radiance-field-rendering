#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid"
PY="/home/xnchen/miniconda3/envs/gsrf_py310/bin/python"

cd "$ROOT"
mkdir -p logs outputs/round4

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

"$PY" -m src.run_round4 "$@" 2>&1 | tee logs/round4.out

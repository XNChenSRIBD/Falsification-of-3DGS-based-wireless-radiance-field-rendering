#!/usr/bin/env bash
set -euo pipefail

: "${WRFGS_ROOT:?Set WRFGS_ROOT to the patched WRF-GS+ checkout}"
: "${DATA_ROOT:?Set DATA_ROOT to the WRF-style NeRF2 data directory}"

PYTHON="${PYTHON:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$WRFGS_ROOT/results/strict_capacity_k0050}"
SPLIT_NAME="${SPLIT_NAME:-k0050}"
TRAIN_INDEX="${TRAIN_INDEX:-$DATA_ROOT/train_index.txt}"
TEST_INDEX="${TEST_INDEX:-$DATA_ROOT/test_index.txt}"
CAPACITIES="${CAPACITIES:-20000 50000 100000 200000}"
COARSE_ITERATIONS="${COARSE_ITERATIONS:-5000}"
FULL_ITERATIONS="${FULL_ITERATIONS:-20000}"
GPU="${GPU:-0}"

read -r -a CAPACITY_ARRAY <<< "$CAPACITIES"
cd "$WRFGS_ROOT"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" run_strict_capacity.py \
  --project-root "$WRFGS_ROOT" \
  --data-root "$DATA_ROOT" \
  --train-index "$TRAIN_INDEX" \
  --test-index "$TEST_INDEX" \
  --output-root "$OUTPUT_ROOT" \
  --split-name "$SPLIT_NAME" \
  --capacities "${CAPACITY_ARRAY[@]}" \
  --coarse-iterations "$COARSE_ITERATIONS" \
  --full-iterations "$FULL_ITERATIONS" \
  --seed 0

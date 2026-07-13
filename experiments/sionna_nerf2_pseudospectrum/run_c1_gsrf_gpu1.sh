#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/xnchen/projects/sionna_c1_200_800_benchmark}"
CONDA="${CONDA:-/home/xnchen/miniconda3/bin/conda}"
ENV_NAME="${ENV_NAME:-gsrf_py310}"
GSRF_ROOT="${GSRF_ROOT:-/home/xnchen/projects/GSRF-repro/src}"
TAG="${TAG:-k0200}"
ITERATIONS="${ITERATIONS:-30000}"
GPU="${GPU:-1}"

cd "$GSRF_ROOT"
CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
  python train_rfid.py \
    --config arguments/configs/rfid/exp1.yaml \
    --dataset "$TAG" \
    --input_data_folder "$ROOT/data/pe_gsrf" \
    --log_base_folder "$ROOT/results/gsrf" \
    --exp_name scale \
    --split_method files \
    --iterations "$ITERATIONS"

CUDA_VISIBLE_DEVICES="$GPU" "$CONDA" run --no-capture-output -n "$ENV_NAME" \
  python inference_rfid.py \
    --config arguments/configs/rfid/exp1.yaml \
    --dataset "$TAG" \
    --input_data_folder "$ROOT/data/pe_gsrf" \
    --log_base_folder "$ROOT/results/gsrf" \
    --exp_name scale \
    --model_path "$ROOT/results/gsrf/$TAG/scale" \
    --output_dir "$ROOT/results/gsrf/$TAG/scale/inference_iter${ITERATIONS}" \
    --split_method files \
    --iterations "$ITERATIONS"

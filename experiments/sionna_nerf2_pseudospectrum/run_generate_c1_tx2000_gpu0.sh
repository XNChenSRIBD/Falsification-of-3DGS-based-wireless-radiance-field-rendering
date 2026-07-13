#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/xnchen/projects/sionna_nerf2_pseudospectrum
ROOT=${PROJECT}/outputs/c1_fixed_rx_tx2000_stratified20_depth6_nodiff

cd "${PROJECT}"
source /home/xnchen/miniconda3/etc/profile.d/conda.sh
conda activate dist_sensing
export CUDA_VISIBLE_DEVICES=0

mkdir -p "${ROOT}/logs"
nohup python generate_c1_tx2000_from_positions.py \
  --tx-positions "${PROJECT}/outputs/c1_tx2000_stratified20_fast_preview/tx_positions.npy" \
  --train-indices "${PROJECT}/outputs/c1_tx2000_stratified20_fast_preview/train_indices.npy" \
  --test-indices "${PROJECT}/outputs/c1_tx2000_stratified20_fast_preview/test_indices.npy" \
  --output-dir "${ROOT}" \
  --seed 20260623 \
  --max-depth 6 \
  --max-num-paths-per-src 20000 \
  --samples-per-src 1000000 \
  > "${ROOT}/logs/generate.out" 2>&1 < /dev/null &

pid=$!
echo "${pid}" > "${ROOT}/logs/generate.pid"
echo "${pid}"

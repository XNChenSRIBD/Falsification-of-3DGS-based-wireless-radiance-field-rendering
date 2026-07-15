# Strict WRF-2DGS

This folder reproduces the final **strict dimensional conversion** of WRF-GS+
used in our NeRF2/RFID experiments. It is not the earlier stand-alone learned
2DGS prototype. The WRF-GS+ Tx-query network, losses, optimizer groups,
initialization logic, and densification policy are retained; only the
3D-specific representation and rendering operations are removed.

## What changes

| WRF-GS+ | Strict WRF-2DGS |
|---|---|
| 3D center `(x,y,z)` | angular-canvas center `(x,y)` |
| 3D scale and quaternion | 2D scale and in-plane angle |
| camera/spherical projection | removed from each forward pass |
| camera-space depth | removed |
| tile/depth radix sort | stable per-tile Gaussian-index order |
| CUDA alpha compositing/backward | retained and specialized for direct 2D inputs |

The query network remains the WRF-GS+ network: raw Tx coordinates, six Tx
Fourier bands, ten Gaussian-coordinate Fourier bands, a `39 -> 256 -> 90`
position network, and an eight-layer width-256 trunk. It has exactly 564,581
parameters. Each 2D Gaussian contributes nine bank parameters: center 2,
SH0 signal 3, opacity 1, scale 2, and angle 1.

Training keeps the WRF-GS+ objective

```text
0.8 * L1 + 0.2 * (1 - SSIM)
```

and its clone/split/prune densification. Initialization follows the strict
comparison protocol: WRF-GS+ random 3D initialization is projected once from
the fixed Rx onto the angular canvas, after which training and rendering are
entirely 2D. See [DESIGN.md](DESIGN.md) for the complete mapping.

## Installation

Use a clean WRF-GS+ checkout at upstream commit `e564f31`. Keep this checkout
separate from the standard 3D checkout used by the radial-warp experiment.

```bash
git clone --recursive https://github.com/XNChenSRIBD/WRF-GSplus.git wrfgsplus-2d
cd wrfgsplus-2d
git checkout e564f31
git submodule update --init --recursive
cd ..

python Falsification-of-3DGS-based-wireless-radiance-field-rendering/methods/wrf_2dgs_strict/install_overlay.py \
  --wrfgsplus-root wrfgsplus-2d

cd wrfgsplus-2d
conda env create --file environment.yml
conda activate wrfgsplus
pip install -v ./submodules/simple-knn
pip install -v ./submodules/fused-ssim
pip install -v ./submodules/diff-gaussian-rasterization
```

`install_overlay.py --check-only` validates the pinned base and CUDA patch
without writing. The patch adds a `preprojected_2d` rasterizer branch; the
ordinary 3D branch remains available in the patched checkout.

## Data layout

`DATA_ROOT` must contain the same WRF-style files used by WRF-GS+:

```text
DATA_ROOT/
  gateway_info.yml
  tx_pos.csv
  train_index.txt
  test_index.txt
  spectrum/00001.png ...
```

The fixed nested-FPS splits can be regenerated with
`experiments/rfid_sample_scale_experiments/make_rfid_sample_scale_splits.py`.
Use the same `train_index.txt` and official 1,225-Tx `test_index.txt` for all
methods.

## Smoke tests

Run these commands from the patched WRF-GS+ root after rebuilding the CUDA
extension:

```bash
python smoke_direct_2d_cuda.py
python smoke_strict_wrf_2dgs.py
RFID_DATA_ROOT=/path/to/DATA_ROOT python smoke_wrfgs_projection_to_2d.py
```

They cover deterministic forward rendering, finite-difference gradients,
query-head gradients, densification/optimizer-state migration, checkpoint
restore, and rendering after densification.

## Capacity experiment

```bash
export WRFGS_ROOT=/path/to/wrfgsplus-2d
export DATA_ROOT=/path/to/k0050/data_test200
export OUTPUT_ROOT=$WRFGS_ROOT/results/strict_capacity_k0050
export GPU=0
bash Falsification-of-3DGS-based-wireless-radiance-field-rendering/methods/wrf_2dgs_strict/run_nerf2_capacity.sh
```

Override `CAPACITIES`, `COARSE_ITERATIONS`, `FULL_ITERATIONS`, and
`SPLIT_NAME` through environment variables. The default sweep is
`20k, 50k, 100k, 200k`, followed by a 20k-iteration run at the capacity with
the lowest coarse validation MSE p50.

## Reference results

The compact machine-readable record is
[`reference_results/summary.json`](reference_results/summary.json). On an RTX
A5000, the best observed N=50 full run used 100,000 initial and 53,702 final
Gaussians, with MSE mean/p50 `0.026031/0.020159` and `13.248 ms/Tx`. The N=200
selected full run produced MSE mean/p50 `0.020736/0.015825` and `9.299 ms/Tx`.
Timing includes the complete Tx query, direct 2D CUDA rasterizer, and complex
magnitude.

## Contents

- `overlay/`: files copied into the pinned WRF-GS+ checkout.
- `patches/direct_2d_rasterizer.patch`: CUDA/PyTorch direct-2D forward and backward path.
- `install_overlay.py`: guarded, idempotent installer.
- `run_nerf2_capacity.sh`: portable capacity sweep.
- `reference_results/`: compact expected metrics, without checkpoints or data.

WRF-GS+ and the modified rasterizer remain subject to their upstream licenses.

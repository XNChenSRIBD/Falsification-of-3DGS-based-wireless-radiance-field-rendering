# Sinusoidal Fixed-Rx Radial Warp

This folder reproduces the WRF-GS+ fixed-receiver radial-warp experiment on
the NeRF2/RFID N=50 split. It tests whether substantially different 3D
Gaussian ranges can produce almost unchanged angular spectra after the
per-Tx WRF-GS+ query network is frozen.

## Warp definition

For receiver origin `r`, Gaussian center `p`, distance `d = ||p-r||`, and
active-scene radial extent `D`, the monotonic sinusoidal warp is

```text
phi_a(d) = d + a D sin(pi d / D)
p'       = r + phi_a(d) / d * (p-r)
s'       = phi_a(d) / d * s
```

Rotation, opacity, and complex signal are unchanged. The implementation
requires `|a| < 1/pi`, which keeps `d phi_a / d d > 0`. Scaling center and
covariance radius together preserves the projected angular footprint to
first order, while changing the Gaussian's world-space range.

This is an empirical non-identifiability test, not an exact renderer
invariance claim. We therefore report MSE against ground truth for every
warped model, together with the original unwarped MSE.

## Installation

Use a clean WRF-GS+ checkout at commit `e564f31`. Do not reuse the checkout
patched by `methods/wrf_2dgs_strict`, because this experiment intentionally
keeps the ordinary 3D spherical rasterizer.

```bash
git clone --recursive https://github.com/XNChenSRIBD/WRF-GSplus.git wrfgsplus-warp
cd wrfgsplus-warp
git checkout e564f31
git submodule update --init --recursive
cd ..

python Falsification-of-3DGS-based-wireless-radiance-field-rendering/experiments/sinusoid_radial_warp/install_overlay.py \
  --wrfgsplus-root wrfgsplus-warp
```

The guarded installer accepts only the pinned base files or an already
installed overlay unless `--force` is explicitly supplied. It adds the warp
adapter, audits, plots, tests, GSRF-style metrics, and deformation-checkpoint
saving. Install `requirements-extra.txt` in the normal WRF-GS+ environment:

```bash
pip install -r Falsification-of-3DGS-based-wireless-radiance-field-rendering/experiments/sinusoid_radial_warp/requirements-extra.txt
```

## Reproduce the N=50 checkpoint

Prepare the exact nested-FPS N=50 WRF-style split and official 1,225-Tx test
set. The expected artifact hashes are recorded in the example config and
[`docs/REUSE_AUDIT.md`](docs/REUSE_AUDIT.md).

```bash
export WRFGS_ROOT=/path/to/wrfgsplus-warp
export DATA_WORKDIR=/path/to/n50-wrf-workdir
export MODEL_DIR=/path/to/n50-model
export GPU=0
bash Falsification-of-3DGS-based-wireless-radiance-field-rendering/experiments/sinusoid_radial_warp/run_n50_retrain.sh
```

Unlike the original public N=50 artifact, this training entry point saves
both `chkpnt30000.pth` and
`deform/iteration_30000/deform.pth`. Both are needed because the Gaussian
checkpoint alone does not contain the Tx-query MLP.

## Run the full test set

Copy `configs/radial_warp_nerf2_n50.example.yaml`, replace every `/path/to`
entry, and compare the local artifacts with the recorded checksums before
running:

```bash
export WRFGS_ROOT=/path/to/wrfgsplus-warp
export CONFIG=/path/to/radial_warp_nerf2_n50.yaml
export OUTPUT=/path/to/sinusoid_full1225
export GPU=0
bash Falsification-of-3DGS-based-wireless-radiance-field-rendering/experiments/sinusoid_radial_warp/run_full1225.sh
```

The default evaluates amplitudes `-0.25, -0.15, -0.08, 0.08, 0.15, 0.25`
over all 1,225 official test Tx positions. Output includes per-Tx CSV data,
aggregate CSV/JSON summaries, the active Gaussian count, radial extent, and a
checkpoint-immutability check.

To render a publication-ready 4-by-2 before/after comparison, select four
representative Tx samples from the full-sweep pair-MSE distribution:

```bash
python radial_warp/plot_sinusoid_spectrum_pairs.py \
  --config /path/to/radial_warp_nerf2_n50.yaml \
  --per-tx-csv /path/to/sinusoid_full1225/per_tx_mse.csv \
  --summary-json /path/to/sinusoid_full1225/summary.json \
  --output-stem /path/to/sinusoid_a0p25_spectrum_pairs \
  --amplitude 0.25 \
  --quantiles 0.10 0.35 0.65 0.90 \
  --projection circular
```

The two columns share one color scale. The script saves PNG, PDF, NPZ, and
JSON outputs and records the selected Tx indices and recomputed pair metrics.
Use `--projection rectangular` to recover the azimuth-elevation canvas view.

Run the formula and immutability tests from the patched WRF-GS+ root:

```bash
pytest -q radial_warp/tests
```

## Reference result

The full machine-readable output is preserved under `reference_results/`.
The unwarped checkpoint has MSE mean/p50 `0.027419/0.021135`. Despite radial
scale-factor ranges as wide as `0.2146-0.9609` for `a=-0.25` and
`1.0391-1.7854` for `a=0.25`, the warped MSE means are `0.027862` and
`0.027416`, respectively. For positive amplitudes `0.08-0.25`, the mean MSE
changes by only about `-0.012%` from the unwarped model.

The reference run used 42,412 active Gaussians, `D=24.4030`, and an RTX A5000.
No model weights or private paths are stored in this folder.

## Contents

- `overlay/radial_warp/`: warp adapters, audits, evaluation, plots, and tests.
- `overlay/gaussian_renderer/`: effective-primitive hook for the 3D renderer.
- `overlay/train_gsrf_metrics.py`: paired Gaussian and Tx-query MLP saving.
- `configs/`: portable path template with exact split hashes.
- `reference_results/`: the full 1,225-Tx aggregate results.
- `docs/`: effective-parameter contract and artifact provenance.

WRF-GS+ and its rasterizer remain subject to their upstream licenses.

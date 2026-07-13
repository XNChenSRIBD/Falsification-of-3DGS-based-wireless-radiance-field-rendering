# Falsification of 3DGS-based Wireless Radiance Field Rendering

This repository contains the code, fixed splits, datasets, and per-sample
evaluation records used to compare a low-rank nearest-neighbor coefficient
baseline (kNN-coef) with GSRF and WRF-GS+ for RF spatial-spectrum synthesis.

The central question is whether a learned 3D Gaussian scene is necessary when
the measured spectrum is already low-rank and strongly correlated over nearby
transmitter locations. The repository includes both the public NeRF2 RFID
dataset and a separately generated Sionna RT stress-test scene.

## Repository layout

```text
methods/
  knn_coef/       NeRF2 Tier-0 and Sionna kNN-coef implementations
  gsrf/           GSRF source plus our RFID evaluation/timing changes
  wrfgsplus/      WRF-GS+ source plus GSRF-style metrics/timing scripts
experiments/
  rfid_sample_scale_experiments/   NeRF2 split, queue, timing, collection
  sionna_nerf2_pseudospectrum/     Sionna scene/data generation
datasets/
  nerf2/s23-dataset.tar.gz
  sionna_c1_tx2000/                2000 spectra, coordinates, fixed split
results/
  nerf2/                            N=50/200 cross-method summaries
  sionna_c1/                        per-sample metrics, CDF data, timing
```

## Datasets

### NeRF2 RFID

`datasets/nerf2/s23-dataset.tar.gz` is the public RFID spatial-spectrum dataset
used by the GSRF experiments. It contains 6123 transmitter positions, the
official train/test indices, and one `360 x 90` spectrum PNG per position.

```bash
mkdir -p workdirs/nerf2
tar -xzf datasets/nerf2/s23-dataset.tar.gz -C workdirs/nerf2
```

### Sionna C1 tx2000

`datasets/sionna_c1_tx2000` contains a fixed-Rx/moving-Tx dataset generated from
the Sionna RT Munich scene. The receiver uses a 4x4 half-wavelength planar array;
each label is a `360 x 90` phase-matching pseudospectrum rather than Sionna's raw
ray AoA histogram. Diffraction is disabled. The 200 training Tx positions are
grid-balanced across 25 cells; the remaining 1800 positions form the test set.

See [datasets/README.md](datasets/README.md) for checksums and provenance.

## kNN-coef

For spectra `S`, kNN-coef fits a rank-`R` right-singular basis `B`, stores the
training coefficients `C = S B`, interpolates coefficients from nearby Tx
positions, and reconstructs the angular canvas as `C_hat B^T`. Basis fitting
and neighbor indexing are offline; reported inference time includes one
neighbor query, coefficient interpolation, and canvas reconstruction.

Run the packaged Sionna benchmark:

```bash
python methods/knn_coef/eval_knn_coef_c1.py \
  --benchmark-root datasets/sionna_c1_tx2000 \
  --output-dir workdirs/sionna_knn_eval
```

The exact NeRF2 Tier-0 implementation is under
`methods/knn_coef/dof_stage0_tier0_nerf2_rfid`. The N=50/200 cross-method wrapper
is under `methods/knn_coef/rfid_sample_scale_experiments`.

## GSRF and WRF-GS+

The two method directories retain their upstream licenses and CUDA submodule
sources. Build their CUDA extensions and environments as described in each
upstream README. Our additions include fixed-file splits, GSRF-style
MSE/PSNR/SSIM, Tx/Rx diagnostics, visualization, and single-Tx timing scripts.

The Sionna launch script accepts portable environment overrides:

```bash
ROOT=/path/to/workdir \
CONDA=$HOME/miniconda3/etc/profile.d/conda.sh \
bash experiments/run_sionna_tx2000_grid200_3dgs_training.sh
```

## Metric convention

All methods use per-spectrum MSE, PSNR with `data_range=1.0`, and scikit-image
SSIM with `data_range=1.0`. CDFs are formed from per-Tx metric values, not from a
single global image average. Timing notes must be read with each table because
the packaged WRF-GS+ Sionna number includes its in-training evaluation loop.

## Packaged results

NeRF2 N=200:

| Method | MSE mean | PSNR mean | SSIM mean | ms/Tx |
|---|---:|---:|---:|---:|
| kNN-coef | 0.017013 | 19.1599 | 0.7224 | 0.126 CPU |
| WRF-GS+ | 0.021020 | 18.1584 | 0.6694 | 11.858 CUDA |
| GSRF | 0.022767 | 17.9408 | 0.6487 | 19.169 CUDA |

Sionna C1, 200 train / 1800 test:

| Method | MSE mean | PSNR mean | SSIM mean | ms/Tx |
|---|---:|---:|---:|---:|
| kNN-coef | 0.017329 | 19.2792 | 0.6887 | 0.155 CPU |
| WRF-GS+ | 0.025186 | 19.3827 | 0.6779 | 467.659 eval loop |
| GSRF | 0.020084 | 19.9797 | 0.6623 | 13.610 CUDA |

Detailed p50/p95 values, per-sample CSV files, CDF plots, and timing metadata
are preserved under `results/`.

## Provenance and licensing

- GSRF source is redistributed under its BSD-3-Clause license.
- WRF-GS+ source is redistributed under its MIT license.
- Sionna generation scripts require a compatible NVIDIA Sionna/Sionna RT
  installation and remain subject to the relevant upstream scene/assets terms.
- Dataset redistribution terms remain those of the original dataset providers;
  see `datasets/README.md` before further redistribution.


# Sionna C1 tx2000 Grid-Balanced Benchmark

| Method | MSE mean/p50 (lower) | PSNR mean/p50 (higher) | SSIM mean/p50 (higher) | ms/Tx (lower) | Timing note |
|---|---:|---:|---:|---:|---|
| kNN-coef | 0.01733 / 0.01259 | 19.28 / 19.00 | 0.6887 / 0.7000 | 0.155 | pure coefficient inference |
| WRF-GSplus | 0.02519 / 0.01393 | 19.38 / 18.56 | 0.6779 / 0.6756 | 468 | in-training eval loop, includes metric/log/image overhead |
| GSRF | 0.02008 / 0.01063 | 19.98 / 19.73 | 0.6623 / 0.6738 | 13.6 | pure render, CUDA event |

Figure: `results/sionna_c1/analysis/cdf_with_timing/sionna_tx2000_cdf_mse_psnr_ssim_timing.png`

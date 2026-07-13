# WRF-GS+, GSRF, and KNN-COEF Cross Evaluation

Split: `rfid_sample_scale_experiments/data/pe_gsrf/k0050` and `k0200`, using the same train_index/test_index files for all three methods. Test set size is 1225 Tx positions.

Timing: WRF-GS+ and GSRF use CUDA event timing on their renderer forward pass. KNN-COEF uses CPU wall-clock timing with SVD basis, KDTree, and train coefficients precomputed; it includes one KDTree query and one coefficient-to-canvas reconstruction.

## Summary

| N | Method | MSE mean ↓ | MSE p50 ↓ | PSNR mean ↑ | PSNR p50 ↑ | SSIM mean ↑ | SSIM p50 ↑ | ms/Tx ↓ | Timing |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 50 | KNN-COEF | 0.023483 | 0.019212 | 17.0929 | 17.1643 | 0.6445 | 0.6563 | 0.129 | CPU |
| 50 | WRF-GS+ | 0.026260 | 0.020833 | 16.7606 | 16.8125 | 0.6031 | 0.6218 | 8.679 | CUDA |
| 50 | GSRF | 0.032666 | 0.027063 | 15.6260 | 15.6762 | 0.5457 | 0.5522 | 13.944 | CUDA |
| 200 | KNN-COEF | 0.017013 | 0.012963 | 19.1599 | 18.8730 | 0.7224 | 0.7357 | 0.126 | CPU |
| 200 | WRF-GS+ | 0.021020 | 0.016920 | 18.1584 | 17.7161 | 0.6694 | 0.6706 | 11.858 | CUDA |
| 200 | GSRF | 0.022767 | 0.017459 | 17.9408 | 17.5797 | 0.6487 | 0.6501 | 19.169 | CUDA |


## Figures

- `cdf_metrics_N50.png`, `cdf_metrics_N200.png`: MSE/PSNR/SSIM CDF curves.
- `inference_time_ms_per_tx.png`: single-Tx inference time comparison.
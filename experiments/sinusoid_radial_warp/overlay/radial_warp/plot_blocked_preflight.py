#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def empirical_cdf(values):
    x = np.sort(np.asarray(values, dtype=float))
    return x, np.arange(1, x.size + 1) / x.size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.output)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    preflight = pd.read_csv(root / "preflight_summary.csv").sort_values("lambda")
    geometry = pd.read_csv(root / "preflight_geometry_metrics.csv")
    geometry = geometry[geometry.branch == "full"].sort_values("lambda")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5))
    epsilon = 0.5
    axes[0].plot(preflight["lambda"], np.maximum(preflight.tile_membership_mismatch, epsilon), "o-", label="Tile membership")
    axes[0].plot(preflight["lambda"], np.maximum(preflight.sort_order_mismatch, epsilon), "s--", label="Sorted IDs")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("CUDA mismatch count")
    axes[0].legend(fontsize=8)
    axes[1].plot(preflight["lambda"], np.maximum(preflight.projected_covariance_max_relative_error, 1e-12), "o-", color="#00695c")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Max projected covariance relative error")
    axes[2].plot(preflight["lambda"], np.maximum(preflight.prediction_max_abs, 1e-12), "o-", color="#c62828")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Max paired prediction error (10 Tx)")
    for axis in axes:
        axis.axvline(1.0, color="0.45", linestyle="--", linewidth=1)
        axis.set_xlabel(r"$\lambda$")
        axis.grid(alpha=0.25)
    fig.suptitle("Native CUDA preflight: only identity passes all hard gates")
    fig.tight_layout()
    save(fig, figures, "blocked_preflight_cuda_gates")

    fig, axis = plt.subplots(figsize=(6.4, 3.8))
    second = axis.twinx()
    axis.plot(geometry["lambda"], geometry.mean_center_displacement, "o-", color="#1565c0")
    second.plot(geometry["lambda"], geometry.covariance_logdet_difference, "s--", color="#ad1457")
    axis.set_xlabel(r"$\lambda$")
    axis.set_ylabel("Mean center displacement", color="#1565c0")
    second.set_ylabel(r"Covariance log-volume change $6\log\lambda$", color="#ad1457")
    axis.axvline(1.0, color="0.45", linestyle="--", linewidth=1)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, figures, "blocked_preflight_geometry")

    baseline = pd.read_csv(root / "baseline_per_tx.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.3))
    for axis, column, label in zip(axes, ("mse", "psnr_db", "ssim"), ("MSE", "PSNR (dB)", "SSIM")):
        x, y = empirical_cdf(baseline[column])
        axis.plot(x, y, color="#1565c0", linewidth=2)
        axis.set_xlabel(label)
        axis.set_ylabel("CDF")
        axis.grid(alpha=0.25)
    fig.suptitle("Retrained N=50 WRF-GS+ baseline, official 1,225-Tx test set")
    fig.tight_layout()
    save(fig, figures, "baseline_metric_cdf")


if __name__ == "__main__":
    main()

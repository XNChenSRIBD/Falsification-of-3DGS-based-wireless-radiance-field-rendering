#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_figure(fig, output, stem):
    fig.savefig(output / f"{stem}.png", dpi=240, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def cdf(values):
    x = np.sort(np.asarray(values, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.output)
    figure_dir = root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(root / "warp_summary.csv")
    pairs = pd.read_csv(root / "per_tx_pair_metrics.csv")
    geometry = pd.read_csv(root / "geometry_metrics.csv")

    full = summary[summary.branch == "full"].sort_values("lambda")
    eps = 1.0e-30
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.3))
    series = (
        ("prediction_max_abs_max", "Max paired absolute error"),
        ("prediction_relative_l2_mean", "Mean paired relative L2"),
        ("prediction_pair_mse_mean", "Mean paired MSE"),
    )
    for axis, (column, label) in zip(axes, series):
        axis.plot(full["lambda"], np.maximum(full[column], eps), "o-", color="#1565c0")
        axis.axvline(1.0, color="0.5", linestyle="--", linewidth=1)
        axis.set_yscale("log")
        axis.set_xlabel(r"$\lambda$")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    fig.suptitle("Prediction invariance under fixed-Rx radial homothety")
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_A_prediction_invariance")

    full_geometry = geometry[geometry.branch == "full"].sort_values("lambda")
    fig, axis = plt.subplots(figsize=(6.2, 3.8))
    second = axis.twinx()
    axis.plot(full_geometry["lambda"], full_geometry.mean_center_displacement, "o-", color="#c62828", label="Mean displacement")
    second.plot(full_geometry["lambda"], full_geometry.covariance_logdet_difference, "s--", color="#00695c", label=r"$6\log\lambda$")
    axis.set_xlabel(r"$\lambda$")
    axis.set_ylabel("Mean center displacement", color="#c62828")
    second.set_ylabel("Covariance log-volume change", color="#00695c")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_B_geometry_displacement")

    accepted = sorted(full["lambda"].unique())
    low = min(value for value in accepted if value < 1.0)
    high = max(value for value in accepted if value > 1.0)
    selected = [("original", 1.0, "Original"), ("full", low, f"Full {low:g}"), ("full", high, f"Full {high:g}")]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.4))
    for axis, (metric, label) in zip(axes, (("gt_mse", "MSE"), ("gt_psnr", "PSNR (dB)"), ("gt_ssim", "SSIM"))):
        for branch, value, legend in selected:
            rows = pairs[(pairs.branch == branch) & np.isclose(pairs["lambda"], value)]
            x, y = cdf(rows[metric])
            axis.plot(x, y, label=legend)
        axis.set_xlabel(label)
        axis.set_ylabel("CDF")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    max_error = full[full["lambda"].isin([low, high])].prediction_max_abs_max.max()
    fig.suptitle(f"Original and warped GT-metric CDFs; paired max abs = {max_error:.3e}")
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_C_metric_cdf")

    low_tag = str(low).replace(".", "p")
    high_tag = str(high).replace(".", "p")
    low_cloud = np.load(root / "warped_clouds" / f"lambda_{low_tag}.npz")
    high_cloud = np.load(root / "warped_clouds" / f"lambda_{high_tag}.npz")
    centers = low_cloud["original_centers"]
    generator = np.random.default_rng(0)
    ids = generator.choice(len(centers), size=min(10000, len(centers)), replace=False)
    clouds = ((centers, "Original"), (low_cloud["warped_centers"], f"Compression {low:g}"), (high_cloud["warped_centers"], f"Expansion {high:g}"))
    all_points = np.concatenate([cloud[0][ids] for cloud in clouds], axis=0)
    bounds = [(all_points[:, index].min(), all_points[:, index].max()) for index in range(3)]
    fig = plt.figure(figsize=(12.0, 3.7))
    for panel, (cloud, title) in enumerate(clouds, 1):
        axis = fig.add_subplot(1, 3, panel, projection="3d")
        points = cloud[ids]
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=1, alpha=0.28, color="#1565c0", rasterized=True)
        rx = low_cloud["rx_position"]
        axis.scatter(*rx, marker="*", s=90, color="#d32f2f")
        axis.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2], title=title, xlabel="x", ylabel="y", zlabel="z")
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_D_primitive_clouds")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), sharex=True, sharey=True)
    for axis, cloud, title in ((axes[0], low_cloud, f"lambda={low:g}"), (axes[1], high_cloud, f"lambda={high:g}")):
        original_projected = cloud["original_projected"][ids]
        warped_projected = cloud["warped_projected"][ids]
        axis.scatter(original_projected[:, 0], original_projected[:, 1], s=4, alpha=0.28, label="Original")
        axis.scatter(warped_projected[:, 0], warped_projected[:, 1], s=1, alpha=0.7, label="Warped")
        axis.set(title=title, xlabel="Azimuth pixel", ylabel="Elevation pixel")
        axis.grid(alpha=0.2)
    axes[0].legend(markerscale=3)
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_E_projected_centers")

    spectra = np.load(root / "representative_spectra.npz")
    value = low
    tag = low_tag
    original = spectra["original"]
    full_spectrum = spectra[f"full_{tag}"]
    center_only = spectra[f"center_only_{tag}"]
    scale_only = spectra[f"scale_only_{tag}"]
    panels = (
        (original, "Original", "viridis"),
        (full_spectrum, f"Full lambda={value:g}", "viridis"),
        (np.abs(full_spectrum - original), "Full absolute difference", "magma"),
        (np.abs(center_only - original), "Center-only difference", "magma"),
        (np.abs(scale_only - original), "Scale-only difference", "magma"),
    )
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 2.9))
    for axis, (image, title, cmap) in zip(axes, panels):
        axis.imshow(image, origin="lower", aspect="auto", cmap=cmap)
        axis.set_title(title, fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_F_negative_controls")


if __name__ == "__main__":
    main()

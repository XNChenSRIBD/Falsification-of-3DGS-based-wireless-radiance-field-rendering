#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radial_warp.plot_sinusoid_gaussians import (
    choose_spatially_separated,
    ellipsoid_mesh,
)


ORIGINAL_COLOR = "#276FBF"
WARPED_COLOR = "#D94B3D"
CONNECTOR_COLOR = "#55585E"
TX_COLOR = "#E5A32B"


def draw_wireframe(ax, center, scales, rotation, color):
    mesh = ellipsoid_mesh(center, scales, rotation, rings=11, segments=24)
    ax.plot_wireframe(
        mesh[:, :, 0],
        mesh[:, :, 1],
        mesh[:, :, 2],
        rstride=2,
        cstride=3,
        color=color,
        linewidth=0.72,
        alpha=0.76,
    )


def style_axis(ax, limit):
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-56)
    ax.set_xlabel(r"$\Delta x$ (m)", labelpad=5)
    ax.set_ylabel(r"$\Delta y$ (m)", labelpad=5)
    ax.set_zlabel(r"$\Delta z$ (m)", labelpad=5)
    ax.grid(True, linewidth=0.42, alpha=0.24)
    ax.tick_params(pad=1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.975, 0.978, 0.982, 0.40))
        axis.pane.set_edgecolor((0.72, 0.74, 0.77, 0.30))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()

    source = np.load(args.input)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    rx = source["rx"].reshape(3)
    tx = source["tx"].reshape(3) - rx
    original = source["means_original"] - rx
    warped = source["means_warped"] - rx
    scales_original = source["scales_original"]
    scales_warped = source["scales_warped"]
    rotations = source["rotations"]
    distance = np.linalg.norm(original, axis=1)

    radial_cutoff = np.percentile(distance, 99.0)
    central = distance <= radial_cutoff
    central_indices = np.flatnonzero(central)
    score = (
        source["opacity"]
        * source["signal_norm"]
        * np.sqrt(np.maximum(source["radii_original"], source["radii_warped"]) + 1.0)
    )

    rng = np.random.default_rng(args.seed)
    top_indices = central_indices[np.argsort(score[central_indices])[-520:]]
    random_indices = rng.choice(central_indices, size=min(780, central_indices.size), replace=False)
    display_indices = np.unique(np.concatenate([top_indices, random_indices]))

    scale_volume = np.prod(np.maximum(np.abs(scales_original), 1.0e-4), axis=1) ** (1.0 / 3.0)
    ellipsoid_score = score * scale_volume
    ellipsoid_candidates = central_indices[np.argsort(ellipsoid_score[central_indices])[::-1]]
    ellipsoid_indices = choose_spatially_separated(
        ellipsoid_candidates,
        original,
        count=9,
        minimum_spacing=0.72,
    )
    arrow_candidates = central_indices[np.argsort(score[central_indices])[::-1]]
    arrow_indices = choose_spatially_separated(
        arrow_candidates,
        original,
        count=34,
        minimum_spacing=0.34,
    )

    limit = 1.08 * np.percentile(np.abs(warped[central]), 99.9)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 360,
        }
    )

    fig = plt.figure(figsize=(9.7, 8.3), constrained_layout=False)
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        original[display_indices, 0],
        original[display_indices, 1],
        original[display_indices, 2],
        color=ORIGINAL_COLOR,
        s=8,
        alpha=0.27,
        linewidths=0,
        rasterized=True,
        depthshade=False,
    )
    ax.scatter(
        warped[display_indices, 0],
        warped[display_indices, 1],
        warped[display_indices, 2],
        color=WARPED_COLOR,
        s=8,
        alpha=0.27,
        linewidths=0,
        rasterized=True,
        depthshade=False,
    )

    displacement = warped[arrow_indices] - original[arrow_indices]
    ax.quiver(
        original[arrow_indices, 0],
        original[arrow_indices, 1],
        original[arrow_indices, 2],
        displacement[:, 0],
        displacement[:, 1],
        displacement[:, 2],
        color=CONNECTOR_COLOR,
        linewidth=0.82,
        alpha=0.70,
        arrow_length_ratio=0.055,
        normalize=False,
    )
    ax.scatter(
        original[arrow_indices, 0],
        original[arrow_indices, 1],
        original[arrow_indices, 2],
        color=ORIGINAL_COLOR,
        s=24,
        marker="o",
        edgecolor="white",
        linewidth=0.42,
        depthshade=False,
        zorder=12,
    )
    ax.scatter(
        warped[arrow_indices, 0],
        warped[arrow_indices, 1],
        warped[arrow_indices, 2],
        color=WARPED_COLOR,
        s=27,
        marker="s",
        edgecolor="white",
        linewidth=0.42,
        depthshade=False,
        zorder=12,
    )

    for index in ellipsoid_indices:
        draw_wireframe(ax, original[index], scales_original[index], rotations[index], ORIGINAL_COLOR)
        draw_wireframe(ax, warped[index], scales_warped[index], rotations[index], WARPED_COLOR)

    ax.scatter(
        [0], [0], [0], marker="*", s=190, color="#181818", edgecolor="white", linewidth=0.8, depthshade=False, zorder=30
    )
    ax.scatter(
        [tx[0]], [tx[1]], [tx[2]], marker="D", s=68, color=TX_COLOR, edgecolor="#181818", linewidth=0.75, depthshade=False, zorder=30
    )
    style_axis(ax, limit)

    fig.suptitle(
        "Matched effective Gaussians under sinusoidal radial warp",
        y=0.975,
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.923,
        (
            f"same Gaussian ID: original center/scale -> warped center/scale  |  "
            f"Tx {metadata['dataset_index']}  |  a=+0.25  |  "
            f"MSE {metadata['original_mse']:.6f} -> {metadata['warped_mse']:.6f}"
        ),
        ha="center",
        va="center",
        fontsize=10.5,
    )

    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ORIGINAL_COLOR, markersize=7, label="Original center"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=WARPED_COLOR, markersize=7, label="Warped center"),
        Line2D([0, 1], [0, 0], color=CONNECTOR_COLOR, linewidth=1.2, label="Matched displacement"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#181818", markersize=11, label="Fixed Rx"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=TX_COLOR, markeredgecolor="#181818", markersize=7, label="Queried Tx"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.032),
        columnspacing=1.45,
        handletextpad=0.55,
    )
    fig.text(
        0.985,
        0.012,
        (
            f"Central 99% radial support; {display_indices.size:,} representative centers and "
            f"{ellipsoid_indices.size} paired 1-sigma ellipsoids shown from "
            f"{metadata['active_union_gaussians']:,} active Gaussians"
        ),
        ha="right",
        va="bottom",
        fontsize=8.6,
        color="#55585E",
    )
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.105, top=0.885)
    fig.savefig(output, facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)

    plot_metadata = {
        "input": str(Path(args.input).resolve()),
        "output": str(output.resolve()),
        "radial_support_percent": 99.0,
        "displayed_centers": int(display_indices.size),
        "displayed_arrows": int(arrow_indices.size),
        "displayed_ellipsoid_pairs": int(ellipsoid_indices.size),
        "active_gaussians": int(metadata["active_union_gaussians"]),
        "axis_limit_m": float(limit),
    }
    output.with_suffix(".plot.json").write_text(json.dumps(plot_metadata, indent=2), encoding="utf-8")
    print(json.dumps(plot_metadata, indent=2))


if __name__ == "__main__":
    main()

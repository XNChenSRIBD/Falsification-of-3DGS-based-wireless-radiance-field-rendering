#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def quaternion_wxyz_to_matrix(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def ellipsoid_mesh(center, scales, quaternion, rings=9, segments=18):
    u = np.linspace(0, 2 * np.pi, segments)
    v = np.linspace(0, np.pi, rings)
    sphere = np.stack(
        [
            np.outer(np.cos(u), np.sin(v)),
            np.outer(np.sin(u), np.sin(v)),
            np.outer(np.ones_like(u), np.cos(v)),
        ],
        axis=-1,
    )
    rotation = quaternion_wxyz_to_matrix(quaternion)
    transformed = sphere @ np.diag(np.maximum(np.abs(scales), 1.0e-4)) @ rotation.T
    return transformed + center.reshape(1, 1, 3)


def draw_ellipsoids(ax, centers, scales, rotations, indices, color):
    for index in indices:
        mesh = ellipsoid_mesh(centers[index], scales[index], rotations[index])
        ax.plot_wireframe(
            mesh[:, :, 0],
            mesh[:, :, 1],
            mesh[:, :, 2],
            rstride=2,
            cstride=3,
            color=color,
            linewidth=0.55,
            alpha=0.56,
        )


def choose_spatially_separated(candidates, centers, count, minimum_spacing):
    selected = []
    for index in candidates:
        if not selected or np.min(np.linalg.norm(centers[selected] - centers[index], axis=1)) >= minimum_spacing:
            selected.append(int(index))
        if len(selected) == count:
            break
    return np.asarray(selected, dtype=int)


def style_axis(ax, limit):
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-55)
    ax.set_xlabel(r"$\Delta x$ (m)", labelpad=2)
    ax.set_ylabel(r"$\Delta y$ (m)", labelpad=2)
    ax.set_zlabel(r"$\Delta z$ (m)", labelpad=2)
    ax.grid(True, linewidth=0.35, alpha=0.28)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((0.75, 0.75, 0.75, 0.35))
    ax.tick_params(pad=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=17)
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
    warped_distance = np.linalg.norm(warped, axis=1)

    radial_cutoff = np.percentile(distance, 99.5)
    central = distance <= radial_cutoff
    score = (
        source["opacity"]
        * source["signal_norm"]
        * np.sqrt(np.maximum(source["radii_original"], source["radii_warped"]) + 1.0)
    )
    rng = np.random.default_rng(args.seed)
    central_indices = np.flatnonzero(central)
    top_indices = central_indices[np.argsort(score[central_indices])[-1600:]]
    random_indices = rng.choice(central_indices, size=min(2200, central_indices.size), replace=False)
    display_indices = np.unique(np.concatenate([top_indices, random_indices]))

    scale_volume = np.prod(np.maximum(np.abs(scales_original), 1.0e-4), axis=1) ** (1.0 / 3.0)
    ellipsoid_score = score * scale_volume
    ellipsoid_candidates = central_indices[np.argsort(ellipsoid_score[central_indices])[::-1]]
    ellipsoid_indices = choose_spatially_separated(
        ellipsoid_candidates,
        original,
        count=14,
        minimum_spacing=0.55,
    )
    connector_indices = central_indices[np.argsort(score[central_indices])[-140:]]

    limit = 1.06 * np.percentile(np.abs(warped[central]), 99.9)
    color_limit = np.percentile(distance[central], 99.0)
    norm = mpl.colors.Normalize(vmin=0.0, vmax=color_limit)
    cmap = mpl.colormaps["viridis"]

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )

    fig = plt.figure(figsize=(15.8, 6.0), constrained_layout=False)
    axes = [fig.add_subplot(1, 3, index + 1, projection="3d") for index in range(3)]
    original_color = "#2E6FBB"
    warped_color = "#D9553F"

    axes[0].scatter(
        original[display_indices, 0],
        original[display_indices, 1],
        original[display_indices, 2],
        c=distance[display_indices],
        cmap=cmap,
        norm=norm,
        s=3.5,
        alpha=0.42,
        linewidths=0,
        rasterized=True,
    )
    draw_ellipsoids(
        axes[0], original, scales_original, rotations, ellipsoid_indices, original_color
    )
    axes[0].set_title("Original Gaussian field", pad=10, fontweight="bold")

    axes[1].scatter(
        original[display_indices, 0],
        original[display_indices, 1],
        original[display_indices, 2],
        color=original_color,
        s=2.8,
        alpha=0.18,
        linewidths=0,
        rasterized=True,
    )
    axes[1].scatter(
        warped[display_indices, 0],
        warped[display_indices, 1],
        warped[display_indices, 2],
        color=warped_color,
        s=2.8,
        alpha=0.18,
        linewidths=0,
        rasterized=True,
    )
    segments = np.stack([original[connector_indices], warped[connector_indices]], axis=1)
    axes[1].add_collection3d(
        Line3DCollection(segments, colors=warped_color, linewidths=0.55, alpha=0.45)
    )
    draw_ellipsoids(
        axes[1], original, scales_original, rotations, ellipsoid_indices[:7], original_color
    )
    draw_ellipsoids(
        axes[1], warped, scales_warped, rotations, ellipsoid_indices[:7], warped_color
    )
    axes[1].set_title("Matched Gaussians", pad=10, fontweight="bold")

    axes[2].scatter(
        warped[display_indices, 0],
        warped[display_indices, 1],
        warped[display_indices, 2],
        c=distance[display_indices],
        cmap=cmap,
        norm=norm,
        s=3.5,
        alpha=0.42,
        linewidths=0,
        rasterized=True,
    )
    draw_ellipsoids(
        axes[2], warped, scales_warped, rotations, ellipsoid_indices, warped_color
    )
    axes[2].set_title(r"Sinusoidal warp ($a=+0.25$)", pad=10, fontweight="bold")

    for ax in axes:
        style_axis(ax, limit)
        ax.scatter([0], [0], [0], marker="*", s=95, color="#171717", edgecolor="white", linewidth=0.6, zorder=20)
        ax.scatter([tx[0]], [tx[1]], [tx[2]], marker="D", s=38, color="#E6A83A", edgecolor="#171717", linewidth=0.5, zorder=20)

    fig.suptitle(
        "WRF-GS+ effective Gaussians before and after fixed-Rx radial warp",
        y=0.975,
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.915,
        (
            f"Tx {metadata['dataset_index']}  |  active Gaussians {metadata['active_union_gaussians']:,}  |  "
            f"MSE {metadata['original_mse']:.6f} -> {metadata['warped_mse']:.6f}  |  "
            f"radial scale {metadata['radial_ratio_min']:.3f}x-{metadata['radial_ratio_max']:.3f}x"
        ),
        ha="center",
        va="center",
        fontsize=10.5,
    )
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=original_color, markersize=6, label="Original"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=warped_color, markersize=6, label="Warped"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#171717", markersize=9, label="Fixed Rx"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#E6A83A", markeredgecolor="#171717", markersize=6, label="Queried Tx"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.024))
    fig.text(
        0.99,
        0.012,
        "Central 99.5% radial support; wireframes show representative 1-sigma Gaussian ellipsoids",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#555555",
    )
    cbar_ax = fig.add_axes([0.925, 0.20, 0.012, 0.50])
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    colorbar.set_label("Original radial distance (m)")
    fig.subplots_adjust(left=0.015, right=0.915, bottom=0.115, top=0.795, wspace=0.01)

    fig.savefig(output, facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)

    summary = {
        "source": str(Path(args.input).resolve()),
        "output": str(output.resolve()),
        "displayed_centers": int(display_indices.size),
        "displayed_ellipsoids": int(ellipsoid_indices.size),
        "radial_support_percent": 99.5,
        "radial_cutoff_original_m": float(radial_cutoff),
        "axis_limit_m": float(limit),
        "distance_original_p50_m": float(np.median(distance)),
        "distance_warped_p50_m": float(np.median(warped_distance)),
    }
    output.with_suffix(".plot.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

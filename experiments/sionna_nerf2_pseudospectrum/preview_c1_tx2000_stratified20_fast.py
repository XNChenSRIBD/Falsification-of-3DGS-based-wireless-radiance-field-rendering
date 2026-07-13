from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


OUT = Path("/home/xnchen/projects/sionna_nerf2_pseudospectrum/outputs/c1_tx2000_stratified20_fast_preview")
RX = np.array([-160.00000000000003, -251.0333209967908, 1.5], dtype=np.float64)
OLD_MIN = np.array([-159.0, -231.0], dtype=np.float64)
OLD_MAX = np.array([-109.0, -181.0], dtype=np.float64)
CENTER = np.array([-134.0, -206.0], dtype=np.float64)
HALF_EXTENT = np.array([50.0, 50.0], dtype=np.float64)
REGION_MIN = CENTER - HALF_EXTENT
REGION_MAX = CENTER + HALF_EXTENT
CELL_SIZE = 20.0
NUM_TX = 2000
NUM_TRAIN = 200
Z_TX = 1.5
SEED = 20260623
RX_EXCLUSION_RADIUS_M = 8.0


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def farthest_point_sample(points: np.ndarray, count: int) -> np.ndarray:
    selected = np.empty(count, dtype=np.int64)
    center = points.mean(axis=0)
    first = int(np.argmin(np.linalg.norm(points - center[None, :], axis=1)))
    selected[0] = first
    min_dist2 = np.sum((points - points[first]) ** 2, axis=1)
    min_dist2[first] = -1.0
    for i in range(1, count):
        idx = int(np.argmax(min_dist2))
        selected[i] = idx
        dist2 = np.sum((points - points[idx]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, dist2)
        min_dist2[selected[: i + 1]] = -1.0
    return selected


def cell_edges() -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(REGION_MIN[0], REGION_MAX[0] + 1e-6, CELL_SIZE)
    ys = np.arange(REGION_MIN[1], REGION_MAX[1] + 1e-6, CELL_SIZE)
    return xs, ys


def sample_positions() -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(SEED)
    xs, ys = cell_edges()
    cells = []
    per_cell = NUM_TX // ((len(xs) - 1) * (len(ys) - 1))
    remainder = NUM_TX - per_cell * ((len(xs) - 1) * (len(ys) - 1))
    points = []
    serial = 0
    for iy in range(len(ys) - 1):
        for ix in range(len(xs) - 1):
            target = per_cell + (1 if serial < remainder else 0)
            serial += 1
            x0, x1 = xs[ix], xs[ix + 1]
            y0, y1 = ys[iy], ys[iy + 1]
            accepted = []
            while len(accepted) < target:
                batch = np.column_stack(
                    [
                        rng.uniform(x0, x1, size=target * 2),
                        rng.uniform(y0, y1, size=target * 2),
                    ]
                )
                keep = np.linalg.norm(batch - RX[None, :2], axis=1) >= RX_EXCLUSION_RADIUS_M
                accepted.extend(batch[keep].tolist())
            pts = np.asarray(accepted[:target], dtype=np.float64)
            points.append(pts)
            cells.append({"ix": ix, "iy": iy, "x0": float(x0), "x1": float(x1), "y0": float(y0), "y1": float(y1), "accepted": int(pts.shape[0])})
    xy = np.concatenate(points, axis=0)
    return np.column_stack([xy, np.full(xy.shape[0], Z_TX)]).astype(np.float32), cells


def plot_distribution(tx: np.ndarray, train_idx: np.ndarray, cells: list[dict]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.4), dpi=180, sharex=True, sharey=True)
    xlim = (REGION_MIN[0] - 22.0, REGION_MAX[0] + 22.0)
    ylim = (REGION_MIN[1] - 22.0, REGION_MAX[1] + 22.0)
    tx_xy = tx[:, :2]
    train_xy = tx_xy[train_idx]
    for ax, title in zip(
        axes,
        ["All 2000 Tx positions, 80 per 20m cell", "FPS-selected 200 training Tx over the same pool"],
    ):
        for cell in cells:
            ax.add_patch(
                Rectangle(
                    (cell["x0"], cell["y0"]),
                    cell["x1"] - cell["x0"],
                    cell["y1"] - cell["y0"],
                    fill=False,
                    edgecolor="#8c8c8c",
                    alpha=0.42,
                    linewidth=0.7,
                )
            )
        ax.add_patch(
            Rectangle(
                (REGION_MIN[0], REGION_MIN[1]),
                REGION_MAX[0] - REGION_MIN[0],
                REGION_MAX[1] - REGION_MIN[1],
                fill=False,
                edgecolor="#7a3db8",
                linewidth=2.1,
                label="new 100m x 100m region",
            )
        )
        ax.add_patch(
            Rectangle(
                (OLD_MIN[0], OLD_MIN[1]),
                OLD_MAX[0] - OLD_MIN[0],
                OLD_MAX[1] - OLD_MIN[1],
                fill=False,
                edgecolor="#ff8c00",
                linestyle="--",
                linewidth=1.7,
                label="old 50m x 50m region",
            )
        )
        ax.scatter(RX[0], RX[1], marker="*", s=140, color="#1f77b4", edgecolor="white", linewidth=0.7, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("x / m")
        ax.grid(alpha=0.24)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    axes[0].scatter(tx_xy[:, 0], tx_xy[:, 1], s=5.5, color="#f04b4b", alpha=0.72, linewidth=0)
    axes[1].scatter(tx_xy[:, 0], tx_xy[:, 1], s=3.0, color="#f04b4b", alpha=0.20, linewidth=0)
    axes[1].scatter(train_xy[:, 0], train_xy[:, 1], s=18, color="#111827", alpha=0.92, linewidth=0)
    axes[0].set_ylabel("y / m")
    axes[0].legend(loc="upper right", fontsize=8, frameon=True)
    fig.suptitle("C1 expanded Tx layout preview (fast, no building rejection yet)", y=0.98, fontsize=14)
    fig.tight_layout()
    path = OUT / "c1_tx2000_stratified20_fast_positions.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    ensure_dir(OUT)
    tx, cells = sample_positions()
    fps_points = (tx[:, :2] - REGION_MIN[None, :]) / (REGION_MAX - REGION_MIN)[None, :]
    train_idx = np.sort(farthest_point_sample(fps_points, NUM_TRAIN))
    test_idx = np.array([i for i in range(NUM_TX) if i not in set(train_idx.tolist())], dtype=np.int64)
    np.save(OUT / "tx_positions.npy", tx)
    np.save(OUT / "train_indices.npy", train_idx)
    np.save(OUT / "test_indices.npy", test_idx)
    np.savetxt(OUT / "tx_positions.csv", tx, delimiter=",", header="x,y,z", comments="", fmt="%.8f")
    png = plot_distribution(tx, train_idx, cells)
    manifest = {
        "name": "c1_tx2000_stratified20_fast_preview",
        "note": "Fast preview without building bbox rejection. Use this to inspect spatial spread before full Sionna generation.",
        "num_tx": NUM_TX,
        "num_train": NUM_TRAIN,
        "seed": SEED,
        "rx_position_xyz": RX.tolist(),
        "tx_region_min_xyz": [float(REGION_MIN[0]), float(REGION_MIN[1]), Z_TX],
        "tx_region_max_xyz": [float(REGION_MAX[0]), float(REGION_MAX[1]), Z_TX],
        "old_tx_region_min_xyz": [float(OLD_MIN[0]), float(OLD_MIN[1]), Z_TX],
        "old_tx_region_max_xyz": [float(OLD_MAX[0]), float(OLD_MAX[1]), Z_TX],
        "cell_size_m": CELL_SIZE,
        "grid_shape_xy": [5, 5],
        "target_per_cell": 80,
        "rx_exclusion_radius_m": RX_EXCLUSION_RADIUS_M,
        "positions_png": str(png),
        "cells": cells,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "cells"}, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from generate_c1_fixed_rx_dataset import farthest_point_sample
from propose_candidate_regions import collect_building_boxes, load_scene_unmerged, point_inside_any


OUT = Path("/home/xnchen/projects/sionna_nerf2_pseudospectrum/outputs/c1_tx2000_stratified20_preview")
SCENE_NAME = "munich"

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


def cell_edges() -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(REGION_MIN[0], REGION_MAX[0] + 1e-6, CELL_SIZE)
    ys = np.arange(REGION_MIN[1], REGION_MAX[1] + 1e-6, CELL_SIZE)
    return xs, ys


def sample_open_points_in_cell(
    rng: np.random.Generator,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    boxes: list[dict],
    count: int,
) -> tuple[np.ndarray, int]:
    accepted = []
    attempts_total = 0
    batch = max(512, count * 8)
    for _ in range(80):
        pts = np.column_stack(
            [
                rng.uniform(x0, x1, size=batch),
                rng.uniform(y0, y1, size=batch),
            ]
        )
        attempts_total += pts.shape[0]
        keep = ~point_inside_any(pts, boxes)
        keep &= np.linalg.norm(pts - RX[None, :2], axis=1) >= RX_EXCLUSION_RADIUS_M
        open_pts = pts[keep]
        if open_pts.size:
            accepted.append(open_pts)
        current = sum(arr.shape[0] for arr in accepted)
        if current >= count:
            break
    if not accepted:
        return np.empty((0, 2), dtype=np.float64), attempts_total
    pts_all = np.concatenate(accepted, axis=0)
    return pts_all[:count], attempts_total


def estimate_cell_open_fraction(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    boxes: list[dict],
    n: int = 30,
) -> float:
    xs = np.linspace(x0 + 0.2, x1 - 0.2, n)
    ys = np.linspace(y0 + 0.2, y1 - 0.2, n)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    keep = ~point_inside_any(pts, boxes)
    keep &= np.linalg.norm(pts - RX[None, :2], axis=1) >= RX_EXCLUSION_RADIUS_M
    return float(keep.mean())


def stratified_tx_positions(boxes: list[dict]) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(SEED)
    xs, ys = cell_edges()
    cells = []
    for iy in range(len(ys) - 1):
        for ix in range(len(xs) - 1):
            x0, x1 = float(xs[ix]), float(xs[ix + 1])
            y0, y1 = float(ys[iy]), float(ys[iy + 1])
            cells.append(
                {
                    "ix": ix,
                    "iy": iy,
                    "x0": x0,
                    "x1": x1,
                    "y0": y0,
                    "y1": y1,
                    "open_fraction_proxy": estimate_cell_open_fraction(x0, x1, y0, y1, boxes),
                }
            )

    base = NUM_TX // len(cells)
    remainder = NUM_TX - base * len(cells)
    for i, cell in enumerate(cells):
        cell["target"] = base + (1 if i < remainder else 0)

    sampled = []
    for cell in cells:
        pts, attempts = sample_open_points_in_cell(
            rng,
            cell["x0"],
            cell["x1"],
            cell["y0"],
            cell["y1"],
            boxes,
            int(cell["target"]),
        )
        cell["accepted"] = int(pts.shape[0])
        cell["attempts"] = int(attempts)
        if pts.size:
            sampled.append(pts)

    xy = np.concatenate(sampled, axis=0) if sampled else np.empty((0, 2), dtype=np.float64)
    if xy.shape[0] < NUM_TX:
        deficit = NUM_TX - xy.shape[0]
        # Fill any deficit from the whole expanded window, still open-space constrained.
        extra, attempts = sample_open_points_in_cell(
            rng,
            float(REGION_MIN[0]),
            float(REGION_MAX[0]),
            float(REGION_MIN[1]),
            float(REGION_MAX[1]),
            boxes,
            deficit,
        )
        xy = np.concatenate([xy, extra], axis=0)
        cells.append(
            {
                "ix": -1,
                "iy": -1,
                "x0": float(REGION_MIN[0]),
                "x1": float(REGION_MAX[0]),
                "y0": float(REGION_MIN[1]),
                "y1": float(REGION_MAX[1]),
                "open_fraction_proxy": None,
                "target": int(deficit),
                "accepted": int(extra.shape[0]),
                "attempts": int(attempts),
                "role": "global_deficit_fill",
            }
        )
    if xy.shape[0] < NUM_TX:
        raise RuntimeError(f"Only sampled {xy.shape[0]} Tx positions, expected {NUM_TX}")
    xy = xy[:NUM_TX]
    xyz = np.column_stack([xy, np.full(xy.shape[0], Z_TX, dtype=np.float64)])
    return xyz.astype(np.float32), cells


def plot_distribution(tx: np.ndarray, train_idx: np.ndarray, boxes: list[dict], cells: list[dict]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.4), dpi=180, sharex=True, sharey=True)
    xlim = (REGION_MIN[0] - 22.0, REGION_MAX[0] + 22.0)
    ylim = (REGION_MIN[1] - 22.0, REGION_MAX[1] + 22.0)
    tx_xy = tx[:, :2]
    train_xy = tx_xy[train_idx]

    for ax, title in zip(
        axes,
        [
            "All 2000 Tx positions, stratified by 20m cells",
            "FPS-selected 200 training Tx over the same pool",
        ],
    ):
        for row in boxes:
            bmin = row["min"]
            bmax = row["max"]
            if bmax[0] < xlim[0] or bmin[0] > xlim[1] or bmax[1] < ylim[0] or bmin[1] > ylim[1]:
                continue
            ax.add_patch(
                Rectangle(
                    (bmin[0], bmin[1]),
                    bmax[0] - bmin[0],
                    bmax[1] - bmin[1],
                    facecolor="#5b9bd5",
                    edgecolor="#2f5f8f",
                    alpha=0.42,
                    linewidth=0.8,
                )
            )

        for cell in cells:
            if cell.get("ix", -1) < 0:
                continue
            ax.add_patch(
                Rectangle(
                    (cell["x0"], cell["y0"]),
                    cell["x1"] - cell["x0"],
                    cell["y1"] - cell["y0"],
                    fill=False,
                    edgecolor="#8c8c8c",
                    alpha=0.35,
                    linewidth=0.6,
                )
            )

        ax.add_patch(
            Rectangle(
                (REGION_MIN[0], REGION_MIN[1]),
                REGION_MAX[0] - REGION_MIN[0],
                REGION_MAX[1] - REGION_MIN[1],
                fill=False,
                edgecolor="#7a3db8",
                linewidth=2.0,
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
            )
        )
        ax.scatter(RX[0], RX[1], marker="*", s=120, color="#1f77b4", edgecolor="white", linewidth=0.7, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("x / m")
        ax.grid(alpha=0.22)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    axes[0].scatter(tx_xy[:, 0], tx_xy[:, 1], s=5.5, color="#f04b4b", alpha=0.72, linewidth=0, zorder=4)
    axes[1].scatter(tx_xy[:, 0], tx_xy[:, 1], s=3.0, color="#f04b4b", alpha=0.22, linewidth=0, zorder=3)
    axes[1].scatter(train_xy[:, 0], train_xy[:, 1], s=17, color="#111827", alpha=0.9, linewidth=0, zorder=5)
    axes[0].set_ylabel("y / m")
    fig.suptitle("C1 expanded fixed-Rx / moving-Tx sample positions", y=0.98, fontsize=14)
    fig.tight_layout()
    path = OUT / "c1_tx2000_stratified20_positions.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(OUT / "c1_tx2000_stratified20_positions.pdf", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_cell_counts(cells: list[dict]) -> Path:
    xs, ys = cell_edges()
    counts = np.zeros((len(ys) - 1, len(xs) - 1), dtype=np.float64)
    open_frac = np.zeros_like(counts)
    for cell in cells:
        ix, iy = int(cell.get("ix", -1)), int(cell.get("iy", -1))
        if ix < 0 or iy < 0:
            continue
        counts[iy, ix] = cell["accepted"]
        open_frac[iy, ix] = cell["open_fraction_proxy"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), dpi=180)
    im0 = axes[0].imshow(counts, origin="lower", cmap="viridis", extent=[xs[0], xs[-1], ys[0], ys[-1]], aspect="equal")
    axes[0].set_title("Accepted Tx count per 20m cell")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    im1 = axes[1].imshow(open_frac, origin="lower", cmap="magma", vmin=0, vmax=1, extent=[xs[0], xs[-1], ys[0], ys[-1]], aspect="equal")
    axes[1].set_title("Open-space fraction proxy")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.set_xlabel("x / m")
        ax.set_ylabel("y / m")
        ax.set_xticks(xs)
        ax.set_yticks(ys)
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    path = OUT / "c1_tx2000_stratified20_cell_stats.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    ensure_dir(OUT)
    scene = load_scene_unmerged(SCENE_NAME)
    boxes = collect_building_boxes(scene)
    tx, cells = stratified_tx_positions(boxes)
    fps_points = (tx[:, :2] - REGION_MIN[None, :]) / (REGION_MAX - REGION_MIN)[None, :]
    train_idx = farthest_point_sample(fps_points, NUM_TRAIN)
    test_idx = np.array([i for i in range(NUM_TX) if i not in set(train_idx.tolist())], dtype=np.int64)

    np.save(OUT / "tx_positions.npy", tx)
    np.save(OUT / "train_indices.npy", np.sort(train_idx))
    np.save(OUT / "test_indices.npy", test_idx)
    np.savetxt(OUT / "tx_positions.csv", tx, delimiter=",", header="x,y,z", comments="", fmt="%.8f")
    np.savetxt(OUT / "train_indices.txt", np.sort(train_idx), fmt="%d")
    np.savetxt(OUT / "test_indices.txt", test_idx, fmt="%d")

    positions_png = plot_distribution(tx, np.sort(train_idx), boxes, cells)
    cell_png = plot_cell_counts(cells)
    accepted_counts = [cell["accepted"] for cell in cells if int(cell.get("ix", -1)) >= 0]
    manifest = {
        "name": "c1_tx2000_stratified20_preview",
        "scene": SCENE_NAME,
        "num_tx": NUM_TX,
        "num_train": NUM_TRAIN,
        "seed": SEED,
        "rx_position_xyz": RX.tolist(),
        "tx_region_min_xyz": [float(REGION_MIN[0]), float(REGION_MIN[1]), Z_TX],
        "tx_region_max_xyz": [float(REGION_MAX[0]), float(REGION_MAX[1]), Z_TX],
        "old_tx_region_min_xyz": [float(OLD_MIN[0]), float(OLD_MIN[1]), Z_TX],
        "old_tx_region_max_xyz": [float(OLD_MAX[0]), float(OLD_MAX[1]), Z_TX],
        "cell_size_m": CELL_SIZE,
        "grid_shape_xy": [int((REGION_MAX[0] - REGION_MIN[0]) / CELL_SIZE), int((REGION_MAX[1] - REGION_MIN[1]) / CELL_SIZE)],
        "target_per_cell": NUM_TX // len(accepted_counts),
        "accepted_per_cell_min": int(np.min(accepted_counts)),
        "accepted_per_cell_max": int(np.max(accepted_counts)),
        "accepted_per_cell_mean": float(np.mean(accepted_counts)),
        "reject_buildings_bbox_proxy": True,
        "rx_exclusion_radius_m": RX_EXCLUSION_RADIUS_M,
        "positions_png": str(positions_png),
        "cell_stats_png": str(cell_png),
        "cells": cells,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "cells"}, indent=2))


if __name__ == "__main__":
    main()

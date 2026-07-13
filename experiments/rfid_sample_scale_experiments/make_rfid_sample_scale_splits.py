from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read_indices(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.int64).reshape(-1)


def normalize_box(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    span = np.maximum(hi - lo, 1e-8)
    return (coords - lo) / span, lo, hi


def farthest_point_order(coords_norm: np.ndarray, seed: int = 8371) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = coords_norm.shape[0]
    center = coords_norm.mean(axis=0)
    first_candidates = np.flatnonzero(
        np.linalg.norm(coords_norm - center[None, :], axis=1)
        <= np.percentile(np.linalg.norm(coords_norm - center[None, :], axis=1), 20)
    )
    first = int(rng.choice(first_candidates)) if len(first_candidates) else int(np.argmin(np.linalg.norm(coords_norm - center[None, :], axis=1)))

    order = np.empty(n, dtype=np.int64)
    selected = np.zeros(n, dtype=bool)
    min_d2 = np.full(n, np.inf, dtype=np.float64)
    current = first
    for i in range(n):
        order[i] = current
        selected[current] = True
        diff = coords_norm - coords_norm[current][None, :]
        d2 = np.einsum("ij,ij->i", diff, diff)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[selected] = -1.0
        if i + 1 < n:
            current = int(np.argmax(min_d2))
    return order


def ensure_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if src.is_dir():
        os.symlink(src, dst, target_is_directory=True)
    else:
        os.symlink(src, dst)


def write_index_files(split_dir: Path, train_zero: np.ndarray, test_zero: np.ndarray) -> None:
    train_one = np.array([f"{int(i) + 1:05d}" for i in train_zero])
    test_one = np.array([f"{int(i) + 1:05d}" for i in test_zero])
    np.savetxt(split_dir / "train_index_zero_based.txt", np.sort(train_zero), fmt="%d")
    np.savetxt(split_dir / "test_index_zero_based.txt", np.sort(test_zero), fmt="%d")
    np.savetxt(split_dir / "train_index_one_based.txt", np.sort(train_one), fmt="%s")
    np.savetxt(split_dir / "test_index_one_based.txt", np.sort(test_one), fmt="%s")


def make_data_dirs(root: Path, source_data: Path, tag: str, split_dir: Path) -> None:
    pe_dir = root / "data" / "pe_gsrf" / tag
    wrf_dir = root / "data" / "wrf" / tag / "data_test200"
    for data_dir in (pe_dir, wrf_dir):
        data_dir.mkdir(parents=True, exist_ok=True)
        ensure_symlink(source_data / "spectrum", data_dir / "spectrum")
        ensure_symlink(source_data / "tx_pos.csv", data_dir / "tx_pos.csv")
        ensure_symlink(source_data / "gateway_info.yml", data_dir / "gateway_info.yml")
        ensure_symlink(source_data / "points3D.ply", data_dir / "points3D.ply")

    for data_dir in (pe_dir,):
        src_train = split_dir / "train_index_zero_based.txt"
        src_test = split_dir / "test_index_zero_based.txt"
        for src, name in ((src_train, "train_index.txt"), (src_test, "test_index.txt")):
            dst = data_dir / name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src, dst)

    for data_dir in (wrf_dir,):
        src_train = split_dir / "train_index_one_based.txt"
        src_test = split_dir / "test_index_one_based.txt"
        for src, name in ((src_train, "train_index.txt"), (src_test, "test_index.txt")):
            dst = data_dir / name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src, dst)


def grid_coverage(coords_norm_all: np.ndarray, subset_mask: np.ndarray, bins=(5, 5, 3)) -> dict:
    coords_safe = np.clip(coords_norm_all.astype(np.float64), 0.0, 1.0)
    idx_all = np.floor(coords_safe * np.asarray(bins, dtype=np.float64)[None, :]).astype(int)
    idx_all = np.minimum(idx_all, np.asarray(bins, dtype=np.int64)[None, :] - 1)
    idx_all = np.maximum(idx_all, 0)
    idx_sub = idx_all[subset_mask]
    flat_all = np.ravel_multi_index(idx_all.T, bins)
    flat_sub = np.ravel_multi_index(idx_sub.T, bins) if len(idx_sub) else np.array([], dtype=np.int64)
    full_occ = set(flat_all.tolist())
    sub_occ = set(flat_sub.tolist())
    return {
        "bins": list(bins),
        "full_occupied_cells": int(len(full_occ)),
        "subset_occupied_cells": int(len(sub_occ)),
        "coverage_ratio_of_full_occupied": float(len(sub_occ) / max(len(full_occ), 1)),
    }


def subset_diagnostics(
    coords: np.ndarray,
    coords_norm_train: np.ndarray,
    train_pool: np.ndarray,
    selected_zero: np.ndarray,
    test_zero: np.ndarray,
    out_dir: Path,
    tag: str,
) -> dict:
    selected_set = set(selected_zero.tolist())
    subset_pool_mask = np.array([int(idx) in selected_set for idx in train_pool], dtype=bool)
    train_coords = coords[train_pool]
    sub_coords = coords[selected_zero]
    test_coords = coords[test_zero]

    bbox_full_min = train_coords.min(axis=0)
    bbox_full_max = train_coords.max(axis=0)
    bbox_sub_min = sub_coords.min(axis=0)
    bbox_sub_max = sub_coords.max(axis=0)
    bbox_ratio = (bbox_sub_max - bbox_sub_min) / np.maximum(bbox_full_max - bbox_full_min, 1e-8)

    diag = {
        "tag": tag,
        "train_count": int(len(selected_zero)),
        "test_count": int(len(test_zero)),
        "bbox_full_train_min": bbox_full_min.tolist(),
        "bbox_full_train_max": bbox_full_max.tolist(),
        "bbox_subset_min": bbox_sub_min.tolist(),
        "bbox_subset_max": bbox_sub_max.tolist(),
        "bbox_span_ratio_xyz": bbox_ratio.tolist(),
        "grid_coverage": grid_coverage(coords_norm_train, subset_pool_mask),
    }

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for dims, name in [((0, 1), "xy"), ((0, 2), "xz"), ((1, 2), "yz")]:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(train_coords[:, dims[0]], train_coords[:, dims[1]], s=5, c="#c9c9c9", label="train pool", alpha=0.55)
        ax.scatter(test_coords[:, dims[0]], test_coords[:, dims[1]], s=5, c="#a7c7e7", label="fixed test", alpha=0.45)
        ax.scatter(sub_coords[:, dims[0]], sub_coords[:, dims[1]], s=9, c="#d62728", label=f"selected {len(selected_zero)}", alpha=0.85)
        ax.set_xlabel("xyz"[dims[0]])
        ax.set_ylabel("xyz"[dims[1]])
        ax.set_title(tag)
        ax.legend(markerscale=2.0, fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{tag}_{name}.png", dpi=180)
        plt.close(fig)
    return diag


def main() -> None:
    source_data = Path(os.environ.get("RFID_DATA_DIR", "/home/xnchen/projects/GSRF-repro/src/data/rfid")).resolve()
    root = Path(os.environ.get("SCALE_ROOT", "/home/xnchen/projects/rfid_sample_scale_experiments")).resolve()
    seed = int(os.environ.get("SPLIT_SEED", "8371"))
    sizes_env = os.environ.get("TRAIN_SIZES", "800,1600,2400,3200,4000")

    tx = pd.read_csv(source_data / "tx_pos.csv")[["x", "y", "z"]].values.astype(np.float32)
    train_pool = read_indices(source_data / "train_index.txt")
    test_zero = read_indices(source_data / "test_index.txt")
    coords_train = tx[train_pool]
    coords_norm_train, bbox_min, bbox_max = normalize_box(coords_train)
    order_in_pool = farthest_point_order(coords_norm_train, seed=seed)
    ordered_zero = train_pool[order_in_pool]

    requested_sizes = [int(x) for x in sizes_env.split(",") if x.strip()]
    sizes = [s for s in requested_sizes if s < len(train_pool)] + [int(len(train_pool))]

    root.mkdir(parents=True, exist_ok=True)
    split_root = root / "splits"
    split_root.mkdir(parents=True, exist_ok=True)

    manifest = {
        "source_data": str(source_data),
        "root": str(root),
        "seed": seed,
        "sampling": "nested farthest-point sampling over box-normalized Tx coordinates within the original train pool",
        "train_pool_count": int(len(train_pool)),
        "fixed_test_count": int(len(test_zero)),
        "train_pool_bbox_min": bbox_min.tolist(),
        "train_pool_bbox_max": bbox_max.tolist(),
        "sizes": [],
    }

    for size in sizes:
        tag = f"k{size:04d}" if size < len(train_pool) else f"k{size}_full"
        split_dir = split_root / tag
        split_dir.mkdir(parents=True, exist_ok=True)
        selected_zero = ordered_zero[:size]
        write_index_files(split_dir, selected_zero, test_zero)
        diag = subset_diagnostics(tx, coords_norm_train, train_pool, selected_zero, test_zero, split_dir, tag)
        with open(split_dir / "diagnostics.json", "w") as f:
            json.dump(diag, f, indent=2)
        make_data_dirs(root, source_data, tag, split_dir)
        manifest["sizes"].append(
            {
                "tag": tag,
                "train_count": int(size),
                "split_dir": str(split_dir),
                "pe_gsrf_data_dir": str(root / "data" / "pe_gsrf" / tag),
                "wrf_run_dir": str(root / "data" / "wrf" / tag),
                "diagnostics": diag,
            }
        )

    with open(root / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

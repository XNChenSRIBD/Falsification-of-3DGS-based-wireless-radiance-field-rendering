from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_c1_fixed_rx_dataset import (
    C1_CENTER,
    C1_RX,
    configure_reusable_scene,
    ensure_dir,
    save_preview_heatmaps,
    summarize_sample,
    write_json,
)
from smoke_pseudospectrum import (
    SmokeConfig,
    collapse_cir_to_rx_antennas,
    json_default,
    phase_pseudospectrum,
    point3_to_numpy,
    summarize_paths,
)


EXPANDED_XY_MIN = np.asarray([-184.0, -256.0], dtype=np.float64)
EXPANDED_XY_MAX = np.asarray([-84.0, -156.0], dtype=np.float64)


def load_indices(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    values = np.load(path).astype(np.int64)
    if values.ndim != 1:
        raise ValueError(f"Expected a 1D index array at {path}, got shape {values.shape}")
    return values


def make_splits(count: int, train_indices_path: Path | None, test_indices_path: Path | None) -> dict[str, list[int]]:
    train = load_indices(train_indices_path)
    test = load_indices(test_indices_path)
    all_idx = np.arange(count, dtype=np.int64)

    if train is None:
        raise ValueError("--train-indices is required for the accepted 200/1800 split")
    if test is None:
        mask = np.ones(count, dtype=bool)
        mask[train] = False
        test = all_idx[mask]

    if train.min(initial=0) < 0 or test.min(initial=0) < 0:
        raise ValueError("Split indices must be non-negative")
    if train.max(initial=-1) >= count or test.max(initial=-1) >= count:
        raise ValueError(f"Split index out of range for count={count}")
    overlap = np.intersect1d(train, test)
    if overlap.size:
        raise ValueError(f"Train/test splits overlap, first overlap index={int(overlap[0])}")

    return {
        "train": np.sort(train).astype(int).tolist(),
        "val": [],
        "test": np.sort(test).astype(int).tolist(),
    }


def save_position_map(path: Path, tx_positions: np.ndarray, splits: dict[str, list[int]]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 6.0), dpi=180)
    train = np.asarray(splits["train"], dtype=np.int64)
    test = np.asarray(splits["test"], dtype=np.int64)

    ax.scatter(
        tx_positions[test, 0],
        tx_positions[test, 1],
        s=6,
        c="#ef4444",
        alpha=0.62,
        linewidths=0,
        label=f"test ({test.size})",
    )
    ax.scatter(
        tx_positions[train, 0],
        tx_positions[train, 1],
        s=16,
        c="#2563eb",
        alpha=0.95,
        linewidths=0,
        label=f"train ({train.size})",
    )
    ax.scatter([C1_RX[0]], [C1_RX[1]], marker="*", s=190, c="#0f766e", edgecolor="white", linewidth=0.8)

    ax.add_patch(
        plt.Rectangle(
            tuple(EXPANDED_XY_MIN),
            float(EXPANDED_XY_MAX[0] - EXPANDED_XY_MIN[0]),
            float(EXPANDED_XY_MAX[1] - EXPANDED_XY_MIN[1]),
            fill=False,
            edgecolor="#ff8c00",
            linestyle="--",
            linewidth=1.6,
        )
    )
    for x in np.arange(EXPANDED_XY_MIN[0], EXPANDED_XY_MAX[0] + 0.1, 20.0):
        ax.axvline(x, color="#475569", linewidth=0.35, alpha=0.22)
    for y in np.arange(EXPANDED_XY_MIN[1], EXPANDED_XY_MAX[1] + 0.1, 20.0):
        ax.axhline(y, color="#475569", linewidth=0.35, alpha=0.22)

    margin = 10.0
    ax.set_xlim(EXPANDED_XY_MIN[0] - margin, EXPANDED_XY_MAX[0] + margin)
    ax.set_ylim(EXPANDED_XY_MIN[1] - margin, EXPANDED_XY_MAX[1] + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.16)
    ax.set_title("C1 fixed-Rx / moving-Tx sample positions")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_metadata(root: Path, cfg: SmokeConfig, tx_positions_path: Path, splits: dict[str, list[int]], args: argparse.Namespace) -> None:
    write_json(
        root / "metadata.json",
        {
            "name": "sionna_munich_c1_fixed_rx_moving_tx2000_stratified20_pseudospectrum",
            "description": "NeRF2-style fixed-Rx/moving-Tx receiver-array phase pseudospectrum dataset with 2000 spatially spread Tx samples.",
            "config": asdict(cfg),
            "mechanisms": {
                "los": cfg.los,
                "specular_reflection": cfg.specular_reflection,
                "diffuse_reflection": cfg.diffuse_reflection,
                "refraction": cfg.refraction,
                "diffraction": cfg.diffraction,
                "edge_diffraction": cfg.edge_diffraction,
                "max_depth": cfg.max_depth,
                "synthetic_array": cfg.synthetic_array,
            },
            "rx_position_xyz": list(C1_RX),
            "tx_region_center_xyz": list(C1_CENTER),
            "sampling": {
                "method": "accepted fast preview: 100m x 100m C1 window, 20m cells, 80 Tx per cell, no building-bbox rejection, Rx exclusion radius 8m",
                "source_tx_positions": str(tx_positions_path),
                "xy_min": EXPANDED_XY_MIN.tolist(),
                "xy_max": EXPANDED_XY_MAX.tolist(),
                "cell_size_m": 20.0,
                "train_selection": "farthest-point sampling from the 2000 Tx pool",
                "train_count": len(splits["train"]),
                "test_count": len(splits["test"]),
                "seed": int(args.seed),
            },
            "data_files": {
                "tx_positions": "tx_positions.npy",
                "rx_position": "rx_position.npy",
                "spectra": "spectra_phase_90x360.npy",
                "array_measurements": "array_measurements_complex64.npy",
                "path_stats": "path_stats.csv",
                "splits": "splits.json",
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tx-positions", type=Path, required=True)
    parser.add_argument("--train-indices", type=Path, required=True)
    parser.add_argument("--test-indices", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/c1_fixed_rx_tx2000_stratified20_depth6_nodiff"))
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--max-num-paths-per-src", type=int, default=20000)
    parser.add_argument("--samples-per-src", type=int, default=1000000)
    args = parser.parse_args()

    root = ensure_dir(args.output_dir)
    logs_dir = ensure_dir(root / "logs")
    start_time = time.time()

    tx_positions = np.load(args.tx_positions).astype(np.float32)
    if tx_positions.ndim != 2 or tx_positions.shape[1] != 3:
        raise ValueError(f"Expected Tx positions with shape (N, 3), got {tx_positions.shape}")
    count = int(tx_positions.shape[0])
    splits = make_splits(count, args.train_indices, args.test_indices)

    cfg = SmokeConfig(
        rx_position=C1_RX,
        tx_position=C1_CENTER,
        tx_region_center=C1_CENTER,
        max_depth=int(args.max_depth),
        diffuse_reflection=True,
        refraction=True,
        diffraction=False,
        edge_diffraction=False,
        max_num_paths_per_src=int(args.max_num_paths_per_src),
        samples_per_src=int(args.samples_per_src),
        synthetic_array=True,
    )

    write_metadata(root, cfg, args.tx_positions, splits, args)
    write_json(root / "splits.json", splits)
    np.save(root / "tx_positions.npy", tx_positions)
    np.save(root / "rx_position.npy", np.asarray(C1_RX, dtype=np.float32))
    save_position_map(root / "tx_positions_map.png", tx_positions, splits)

    spectra = np.lib.format.open_memmap(
        root / "spectra_phase_90x360.npy",
        mode="w+",
        dtype=np.float32,
        shape=(count, cfg.elevation_size, cfg.azimuth_size),
    )
    measurements = np.lib.format.open_memmap(
        root / "array_measurements_complex64.npy",
        mode="w+",
        dtype=np.complex64,
        shape=(count, cfg.rx_rows * cfg.rx_cols),
    )

    mi, scene, PathSolver, tx, rx = configure_reusable_scene(cfg)
    solver = PathSolver()
    normalized_positions = point3_to_numpy(scene.rx_array.normalized_positions)

    stats_path = root / "path_stats.csv"
    fields = [
        "index",
        "tx_x",
        "tx_y",
        "tx_z",
        "num_paths",
        "los_like",
        "nlos_like",
        "h_abs_mean",
        "spectrum_mean",
        "peak_azimuth_deg",
        "peak_elevation_deg",
        "elapsed_s",
    ]
    rows: list[dict[str, Any]] = []
    with stats_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, tx_position in enumerate(tx_positions):
            iter_start = time.time()
            tx.position = [float(v) for v in tx_position]
            tx.look_at(rx)
            paths = solver(
                scene=scene,
                max_depth=cfg.max_depth,
                los=cfg.los,
                specular_reflection=cfg.specular_reflection,
                diffuse_reflection=cfg.diffuse_reflection,
                refraction=cfg.refraction,
                diffraction=cfg.diffraction,
                edge_diffraction=cfg.edge_diffraction,
                synthetic_array=cfg.synthetic_array,
                seed=int(args.seed) + i,
                max_num_paths_per_src=cfg.max_num_paths_per_src,
                samples_per_src=cfg.samples_per_src,
            )
            a, _ = paths.cir(num_time_steps=1, normalize_delays=False, out_type="numpy")
            h_ant, cir_info = collapse_cir_to_rx_antennas(np.asarray(a))
            spectrum, _, _ = phase_pseudospectrum(h_ant, normalized_positions, cfg.azimuth_size, cfg.elevation_size)
            spectra[i] = spectrum
            measurements[i] = h_ant.astype(np.complex64)
            path_summary = summarize_paths(paths, cir_info)
            row = summarize_sample(i, tx_position, h_ant, spectrum, path_summary, time.time() - iter_start)
            rows.append(row)
            writer.writerow(row)
            f.flush()
            if (i + 1) % 10 == 0 or i == 0:
                elapsed = time.time() - start_time
                progress = {
                    "completed": i + 1,
                    "total": count,
                    "elapsed_s": elapsed,
                    "mean_iter_s": elapsed / float(i + 1),
                    "eta_s": elapsed / float(i + 1) * float(count - i - 1),
                    "last": row,
                }
                write_json(logs_dir / "progress.json", progress)
                print(json.dumps(progress, default=json_default), flush=True)

    spectra.flush()
    measurements.flush()
    save_preview_heatmaps(root, np.asarray(spectra[: min(8, count)]), rows, max_count=8)
    stats_summary = {
        "count": count,
        "elapsed_s": float(time.time() - start_time),
        "num_paths_mean": float(np.mean([row["num_paths"] for row in rows])),
        "num_paths_min": int(np.min([row["num_paths"] for row in rows])),
        "num_paths_max": int(np.max([row["num_paths"] for row in rows])),
        "spectrum_mean_mean": float(np.mean([row["spectrum_mean"] for row in rows])),
        "h_abs_mean_mean": float(np.mean([row["h_abs_mean"] for row in rows])),
        "train_count": len(splits["train"]),
        "test_count": len(splits["test"]),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "mitsuba_variant": mi.variant(),
    }
    write_json(root / "summary.json", stats_summary)
    print(json.dumps(stats_summary, indent=2, default=json_default), flush=True)


if __name__ == "__main__":
    main()

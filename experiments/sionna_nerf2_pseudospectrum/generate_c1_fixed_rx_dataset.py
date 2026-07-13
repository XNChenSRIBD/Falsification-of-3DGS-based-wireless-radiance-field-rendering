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

from propose_candidate_regions import (
    collect_building_boxes,
    load_scene_unmerged,
    point_inside_any,
)
from smoke_pseudospectrum import (
    SmokeConfig,
    collapse_cir_to_rx_antennas,
    import_sionna,
    json_default,
    phase_pseudospectrum,
    point3_to_numpy,
    summarize_paths,
    top_peaks,
)


C1_RX = (-160.00000000000003, -251.0333209967908, 1.5)
C1_CENTER = (-134.0, -206.0, 1.5)
C1_WINDOW_MIN = (-159.0, -231.0, 1.5)
C1_WINDOW_MAX = (-109.0, -181.0, 1.5)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def farthest_point_sample(points: np.ndarray, count: int) -> np.ndarray:
    if points.shape[0] < count:
        raise ValueError(f"Need at least {count} candidate points, got {points.shape[0]}")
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


def make_tx_positions(
    count: int,
    seed: int,
    reject_buildings: bool,
    scene_name: str,
    grid_size: int = 96,
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    mn = np.asarray(C1_WINDOW_MIN[:2], dtype=np.float64)
    mx = np.asarray(C1_WINDOW_MAX[:2], dtype=np.float64)
    span = mx - mn

    cells = np.linspace(0.0, 1.0, grid_size + 1)
    xs0, ys0 = np.meshgrid(cells[:-1], cells[:-1], indexing="xy")
    jitter = rng.random((grid_size, grid_size, 2))
    pts01 = np.stack([xs0, ys0], axis=-1) + jitter / float(grid_size)
    candidates = mn[None, :] + pts01.reshape(-1, 2) * span[None, :]

    boxes: list[dict[str, Any]] = []
    building_reject_count = 0
    if reject_buildings:
        scene_for_boxes = load_scene_unmerged(scene_name)
        boxes = collect_building_boxes(scene_for_boxes)
        inside = point_inside_any(candidates, boxes)
        building_reject_count = int(inside.sum())
        candidates = candidates[~inside]

    attempts = 0
    while candidates.shape[0] < count:
        attempts += 1
        extra = mn[None, :] + rng.random((grid_size * grid_size, 2)) * span[None, :]
        if reject_buildings:
            extra = extra[~point_inside_any(extra, boxes)]
        candidates = np.concatenate([candidates, extra], axis=0)
        if attempts > 20 and candidates.shape[0] < count:
            raise RuntimeError("Could not sample enough open Tx positions")

    selected = farthest_point_sample(candidates, count)
    xy = candidates[selected]
    tx_positions = np.column_stack([xy, np.full(count, C1_CENTER[2], dtype=np.float64)]).astype(np.float32)
    sampling_info = {
        "method": "jittered grid candidates + building bbox rejection + farthest-point sampling",
        "seed": seed,
        "grid_size": grid_size,
        "num_candidates_after_rejection": int(candidates.shape[0]),
        "building_reject_count_from_initial_grid": building_reject_count,
        "reject_buildings_bbox_proxy": bool(reject_buildings),
        "window_min_xyz": list(C1_WINDOW_MIN),
        "window_max_xyz": list(C1_WINDOW_MAX),
    }
    return tx_positions, sampling_info, boxes


def configure_reusable_scene(cfg: SmokeConfig):
    mi, sionna, PathSolver, PlanarArray, Receiver, Transmitter, load_scene = import_sionna()
    scene_ref = getattr(sionna.rt.scene, cfg.scene_name)
    scene = load_scene(scene_ref)
    scene.frequency = cfg.frequency_hz
    scene.tx_array = PlanarArray(
        num_rows=cfg.tx_rows,
        num_cols=cfg.tx_cols,
        vertical_spacing=cfg.tx_spacing_lambda,
        horizontal_spacing=cfg.tx_spacing_lambda,
        pattern=cfg.tx_pattern,
        polarization=cfg.tx_polarization,
    )
    scene.rx_array = PlanarArray(
        num_rows=cfg.rx_rows,
        num_cols=cfg.rx_cols,
        vertical_spacing=cfg.rx_spacing_lambda,
        horizontal_spacing=cfg.rx_spacing_lambda,
        pattern=cfg.rx_pattern,
        polarization=cfg.rx_polarization,
    )
    tx = Transmitter(name="tx", position=list(cfg.tx_position), display_radius=2)
    rx = Receiver(name="rx", position=list(cfg.rx_position), display_radius=2)
    scene.add(tx)
    scene.add(rx)
    rx.look_at(list(cfg.tx_region_center))
    tx.look_at(rx)
    return mi, scene, PathSolver, tx, rx


def summarize_sample(
    index: int,
    tx_position: np.ndarray,
    h_ant: np.ndarray,
    spectrum: np.ndarray,
    path_summary: dict[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    peak = top_peaks(spectrum, count=1)[0]
    return {
        "index": int(index),
        "tx_x": float(tx_position[0]),
        "tx_y": float(tx_position[1]),
        "tx_z": float(tx_position[2]),
        "num_paths": int(path_summary["cir"]["num_paths_axis"]),
        "los_like": int(path_summary.get("los_like_columns", -1)),
        "nlos_like": int(path_summary.get("nlos_like_columns", -1)),
        "h_abs_mean": float(np.abs(h_ant).mean()),
        "spectrum_mean": float(spectrum.mean()),
        "peak_azimuth_deg": float(peak["azimuth_deg"]),
        "peak_elevation_deg": float(peak["elevation_deg"]),
        "elapsed_s": float(elapsed_s),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")


def create_splits(count: int) -> dict[str, list[int]]:
    all_idx = np.arange(count, dtype=np.int64)
    test = all_idx[9::10]
    val = all_idx[4::10]
    train = np.setdiff1d(all_idx, np.concatenate([val, test]), assume_unique=True)
    return {
        "train": train.astype(int).tolist(),
        "val": val.astype(int).tolist(),
        "test": test.astype(int).tolist(),
    }


def save_position_map(path: Path, tx_positions: np.ndarray, boxes: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 6.0), dpi=180)
    mn = np.asarray(C1_WINDOW_MIN[:2], dtype=np.float64) - 45.0
    mx = np.asarray(C1_WINDOW_MAX[:2], dtype=np.float64) + 45.0
    for row in boxes:
        bmin = row["min"]
        bmax = row["max"]
        if bmax[0] < mn[0] or bmin[0] > mx[0] or bmax[1] < mn[1] or bmin[1] > mx[1]:
            continue
        ax.add_patch(
            plt.Rectangle(
                (bmin[0], bmin[1]),
                bmax[0] - bmin[0],
                bmax[1] - bmin[1],
                facecolor=(0.15, 0.45, 0.75, 0.35),
                edgecolor=(0.10, 0.10, 0.10, 0.50),
                linewidth=0.35,
            )
        )
    ax.scatter(tx_positions[:, 0], tx_positions[:, 1], s=6, c="#d62728", alpha=0.78, linewidths=0)
    ax.scatter([C1_RX[0]], [C1_RX[1]], marker="*", s=190, c="#1f77b4", edgecolor="white", linewidth=0.8)
    ax.add_patch(
        plt.Rectangle(
            (C1_WINDOW_MIN[0], C1_WINDOW_MIN[1]),
            C1_WINDOW_MAX[0] - C1_WINDOW_MIN[0],
            C1_WINDOW_MAX[1] - C1_WINDOW_MIN[1],
            fill=False,
            edgecolor="#ff8c00",
            linestyle="--",
            linewidth=1.6,
        )
    )
    ax.set_xlim(mn[0], mx[0])
    ax.set_ylim(mn[1], mx[1])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.set_title("C1 fixed-Rx / moving-Tx sample positions")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_preview_heatmaps(root: Path, spectra: np.ndarray, rows: list[dict[str, Any]], max_count: int = 8) -> None:
    count = min(max_count, spectra.shape[0])
    if count <= 0:
        return
    fig, axes = plt.subplots(2, int(math.ceil(count / 2)), figsize=(3.3 * int(math.ceil(count / 2)), 5.2), dpi=160)
    axes_arr = np.asarray(axes).reshape(-1)
    for i, ax in enumerate(axes_arr):
        if i >= count:
            ax.axis("off")
            continue
        row = rows[i]
        ax.imshow(spectra[i], origin="lower", aspect="auto", extent=[0, 360, 0, 90], cmap="turbo", vmin=0, vmax=1)
        ax.set_title(f"#{i} peak=({row['peak_azimuth_deg']:.0f},{row['peak_elevation_deg']:.0f})", fontsize=8)
        ax.set_xlabel("Az")
        ax.set_ylabel("El")
    fig.tight_layout()
    fig.savefig(root / "preview_first8_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/c1_fixed_rx_tx1000_depth6_nodiff"))
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--grid-size", type=int, default=96)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--max-num-paths-per-src", type=int, default=20000)
    parser.add_argument("--samples-per-src", type=int, default=1000000)
    parser.add_argument("--reject-buildings", dest="reject_buildings", action="store_true")
    parser.add_argument("--no-reject-buildings", dest="reject_buildings", action="store_false")
    parser.set_defaults(reject_buildings=True)
    args = parser.parse_args()

    root = ensure_dir(args.output_dir)
    logs_dir = ensure_dir(root / "logs")
    start_time = time.time()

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
    tx_positions, sampling_info, boxes = make_tx_positions(
        count=int(args.count),
        seed=int(args.seed),
        reject_buildings=bool(args.reject_buildings),
        scene_name=cfg.scene_name,
        grid_size=int(args.grid_size),
    )
    write_json(
        root / "metadata.json",
        {
            "name": "sionna_munich_c1_fixed_rx_moving_tx_pseudospectrum",
            "description": "NeRF2-style fixed-Rx/moving-Tx receiver-array phase pseudospectrum dataset.",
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
            "sampling": sampling_info,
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
    write_json(root / "splits.json", create_splits(int(args.count)))
    np.save(root / "tx_positions.npy", tx_positions)
    np.save(root / "rx_position.npy", np.asarray(C1_RX, dtype=np.float32))
    save_position_map(root / "tx_positions_map.png", tx_positions, boxes)

    spectra = np.lib.format.open_memmap(
        root / "spectra_phase_90x360.npy",
        mode="w+",
        dtype=np.float32,
        shape=(int(args.count), cfg.elevation_size, cfg.azimuth_size),
    )
    measurements = np.lib.format.open_memmap(
        root / "array_measurements_complex64.npy",
        mode="w+",
        dtype=np.complex64,
        shape=(int(args.count), cfg.rx_rows * cfg.rx_cols),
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
                    "total": int(args.count),
                    "elapsed_s": elapsed,
                    "mean_iter_s": elapsed / float(i + 1),
                    "eta_s": elapsed / float(i + 1) * float(int(args.count) - i - 1),
                    "last": row,
                }
                write_json(logs_dir / "progress.json", progress)
                print(json.dumps(progress, default=json_default), flush=True)

    spectra.flush()
    measurements.flush()
    save_preview_heatmaps(root, np.asarray(spectra[: min(8, int(args.count))]), rows, max_count=8)
    stats_summary = {
        "count": int(args.count),
        "elapsed_s": float(time.time() - start_time),
        "num_paths_mean": float(np.mean([row["num_paths"] for row in rows])),
        "num_paths_min": int(np.min([row["num_paths"] for row in rows])),
        "num_paths_max": int(np.max([row["num_paths"] for row in rows])),
        "spectrum_mean_mean": float(np.mean([row["spectrum_mean"] for row in rows])),
        "h_abs_mean_mean": float(np.mean([row["h_abs_mean"] for row in rows])),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "mitsuba_variant": mi.variant(),
    }
    write_json(root / "summary.json", stats_summary)
    print(json.dumps(stats_summary, indent=2, default=json_default), flush=True)


if __name__ == "__main__":
    main()

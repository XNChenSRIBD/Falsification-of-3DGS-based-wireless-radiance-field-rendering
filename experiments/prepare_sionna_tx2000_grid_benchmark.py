from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


GRID_XY_MIN = np.asarray([-184.0, -256.0], dtype=np.float32)
GRID_XY_MAX = np.asarray([-84.0, -156.0], dtype=np.float32)
GRID_CENTER = np.asarray([-134.0, -206.0, 1.5], dtype=np.float32)
GRID_SCALE = 50.0
CELL_SIZE = 20.0
RX_ORIENTATION_QUAT_XYZW = [0.0, 0.0, 0.5, 0.8660254037844386]


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def symlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def select_grid_balanced_train(tx_raw: np.ndarray, seed: int, per_cell: int) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    xy = tx_raw[:, :2]
    grid_shape = np.ceil((GRID_XY_MAX - GRID_XY_MIN) / CELL_SIZE).astype(int)
    cells: dict[tuple[int, int], list[int]] = {}
    for i, p in enumerate(xy):
        cell = np.floor((p - GRID_XY_MIN) / CELL_SIZE).astype(int)
        cell = np.clip(cell, 0, grid_shape - 1)
        key = (int(cell[0]), int(cell[1]))
        cells.setdefault(key, []).append(i)

    expected = int(grid_shape[0] * grid_shape[1])
    if len(cells) != expected:
        raise RuntimeError(f"Expected {expected} populated cells, got {len(cells)}")

    train = []
    cell_counts = {}
    for key in sorted(cells):
        idx = np.asarray(cells[key], dtype=np.int64)
        if idx.size < per_cell:
            raise RuntimeError(f"Cell {key} only has {idx.size} points, need {per_cell}")
        chosen = rng.choice(idx, size=per_cell, replace=False)
        train.extend(chosen.tolist())
        cell_counts[f"{key[0]},{key[1]}"] = int(chosen.size)

    train_idx = np.asarray(sorted(train), dtype=np.int64)
    mask = np.ones(tx_raw.shape[0], dtype=bool)
    mask[train_idx] = False
    test_idx = np.flatnonzero(mask).astype(np.int64)
    info = {
        "method": "grid-balanced random sampling",
        "seed": int(seed),
        "xy_min": GRID_XY_MIN.tolist(),
        "xy_max": GRID_XY_MAX.tolist(),
        "cell_size_m": float(CELL_SIZE),
        "grid_shape_xy": grid_shape.astype(int).tolist(),
        "train_per_cell": int(per_cell),
        "cell_train_counts": cell_counts,
    }
    return train_idx, test_idx, info


def save_spectra_pngs(spectra: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, spec in enumerate(spectra):
        arr = np.clip(np.rint(spec * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(out_dir / f"{i + 1:05d}.png")


def write_indices(root: Path, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    split_root = root / "splits" / "k0200"
    split_root.mkdir(parents=True, exist_ok=True)
    np.savetxt(split_root / "train_index_zero_based.txt", train_idx, fmt="%d")
    np.savetxt(split_root / "test_index_zero_based.txt", test_idx, fmt="%d")
    train_one = np.asarray([f"{i + 1:05d}" for i in train_idx])
    test_one = np.asarray([f"{i + 1:05d}" for i in test_idx])
    np.savetxt(split_root / "train_index_one_based.txt", train_one, fmt="%s")
    np.savetxt(split_root / "test_index_one_based.txt", test_one, fmt="%s")


def write_gateway(path: Path, rx_raw: np.ndarray, rx_norm: np.ndarray) -> None:
    lines = [
        "dataset_name: sionna_munich_c1_tx2000_grid_norm100",
        "coordinate_preprocess:",
        "  type: norm100",
        "  formula: (xyz - grid_center_xyz_m) / 50.0",
        "  grid_center_xyz_m:",
        f"  - {float(GRID_CENTER[0])}",
        f"  - {float(GRID_CENTER[1])}",
        f"  - {float(GRID_CENTER[2])}",
        f"  grid_scale_m: {float(GRID_SCALE)}",
        "  raw_rx_position_xyz_m:",
        f"  - {float(rx_raw[0])}",
        f"  - {float(rx_raw[1])}",
        f"  - {float(rx_raw[2])}",
        "gateway1:",
        "  position:",
        f"  - {float(rx_norm[0])}",
        f"  - {float(rx_norm[1])}",
        f"  - {float(rx_norm[2])}",
        "  orientation:",
    ]
    lines.extend(f"  - {float(v)}" for v in RX_ORIENTATION_QUAT_XYZW)
    write_text(path, "\n".join(lines) + "\n")


def save_train_map(path: Path, tx_raw: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, rx_raw: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 6.2), dpi=180)
    ax.scatter(tx_raw[test_idx, 0], tx_raw[test_idx, 1], s=5, c="#ef4444", alpha=0.45, linewidths=0, label=f"test ({len(test_idx)})")
    ax.scatter(tx_raw[train_idx, 0], tx_raw[train_idx, 1], s=16, c="#2563eb", alpha=0.95, linewidths=0, label=f"train ({len(train_idx)})")
    ax.scatter([rx_raw[0]], [rx_raw[1]], marker="*", s=190, c="#0f766e", edgecolor="white", linewidth=0.8)
    for x in np.arange(GRID_XY_MIN[0], GRID_XY_MAX[0] + 0.1, CELL_SIZE):
        ax.axvline(x, color="#334155", linewidth=0.45, alpha=0.25)
    for y in np.arange(GRID_XY_MIN[1], GRID_XY_MAX[1] + 0.1, CELL_SIZE):
        ax.axhline(y, color="#334155", linewidth=0.45, alpha=0.25)
    ax.add_patch(
        plt.Rectangle(tuple(GRID_XY_MIN), float(GRID_XY_MAX[0] - GRID_XY_MIN[0]), float(GRID_XY_MAX[1] - GRID_XY_MIN[1]),
                      fill=False, edgecolor="#ff8c00", linestyle="--", linewidth=1.6)
    )
    ax.set_xlim(GRID_XY_MIN[0] - 10, GRID_XY_MAX[0] + 10)
    ax.set_ylim(GRID_XY_MIN[1] - 10, GRID_XY_MAX[1] + 10)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.14)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title("C1 tx2000 grid-balanced train/test split")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--train-per-cell", type=int, default=8)
    args = parser.parse_args()

    source = args.source
    root = args.root
    tag = "k0200"
    root.mkdir(parents=True, exist_ok=True)

    tx_raw = np.load(source / "tx_positions.npy").astype(np.float32)
    rx_raw = np.load(source / "rx_position.npy").astype(np.float32)
    spectra = np.load(source / "spectra_phase_90x360.npy", mmap_mode="r")

    train_idx, test_idx, split_info = select_grid_balanced_train(tx_raw, args.seed, args.train_per_cell)
    tx_norm = (tx_raw - GRID_CENTER[None, :]) / GRID_SCALE
    rx_norm = (rx_raw - GRID_CENTER) / GRID_SCALE

    source_common = root / "data" / "source_common"
    spectrum_dir = source_common / "spectrum"
    save_spectra_pngs(spectra, spectrum_dir)
    np.savetxt(source_common / "tx_pos.csv", tx_norm, delimiter=",", header="x,y,z", comments="", fmt="%.8f")
    write_gateway(source_common / "gateway_info.yml", rx_raw, rx_norm)
    write_indices(root, train_idx, test_idx)

    pe_dir = root / "data" / "pe_gsrf" / tag
    wrf_dir = root / "data" / "wrf" / tag / "data_test200"
    for d in (pe_dir, wrf_dir):
        d.mkdir(parents=True, exist_ok=True)
        symlink_or_copy(source_common / "spectrum", d / "spectrum")
        symlink_or_copy(source_common / "tx_pos.csv", d / "tx_pos.csv")
        symlink_or_copy(source_common / "gateway_info.yml", d / "gateway_info.yml")

    symlink_or_copy(root / "splits" / tag / "train_index_zero_based.txt", pe_dir / "train_index.txt")
    symlink_or_copy(root / "splits" / tag / "test_index_zero_based.txt", pe_dir / "test_index.txt")
    symlink_or_copy(root / "splits" / tag / "train_index_one_based.txt", wrf_dir / "train_index.txt")
    symlink_or_copy(root / "splits" / tag / "test_index_one_based.txt", wrf_dir / "test_index.txt")

    save_train_map(root / "analysis" / "tx2000_grid_balanced_split.png", tx_raw, train_idx, test_idx, rx_raw)
    manifest = {
        "source": str(source),
        "root": str(root),
        "tag": tag,
        "num_samples": int(tx_raw.shape[0]),
        "train_count": int(train_idx.size),
        "test_count": int(test_idx.size),
        "split": split_info,
        "coordinate_preprocess": {
            "type": "norm100",
            "formula": "(xyz - grid_center_xyz_m) / 50.0",
            "grid_center_xyz_m": GRID_CENTER.tolist(),
            "grid_scale_m": float(GRID_SCALE),
            "tx_norm_min": tx_norm.min(axis=0).tolist(),
            "tx_norm_max": tx_norm.max(axis=0).tolist(),
            "rx_norm": rx_norm.tolist(),
        },
        "data_dirs": {
            "pe_gsrf": str(root / "data" / "pe_gsrf" / tag),
            "wrf": str(root / "data" / "wrf" / tag / "data_test200"),
        },
    }
    write_text(root / "manifest.json", json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

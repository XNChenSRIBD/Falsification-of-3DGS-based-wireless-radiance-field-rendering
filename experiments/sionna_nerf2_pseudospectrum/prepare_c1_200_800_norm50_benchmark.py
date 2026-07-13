from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import yaml


SOURCE = Path("/home/xnchen/projects/sionna_nerf2_pseudospectrum/outputs/c1_fixed_rx_tx1000_depth6_nodiff")
RAW_ROOT = Path("/home/xnchen/projects/sionna_c1_200_800_benchmark")
ROOT = Path("/home/xnchen/projects/sionna_c1_200_800_norm50_benchmark")
TAG = "k0200"
RX_QUAT_XYZW = [0.0, 0.0, 0.5, 0.8660254037844386]

# C1 50 m x 50 m Tx window from the generated metadata.
GRID_CENTER = np.array([-134.0, -206.0, 1.5], dtype=np.float32)
GRID_SCALE_M = 25.0


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def force_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst, target_is_directory=src.is_dir())


def export_png_spectra(spectra: np.ndarray, spectrum_dir: Path) -> None:
    ensure_dir(spectrum_dir)
    for i, spectrum in enumerate(spectra, start=1):
        path = spectrum_dir / f"{i:05d}.png"
        if path.exists():
            continue
        img = np.clip(np.rint(np.clip(spectrum, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        imageio.imwrite(path, img)


def load_or_create_raw_split(num_samples: int) -> tuple[np.ndarray, np.ndarray]:
    split_dir = RAW_ROOT / "splits" / TAG
    train_path = split_dir / "train_index_zero_based.txt"
    test_path = split_dir / "test_index_zero_based.txt"
    if train_path.exists() and test_path.exists():
        train_zero = np.loadtxt(train_path, dtype=np.int64)
        test_zero = np.loadtxt(test_path, dtype=np.int64)
        return np.atleast_1d(train_zero), np.atleast_1d(test_zero)
    raise FileNotFoundError(
        f"Expected existing split files under {split_dir}; run the raw 200/800 benchmark first."
    )


def write_indices(split_dir: Path, train_zero: np.ndarray, test_zero: np.ndarray) -> None:
    ensure_dir(split_dir)
    np.savetxt(split_dir / "train_index_zero_based.txt", np.sort(train_zero), fmt="%d")
    np.savetxt(split_dir / "test_index_zero_based.txt", np.sort(test_zero), fmt="%d")
    train_one = np.array([f"{i + 1:05d}" for i in np.sort(train_zero)])
    test_one = np.array([f"{i + 1:05d}" for i in np.sort(test_zero)])
    np.savetxt(split_dir / "train_index_one_based.txt", train_one, fmt="%s")
    np.savetxt(split_dir / "test_index_one_based.txt", test_one, fmt="%s")


def normalize_norm50(coords: np.ndarray) -> np.ndarray:
    return (coords.astype(np.float32) - GRID_CENTER[None, :]) / GRID_SCALE_M


def make_data_dirs(source_common: Path, split_dir: Path) -> dict[str, str]:
    pe_dir = ROOT / "data" / "pe_gsrf" / TAG
    wrf_dir = ROOT / "data" / "wrf" / TAG / "data_test200"
    ensure_dir(pe_dir)
    ensure_dir(wrf_dir)
    for data_dir in [pe_dir, wrf_dir]:
        force_symlink(source_common / "spectrum", data_dir / "spectrum")
        force_symlink(source_common / "tx_pos.csv", data_dir / "tx_pos.csv")
        force_symlink(source_common / "gateway_info.yml", data_dir / "gateway_info.yml")

    force_symlink(split_dir / "train_index_zero_based.txt", pe_dir / "train_index.txt")
    force_symlink(split_dir / "test_index_zero_based.txt", pe_dir / "test_index.txt")
    force_symlink(split_dir / "train_index_one_based.txt", wrf_dir / "train_index.txt")
    force_symlink(split_dir / "test_index_one_based.txt", wrf_dir / "test_index.txt")
    return {"pe_gsrf": str(pe_dir), "wrf": str(wrf_dir)}


def main() -> None:
    ensure_dir(ROOT)
    common = ensure_dir(ROOT / "data" / "source_common")
    spectra = np.load(SOURCE / "spectra_phase_90x360.npy").astype(np.float32)
    tx_raw = np.load(SOURCE / "tx_positions.npy").astype(np.float32)
    rx_raw = np.load(SOURCE / "rx_position.npy").astype(np.float32)
    if spectra.shape[0] != tx_raw.shape[0]:
        raise RuntimeError(f"Spectra/Tx mismatch: {spectra.shape[0]} vs {tx_raw.shape[0]}")

    tx_norm = normalize_norm50(tx_raw)
    rx_norm = ((rx_raw.astype(np.float32) - GRID_CENTER) / GRID_SCALE_M).astype(np.float32)
    train_zero, test_zero = load_or_create_raw_split(spectra.shape[0])

    pd.DataFrame(tx_norm, columns=["x", "y", "z"]).to_csv(
        common / "tx_pos.csv", index=False, float_format="%.8f"
    )
    with (common / "gateway_info.yml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "dataset_name": "sionna_munich_c1_norm50",
                "coordinate_preprocess": {
                    "type": "norm50",
                    "formula": "(xyz - grid_center_xyz_m) / 25.0",
                    "grid_center_xyz_m": [float(v) for v in GRID_CENTER.tolist()],
                    "grid_scale_m": GRID_SCALE_M,
                    "raw_rx_position_xyz_m": [float(v) for v in rx_raw.tolist()],
                },
                "gateway1": {
                    "position": [float(v) for v in rx_norm.tolist()],
                    "orientation": RX_QUAT_XYZW,
                },
            },
            f,
            sort_keys=False,
        )

    raw_spectrum_dir = RAW_ROOT / "data" / "source_common" / "spectrum"
    if raw_spectrum_dir.exists():
        if (common / "spectrum").exists() or (common / "spectrum").is_symlink():
            if (common / "spectrum").is_symlink():
                (common / "spectrum").unlink()
        if not (common / "spectrum").exists():
            os.symlink(raw_spectrum_dir, common / "spectrum", target_is_directory=True)
    else:
        export_png_spectra(spectra, common / "spectrum")

    split_dir = ROOT / "splits" / TAG
    write_indices(split_dir, train_zero, test_zero)
    data_dirs = make_data_dirs(common, split_dir)

    manifest = {
        "source": str(SOURCE),
        "raw_benchmark_root": str(RAW_ROOT),
        "root": str(ROOT),
        "tag": TAG,
        "num_samples": int(spectra.shape[0]),
        "train_count": int(train_zero.size),
        "test_count": int(test_zero.size),
        "split": "Reused raw C1 200/800 split to isolate coordinate preprocessing.",
        "coordinate_preprocess": {
            "type": "norm50",
            "formula": "(xyz - grid_center_xyz_m) / 25.0",
            "grid_center_xyz_m": [float(v) for v in GRID_CENTER.tolist()],
            "grid_scale_m": GRID_SCALE_M,
            "tx_norm_min": tx_norm.min(axis=0).tolist(),
            "tx_norm_max": tx_norm.max(axis=0).tolist(),
            "rx_norm": rx_norm.tolist(),
        },
        "data_dirs": data_dirs,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

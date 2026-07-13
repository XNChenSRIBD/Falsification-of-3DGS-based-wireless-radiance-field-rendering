from __future__ import annotations

import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import yaml


SOURCE = Path("/home/xnchen/projects/sionna_nerf2_pseudospectrum/outputs/c1_fixed_rx_tx1000_depth6_nodiff")
ROOT = Path("/home/xnchen/projects/sionna_c1_200_800_benchmark")
TAG = "k0200"
RX_QUAT_XYZW = [0.0, 0.0, 0.5, 0.8660254037844386]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def force_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst, target_is_directory=src.is_dir())


def farthest_point_sample(points: np.ndarray, count: int) -> np.ndarray:
    center = points.mean(axis=0)
    selected = np.empty(count, dtype=np.int64)
    first = int(np.argmin(np.linalg.norm(points - center[None, :], axis=1)))
    selected[0] = first
    selected_mask = np.zeros(points.shape[0], dtype=bool)
    selected_mask[first] = True
    min_d2 = np.sum((points - points[first]) ** 2, axis=1)
    min_d2[selected_mask] = -1.0
    for i in range(1, count):
        idx = int(np.argmax(min_d2))
        selected[i] = idx
        selected_mask[idx] = True
        dist2 = np.sum((points - points[idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, dist2)
        min_d2[selected_mask] = -1.0
    return selected


def normalize(coords: np.ndarray) -> np.ndarray:
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    return (coords - lo) / np.maximum(hi - lo, 1e-8)


def export_png_spectra(spectra: np.ndarray, spectrum_dir: Path) -> None:
    ensure_dir(spectrum_dir)
    for i, spectrum in enumerate(spectra, start=1):
        path = spectrum_dir / f"{i:05d}.png"
        if path.exists():
            continue
        img = np.clip(np.rint(np.clip(spectrum, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        imageio.imwrite(path, img)


def write_indices(split_dir: Path, train_zero: np.ndarray, test_zero: np.ndarray) -> None:
    ensure_dir(split_dir)
    np.savetxt(split_dir / "train_index_zero_based.txt", np.sort(train_zero), fmt="%d")
    np.savetxt(split_dir / "test_index_zero_based.txt", np.sort(test_zero), fmt="%d")
    train_one = np.array([f"{i + 1:05d}" for i in np.sort(train_zero)])
    test_one = np.array([f"{i + 1:05d}" for i in np.sort(test_zero)])
    np.savetxt(split_dir / "train_index_one_based.txt", train_one, fmt="%s")
    np.savetxt(split_dir / "test_index_one_based.txt", test_one, fmt="%s")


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
    tx = np.load(SOURCE / "tx_positions.npy").astype(np.float32)
    rx = np.load(SOURCE / "rx_position.npy").astype(np.float32)

    if spectra.shape[0] != 1000:
        raise RuntimeError(f"Expected 1000 spectra, got {spectra.shape}")
    tx_norm = normalize(tx)
    train_zero = farthest_point_sample(tx_norm, 200)
    train_set = set(train_zero.tolist())
    test_zero = np.array([i for i in range(tx.shape[0]) if i not in train_set], dtype=np.int64)

    pd.DataFrame(tx, columns=["x", "y", "z"]).to_csv(common / "tx_pos.csv", index=False, float_format="%.8f")
    with (common / "gateway_info.yml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "dataset_name": "sionna_munich_c1",
                "gateway1": {
                    "position": [float(v) for v in rx.tolist()],
                    "orientation": RX_QUAT_XYZW,
                },
            },
            f,
            sort_keys=False,
        )
    export_png_spectra(spectra, common / "spectrum")

    split_dir = ROOT / "splits" / TAG
    write_indices(split_dir, train_zero, test_zero)
    data_dirs = make_data_dirs(common, split_dir)

    manifest = {
        "source": str(SOURCE),
        "root": str(ROOT),
        "tag": TAG,
        "num_samples": int(spectra.shape[0]),
        "train_count": int(train_zero.size),
        "test_count": int(test_zero.size),
        "split": "FPS over normalized Tx coordinates; test is complement",
        "spectra_png": "uint8 quantized from generated float32 [0,1] pseudospectra",
        "rx_position": [float(v) for v in rx.tolist()],
        "rx_orientation_quat_xyzw": RX_QUAT_XYZW,
        "tx_bbox_min": tx.min(axis=0).tolist(),
        "tx_bbox_max": tx.max(axis=0).tolist(),
        "data_dirs": data_dirs,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

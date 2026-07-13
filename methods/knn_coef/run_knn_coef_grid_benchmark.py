from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity


def load_indices(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.int64)


def pairwise_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def psnr_from_mse(mse: np.ndarray) -> np.ndarray:
    return -10.0 * np.log10(np.maximum(mse, 1e-12))


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def loo_score(
    spectra_flat: np.ndarray,
    coords: np.ndarray,
    rank: int,
    k: int,
) -> tuple[float, float]:
    mean = spectra_flat.mean(axis=0, keepdims=True)
    centered = spectra_flat - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank]
    coeff = centered @ basis.T
    dist = pairwise_dist(coords, coords)
    np.fill_diagonal(dist, np.inf)
    nbr = np.argpartition(dist, kth=min(k, dist.shape[1] - 1), axis=1)[:, :k]
    rows = np.arange(coords.shape[0])[:, None]
    d = dist[rows, nbr]
    weights = 1.0 / np.maximum(d, 1e-8)
    weights = weights / weights.sum(axis=1, keepdims=True)
    coeff_pred = np.sum(coeff[nbr] * weights[..., None], axis=1)
    pred = np.clip(mean + coeff_pred @ basis, 0.0, 1.0)
    mse = np.mean((pred - spectra_flat) ** 2, axis=1)
    return float(np.mean(mse)), float(np.median(mse))


def fit_basis(spectra_flat: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = spectra_flat.mean(axis=0, keepdims=True)
    centered = spectra_flat - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank]
    coeff = centered @ basis.T
    return mean, basis, coeff


def predict_chunks(
    mean: np.ndarray,
    basis: np.ndarray,
    train_coeff: np.ndarray,
    train_coords: np.ndarray,
    test_coords: np.ndarray,
    k: int,
    chunk_size: int,
) -> tuple[np.ndarray, float]:
    preds = []
    start = time.perf_counter()
    for start_i in range(0, test_coords.shape[0], chunk_size):
        coords = test_coords[start_i:start_i + chunk_size]
        dist = pairwise_dist(coords, train_coords)
        nbr = np.argpartition(dist, kth=min(k - 1, dist.shape[1] - 1), axis=1)[:, :k]
        rows = np.arange(coords.shape[0])[:, None]
        d = dist[rows, nbr]
        weights = 1.0 / np.maximum(d, 1e-8)
        weights = weights / weights.sum(axis=1, keepdims=True)
        coeff = np.sum(train_coeff[nbr] * weights[..., None], axis=1)
        pred = np.clip(mean + coeff @ basis, 0.0, 1.0).astype(np.float32)
        preds.append(pred)
    elapsed = time.perf_counter() - start
    return np.concatenate(preds, axis=0), elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rank-candidates", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--k-candidates", type=int, nargs="+", default=[1, 3, 5, 8, 16, 32])
    parser.add_argument("--chunk-size", type=int, default=128)
    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    spectra = np.load(args.dataset_root / "spectra_phase_90x360.npy", mmap_mode="r")
    tx_raw = np.load(args.dataset_root / "tx_positions.npy").astype(np.float32)
    tx_norm = (tx_raw - np.asarray([-134.0, -206.0, 1.5], dtype=np.float32)[None, :]) / 50.0
    train_idx = load_indices(args.benchmark_root / "splits" / "k0200" / "train_index_zero_based.txt")
    test_idx = load_indices(args.benchmark_root / "splits" / "k0200" / "test_index_zero_based.txt")

    train_flat = np.asarray(spectra[train_idx], dtype=np.float32).reshape(train_idx.size, -1)
    test = np.asarray(spectra[test_idx], dtype=np.float32)
    test_flat = test.reshape(test_idx.size, -1)
    train_coords = tx_norm[train_idx]
    test_coords = tx_norm[test_idx]

    grid = []
    for rank in args.rank_candidates:
        if rank > train_idx.size:
            continue
        for k in args.k_candidates:
            if k >= train_idx.size:
                continue
            loo_mean, loo_p50 = loo_score(train_flat, train_coords, rank, k)
            grid.append({"rank": rank, "k": k, "loo_mse_mean": loo_mean, "loo_mse_p50": loo_p50})
            print(json.dumps(grid[-1]), flush=True)
    grid.sort(key=lambda row: (row["loo_mse_mean"], row["loo_mse_p50"], row["rank"], row["k"]))
    best = grid[0]

    mean, basis, train_coeff = fit_basis(train_flat, int(best["rank"]))
    pred_flat, elapsed = predict_chunks(mean, basis, train_coeff, train_coords, test_coords, int(best["k"]), args.chunk_size)
    pred = pred_flat.reshape(test.shape)

    mse = np.mean((pred_flat - test_flat) ** 2, axis=1)
    psnr = psnr_from_mse(mse)
    ssim = np.asarray([
        structural_similarity(pred[i], test[i], data_range=1.0)
        for i in range(test_idx.size)
    ], dtype=np.float64)

    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["test_position", "source_index", "mse", "psnr", "ssim"])
        writer.writeheader()
        for i, src_idx in enumerate(test_idx):
            writer.writerow({
                "test_position": i,
                "source_index": int(src_idx),
                "mse": float(mse[i]),
                "psnr": float(psnr[i]),
                "ssim": float(ssim[i]),
            })

    np.save(out / "predictions.npy", pred.astype(np.float32))
    summary = {
        "metric_definition": "GSRF-style per-spectrum MSE, PSNR and skimage SSIM with data_range=1.0.",
        "method": "kNN-coef",
        "train_count": int(train_idx.size),
        "test_count": int(test_idx.size),
        "rank": int(best["rank"]),
        "k": int(best["k"]),
        "hparam_selection": "leave-one-out MSE over the 200 grid-balanced training samples",
        "loo_best": best,
        "loo_grid": grid,
        "num_test_samples": int(test_idx.size),
        "MSE_mean": float(np.mean(mse)),
        "MSE_p50": float(np.median(mse)),
        "MSE_p95": float(np.percentile(mse, 95)),
        "PSNR_mean": float(np.mean(psnr)),
        "PSNR_p50": float(np.median(psnr)),
        "PSNR_p95": float(np.percentile(psnr, 95)),
        "SSIM_mean": float(np.mean(ssim)),
        "SSIM_p50": float(np.median(ssim)),
        "SSIM_p95": float(np.percentile(ssim, 95)),
        "inference_time_ms_per_tx_mean": float(elapsed / test_idx.size * 1000.0),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

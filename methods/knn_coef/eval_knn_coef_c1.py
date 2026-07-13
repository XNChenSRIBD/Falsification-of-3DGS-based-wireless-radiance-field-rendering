from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_png_spectra(spectrum_dir: Path, count: int) -> np.ndarray:
    arr = np.empty((count, 90, 360), dtype=np.float32)
    for i in range(count):
        arr[i] = imageio.imread(spectrum_dir / f"{i + 1:05d}.png").astype(np.float32) / 255.0
    return arr


def normalize_by_train(train_xyz: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    lo = train_xyz.min(axis=0)
    hi = train_xyz.max(axis=0)
    return (xyz - lo[None, :]) / np.maximum(hi - lo, 1e-8)[None, :]


def pairwise_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    d2 = np.maximum(aa + bb - 2.0 * a @ b.T, 0.0)
    return np.sqrt(d2)


def fit_basis(train_flat: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train_flat.mean(axis=0)
    centered = train_flat - mean[None, :]
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    basis = vh[:rank].astype(np.float32)
    coeff = centered @ basis.T
    return mean.astype(np.float32), basis, coeff.astype(np.float32)


def predict_coeff_knn(
    query_xyz: np.ndarray,
    train_xyz: np.ndarray,
    train_coeff: np.ndarray,
    k: int,
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    d = pairwise_dist(query_xyz, train_xyz)
    if exclude_self and query_xyz.shape[0] == train_xyz.shape[0] and np.allclose(query_xyz, train_xyz):
        np.fill_diagonal(d, np.inf)
    nn = np.argpartition(d, kth=min(k, train_xyz.shape[0] - 1), axis=1)[:, :k]
    row = np.arange(query_xyz.shape[0])[:, None]
    nn_d = d[row, nn]
    w = 1.0 / np.maximum(nn_d, 1e-8)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    pred_coeff = np.sum(train_coeff[nn] * w[:, :, None], axis=1)
    return pred_coeff.astype(np.float32), nn


def mse_batch(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.mean((pred - gt) ** 2, axis=1)


def choose_hparams(train_xyz_norm: np.ndarray, train_flat: np.ndarray) -> dict:
    rank_grid = [8, 16, 32, 64, 96, 128, 160, 199]
    rank_grid = [r for r in rank_grid if r < train_flat.shape[0]]
    k_grid = [1, 3, 5, 8, 12, 16, 24]
    best = None
    rows = []
    for rank in rank_grid:
        mean, basis, coeff = fit_basis(train_flat, rank)
        for k in k_grid:
            k_eff = min(k, train_flat.shape[0] - 1)
            pred_coeff, _ = predict_coeff_knn(train_xyz_norm, train_xyz_norm, coeff, k_eff, exclude_self=True)
            pred_flat = mean[None, :] + pred_coeff @ basis
            mse = mse_batch(pred_flat, train_flat)
            row = {
                "rank": int(rank),
                "k": int(k_eff),
                "loo_mse_mean": float(mse.mean()),
                "loo_mse_p50": float(np.median(mse)),
            }
            rows.append(row)
            key = (row["loo_mse_mean"], row["loo_mse_p50"])
            if best is None or key < best[0]:
                best = (key, row)
    return {"best": best[1], "grid": rows}


def eval_metrics(pred: np.ndarray, gt: np.ndarray, indices: np.ndarray, timing_ms: float) -> tuple[list[dict], dict]:
    rows = []
    for local_i, idx in enumerate(indices):
        p = pred[local_i]
        g = gt[local_i]
        mse = float(np.mean((p - g) ** 2))
        rows.append(
            {
                "index": int(idx),
                "mse": mse,
                "psnr_db": float(peak_signal_noise_ratio(g, p, data_range=1.0)),
                "ssim": float(structural_similarity(g, p, data_range=1.0)),
                "l1": float(np.mean(np.abs(p - g))),
                "time_ms": float(timing_ms),
            }
        )
    summary = {
        "metric_definition": "GSRF-style per-spectrum MSE, PSNR and skimage SSIM with data_range=1.0.",
        "num_test_samples": int(len(rows)),
        "MSE_mean": float(np.mean([r["mse"] for r in rows])),
        "MSE_p50": float(np.median([r["mse"] for r in rows])),
        "MSE_p95": float(np.percentile([r["mse"] for r in rows], 95)),
        "PSNR_mean": float(np.mean([r["psnr_db"] for r in rows])),
        "PSNR_p50": float(np.median([r["psnr_db"] for r in rows])),
        "PSNR_p95": float(np.percentile([r["psnr_db"] for r in rows], 95)),
        "SSIM_mean": float(np.mean([r["ssim"] for r in rows])),
        "SSIM_p50": float(np.median([r["ssim"] for r in rows])),
        "SSIM_p95": float(np.percentile([r["ssim"] for r in rows], 95)),
        "inference_time_ms_per_tx_mean": float(timing_ms),
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--tag", default="k0200")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    root = args.benchmark_root.resolve()
    data_dir = root / "data" / "source_common"
    out_dir = args.output_dir or root / "results" / "knn_coef" / args.tag / "eval_gsrf_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    tx = np.loadtxt(data_dir / "tx_pos.csv", delimiter=",", skiprows=1).astype(np.float32)
    spectra = load_png_spectra(data_dir / "spectrum", tx.shape[0])
    train_idx = np.loadtxt(root / "splits" / args.tag / "train_index_zero_based.txt", dtype=np.int64).reshape(-1)
    test_idx = np.loadtxt(root / "splits" / args.tag / "test_index_zero_based.txt", dtype=np.int64).reshape(-1)

    train_xyz = tx[train_idx]
    test_xyz = tx[test_idx]
    train_norm = normalize_by_train(train_xyz, train_xyz)
    test_norm = normalize_by_train(train_xyz, test_xyz)
    train_flat = spectra[train_idx].reshape(train_idx.size, -1)
    test_flat = spectra[test_idx].reshape(test_idx.size, -1)

    hparams = choose_hparams(train_norm, train_flat)
    rank = int(hparams["best"]["rank"])
    k = int(hparams["best"]["k"])
    mean, basis, coeff = fit_basis(train_flat, rank)

    # Measure only coefficient interpolation + low-rank reconstruction.
    warm, _ = predict_coeff_knn(test_norm[:16], train_norm, coeff, k)
    _ = mean[None, :] + warm @ basis
    start = time.perf_counter()
    pred_coeff, nn = predict_coeff_knn(test_norm, train_norm, coeff, k)
    pred_flat = mean[None, :] + pred_coeff @ basis
    elapsed = time.perf_counter() - start
    timing_ms = elapsed / float(test_idx.size) * 1000.0
    pred = pred_flat.reshape(test_idx.size, 90, 360).astype(np.float32)

    rows, summary = eval_metrics(pred, spectra[test_idx], test_idx, timing_ms)
    summary.update(
        {
            "method": "kNN-coef",
            "train_count": int(train_idx.size),
            "test_count": int(test_idx.size),
            "rank": rank,
            "k": k,
            "hparam_selection": "leave-one-out MSE over the 200 training samples",
            "loo_best": hparams["best"],
        }
    )
    write_csv(out_dir / "gsrf_style_metrics.csv", rows)
    (out_dir / "gsrf_style_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "knn_hparam_grid.json").write_text(json.dumps(hparams, indent=2), encoding="utf-8")
    np.save(out_dir / "pred_test.npy", pred)
    np.save(out_dir / "test_indices.npy", test_idx)
    np.save(out_dir / "nearest_train_indices.npy", train_idx[nn])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

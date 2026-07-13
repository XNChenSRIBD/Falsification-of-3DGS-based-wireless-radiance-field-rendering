from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity as ssim


RANKS = [8, 16, 32, 49, 64, 128, 256]
FREQS_PER_M = [1.0, 2.0, 4.0, 8.0, 16.0]
LAMBDA_M = 0.328
HALF_LAMBDA_M = LAMBDA_M / 2.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def numeric_stem(path: Path) -> int:
    try:
        return int(path.stem)
    except ValueError:
        return math.inf


def read_image(path: Path) -> np.ndarray:
    try:
        import imageio.v2 as imageio

        image = imageio.imread(path).astype(np.float32)
    except Exception:
        from PIL import Image

        image = np.asarray(Image.open(path)).astype(np.float32)
    if image.ndim == 3:
        image = image[..., :3].mean(axis=-1)
    if image.max() > 1.5:
        image = image / 255.0
    return image.astype(np.float32)


def stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(values.min()),
        "p05": float(np.percentile(values, 5)),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
    }


@dataclass
class DatasetInfo:
    coords: np.ndarray
    files: list[Path]
    shape: tuple[int, int]
    matrix_path: Path
    meta: dict[str, Any]


def load_tx_positions(path: Path) -> np.ndarray:
    raw = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
    return np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)


def prepare_dataset(data_dir: Path, out_dir: Path, rebuild_matrix: bool = False) -> DatasetInfo:
    cache_dir = ensure_dir(out_dir / "cache")
    tx_path = data_dir / "tx_pos.csv"
    spectrum_dir = data_dir / "spectrum"
    if not tx_path.exists() or not spectrum_dir.exists():
        raise FileNotFoundError(f"Expected tx_pos.csv and spectrum/ under {data_dir}")
    coords = load_tx_positions(tx_path)
    files = sorted(spectrum_dir.glob("*.png"), key=numeric_stem)
    if len(files) != len(coords):
        raise ValueError(f"PNG count {len(files)} does not match tx rows {len(coords)}")

    first = read_image(files[0])
    h, w = int(first.shape[0]), int(first.shape[1])
    n = len(files)
    p = h * w
    matrix_path = cache_dir / f"S_all_float64_{n}x{p}.dat"
    meta_path = cache_dir / "dataset_meta.json"
    need_build = rebuild_matrix or not matrix_path.exists()
    if need_build:
        print(f"Building memmap matrix: {matrix_path}", flush=True)
        mm = np.memmap(matrix_path, dtype="float64", mode="w+", shape=(n, p))
        t0 = time.perf_counter()
        for i, path in enumerate(files):
            mm[i] = read_image(path).reshape(-1).astype(np.float64)
            if (i + 1) % 500 == 0 or i + 1 == n:
                print(f"  loaded {i + 1}/{n} spectra in {time.perf_counter() - t0:.1f}s", flush=True)
        mm.flush()
        del mm

    s_all = np.memmap(matrix_path, dtype="float64", mode="r", shape=(n, p))
    sample_max = np.asarray(s_all.max(axis=1)).astype(np.float64)
    sample_min = np.asarray(s_all.min(axis=1)).astype(np.float64)
    sample_sum = np.asarray(s_all.sum(axis=1)).astype(np.float64)
    meta = {
        "data_dir": str(data_dir),
        "format": "tx_pos.csv + spectrum/*.png sorted by numeric filename",
        "num_samples": n,
        "spectrum_shape_loaded": [h, w],
        "flattened_pixels": p,
        "dtype_for_svd": "float64",
        "value_range": [float(s_all.min()), float(s_all.max())],
        "mean": float(s_all.mean()),
        "std": float(s_all.std()),
        "per_sample_min": stats(sample_min),
        "per_sample_max": stats(sample_max),
        "per_sample_sum": stats(sample_sum),
        "likely_per_sample_max_normalized": bool(np.percentile(sample_max, 50) >= 0.999 and sample_max.max() <= 1.000001),
        "likely_db_or_log_scale": bool(s_all.min() < 0.0 or s_all.max() > 20.0),
        "first_file": files[0].name,
        "last_file": files[-1].name,
    }
    save_json(meta_path, meta)
    return DatasetInfo(coords=coords, files=files, shape=(h, w), matrix_path=matrix_path, meta=meta)


def open_matrix(info: DatasetInfo) -> np.memmap:
    n = info.meta["num_samples"]
    p = info.meta["flattened_pixels"]
    return np.memmap(info.matrix_path, dtype="float64", mode="r", shape=(n, p))


def gram_singular_values(matrix: np.ndarray) -> np.ndarray:
    gram = matrix @ matrix.T
    eigvals = np.linalg.eigvalsh(gram)
    singular = np.sqrt(np.clip(eigvals, 0.0, None))[::-1]
    return singular


def train_svd_basis(matrix: np.ndarray, max_rank: int) -> tuple[np.ndarray, np.ndarray]:
    gram = matrix @ matrix.T
    eigvals, u = np.linalg.eigh(gram)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    u = u[:, order]
    singular = np.sqrt(np.clip(eigvals, 0.0, None))
    valid = singular[:max_rank] > 1.0e-12
    if not np.all(valid):
        raise RuntimeError("Not enough non-zero singular values for requested max_rank")
    basis = matrix.T @ (u[:, :max_rank] / singular[:max_rank][None, :])
    q, _ = np.linalg.qr(basis)
    return singular, q[:, :max_rank]


def energy_curve(singular: np.ndarray) -> np.ndarray:
    sq = singular.astype(np.float64) ** 2
    return np.cumsum(sq) / float(sq.sum())


def plot_stage0(singular: np.ndarray, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=180)
    k = np.arange(1, min(300, len(singular)) + 1)
    ax.plot(k, singular[: len(k)], linewidth=1.8)
    ax.set_yscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel("singular value")
    ax.set_title("Singular value spectrum, first 300")
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "stage0_singular_values_first300.png", bbox_inches="tight")
    fig.savefig(out_dir / "stage0_singular_values_first300.pdf", bbox_inches="tight")
    plt.close(fig)

    e = energy_curve(singular)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=180)
    k_full = np.arange(1, len(e) + 1)
    ax.plot(k_full, e, linewidth=1.8)
    for kk in [49, 64, 256]:
        if kk <= len(e):
            ax.axvline(kk, color="gray", linestyle="--", linewidth=1.0)
            ax.text(kk, min(0.995, e[kk - 1]), f" k={kk}", rotation=90, va="bottom", fontsize=8)
    ax.set_xlim(1, min(600, len(e)))
    ax.set_ylim(0.88, 1.0005)
    ax.set_xlabel("k")
    ax.set_ylabel("E(k) = sum(s[:k]^2) / sum(s^2)")
    ax.set_title("Cumulative squared singular energy")
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "stage0_energy_curve.png", bbox_inches="tight")
    fig.savefig(out_dir / "stage0_energy_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def run_part_a(info: DatasetInfo, out_dir: Path, rebuild: bool = False) -> dict[str, Any]:
    out = ensure_dir(out_dir / "stage0")
    sv_path = out / "singular_values_all.npy"
    metrics_path = out / "stage0_metrics.json"
    if sv_path.exists() and metrics_path.exists() and not rebuild:
        return json.load(open(metrics_path, "r", encoding="utf-8"))

    s_all = open_matrix(info)
    print("Part A: exact Gram SVD on all samples", flush=True)
    t0 = time.perf_counter()
    singular = gram_singular_values(np.asarray(s_all))
    elapsed = time.perf_counter() - t0
    np.save(sv_path, singular)
    e = energy_curve(singular)
    ratio = lambda idx_1based: float(singular[idx_1based - 1] / singular[0])
    one_minus = lambda k: float(1.0 - e[k - 1])
    if ratio(50) <= 1.0e-6:
        branch = "exact_rank_49_coarray"
    elif e[63] >= 0.998:
        branch = "effective_dimension_49_to_64_with_slow_tail"
    else:
        branch = "label_pipeline_deviates_from_pure_bartlett_low_rank"
    metrics = {
        "elapsed_s": elapsed,
        "num_singular_values": int(len(singular)),
        "sigma50_over_sigma1": ratio(50),
        "sigma65_over_sigma1": ratio(65),
        "sigma257_over_sigma1": ratio(257),
        "E49": float(e[48]),
        "E64": float(e[63]),
        "E256": float(e[255]),
        "one_minus_E49": one_minus(49),
        "one_minus_E64": one_minus(64),
        "one_minus_E256": one_minus(256),
        "decision_branch": branch,
        "notes": "Raw stored PNG values are used. No log-to-linear conversion was applied because values are in [0,1] and not dB-like.",
    }
    save_json(metrics_path, metrics)
    plot_stage0(singular, out)
    return metrics


def run_part_b(info: DatasetInfo, out_dir: Path) -> dict[str, Any]:
    out = ensure_dir(out_dir / "geometry")
    metrics_path = out / "geometry_metrics.json"
    if metrics_path.exists():
        return json.load(open(metrics_path, "r", encoding="utf-8"))

    coords = info.coords
    tree = cKDTree(coords)
    distances, neighbors = tree.query(coords, k=2)
    nn = distances[:, 1]
    centered = coords - coords.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(len(coords) - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    explained = eigvals / eigvals.sum()
    participation = float((eigvals.sum() ** 2) / np.square(eigvals).sum())

    k_local = min(21, len(coords))
    _, idx = tree.query(coords, k=k_local)
    local_pr = []
    local_top2 = []
    for ids in idx[:, 1:]:
        local = coords[ids] - coords[ids].mean(axis=0, keepdims=True)
        vals = np.linalg.eigvalsh(local.T @ local / max(len(ids) - 1, 1))[::-1]
        vals = np.maximum(vals, 0.0)
        if vals.sum() <= 0:
            continue
        local_pr.append((vals.sum() ** 2) / np.square(vals).sum())
        local_top2.append(vals[:2].sum() / vals.sum())

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=180)
    ax.hist(nn, bins=50, color="#5b8fd9", alpha=0.82)
    ax.axvline(HALF_LAMBDA_M, color="#d62728", linestyle="--", linewidth=2.0, label="lambda/2 = 0.164 m")
    ax.set_xlabel("nearest-neighbor distance (m)")
    ax.set_ylabel("count")
    ax.set_title("Tx sampling nearest-neighbor distance")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "nn_distance_histogram.png", bbox_inches="tight")
    fig.savefig(out / "nn_distance_histogram.pdf", bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "lambda_m": LAMBDA_M,
        "lambda_over_2_m": HALF_LAMBDA_M,
        "nearest_neighbor_distance_m": stats(nn),
        "fraction_nn_below_lambda_over_2": float(np.mean(nn <= HALF_LAMBDA_M)),
        "bbox_min": coords.min(axis=0).tolist(),
        "bbox_max": coords.max(axis=0).tolist(),
        "bbox_size_m": (coords.max(axis=0) - coords.min(axis=0)).tolist(),
        "global_pca_eigenvalues": eigvals.tolist(),
        "global_pca_explained_ratio": explained.tolist(),
        "global_pca_participation_dimension": participation,
        "local_pca_k": int(k_local - 1),
        "local_pca_participation_dimension": stats(np.asarray(local_pr)),
        "local_pca_top2_explained": stats(np.asarray(local_top2)),
    }
    save_json(metrics_path, metrics)
    return metrics


def make_splits(coords: np.ndarray, seed: int) -> dict[str, dict[str, np.ndarray]]:
    n = len(coords)
    n_test = int(round(0.2 * n))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    random_test = np.sort(perm[:n_test])
    random_train = np.sort(perm[n_test:])

    order_x = np.argsort(coords[:, 0])
    block_test = np.sort(order_x[-n_test:])
    mask = np.ones(n, dtype=bool)
    mask[block_test] = False
    block_train = np.where(mask)[0]
    return {
        "random80_20_seed0": {"train": random_train, "test": random_test},
        "spatial_block_high_x20": {"train": block_train, "test": block_test},
    }


def projection_mse_from_basis(matrix: np.ndarray, basis: np.ndarray) -> np.ndarray:
    coeff = matrix @ basis
    norm2 = np.sum(np.square(matrix), axis=1)
    captured = np.sum(np.square(coeff), axis=1)
    residual = np.maximum(norm2 - captured, 0.0)
    return residual / matrix.shape[1]


def run_part_c(info: DatasetInfo, out_dir: Path, seed: int) -> dict[str, Any]:
    out = ensure_dir(out_dir / "floor")
    metrics_path = out / "floor_metrics.json"
    if metrics_path.exists():
        return json.load(open(metrics_path, "r", encoding="utf-8"))

    s_all = open_matrix(info)
    splits = make_splits(info.coords, seed)
    all_metrics: dict[str, Any] = {}
    for split_name, split in splits.items():
        print(f"Part C: train-only SVD floor for {split_name}", flush=True)
        split_dir = ensure_dir(out / split_name)
        train = split["train"]
        test = split["test"]
        train_matrix = np.asarray(s_all[train], dtype=np.float64)
        t0 = time.perf_counter()
        singular, basis256 = train_svd_basis(train_matrix, max(RANKS))
        elapsed = time.perf_counter() - t0
        np.save(split_dir / "train_singular_values.npy", singular)
        np.save(split_dir / "basis_rank256.npy", basis256)
        np.save(split_dir / "train_indices.npy", train)
        np.save(split_dir / "test_indices.npy", test)
        test_matrix = np.asarray(s_all[test], dtype=np.float64)
        split_metrics = {
            "train_count": int(len(train)),
            "test_count": int(len(test)),
            "svd_elapsed_s": elapsed,
            "ranks": {},
        }
        rows = []
        for r in RANKS:
            mse_samples = projection_mse_from_basis(test_matrix, basis256[:, :r])
            item = {
                "mse_mean": float(mse_samples.mean()),
                "mse_median": float(np.median(mse_samples)),
                "mse_p95": float(np.percentile(mse_samples, 95)),
            }
            split_metrics["ranks"][str(r)] = item
            rows.append([r, item["mse_mean"], item["mse_median"], item["mse_p95"]])
        with open(split_dir / "floor_curve.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["rank", "mse_mean", "mse_median", "mse_p95"])
            writer.writerows(rows)
        all_metrics[split_name] = split_metrics

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=180)
    for split_name, split_metrics in all_metrics.items():
        y = [split_metrics["ranks"][str(r)]["mse_mean"] for r in RANKS]
        ax.plot(RANKS, y, marker="o", linewidth=2.0, label=split_name)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("rank r")
    ax.set_ylabel("test projection floor MSE")
    ax.set_title("Rank-r linear subspace MSE floor")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "rank_floor_curves.png", bbox_inches="tight")
    fig.savefig(out / "rank_floor_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    save_json(metrics_path, all_metrics)
    return all_metrics


class FourierMLP(nn.Module):
    def __init__(
        self,
        coord_mean: np.ndarray,
        coord_std: np.ndarray,
        out_dim: int,
        hidden_dim: int = 256,
        num_hidden: int = 4,
        freqs: list[float] | None = None,
    ) -> None:
        super().__init__()
        freqs = FREQS_PER_M if freqs is None else freqs
        self.register_buffer("coord_mean", torch.tensor(coord_mean, dtype=torch.float32))
        self.register_buffer("coord_std", torch.tensor(coord_std, dtype=torch.float32))
        self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))
        in_dim = 3 + 2 * len(freqs) * 3
        layers: list[nn.Module] = []
        last = in_dim
        for _ in range(num_hidden):
            layers.append(nn.Linear(last, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            last = hidden_dim
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.coord_mean) / torch.clamp(self.coord_std, min=1.0e-6)
        phase = 2.0 * math.pi * x[..., None, :] * self.freqs[None, :, None]
        ff = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-2).flatten(start_dim=1)
        return torch.cat([x_norm, ff], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.encode(x))


def coeffs_from_basis(matrix: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (matrix @ basis).astype(np.float32)


def train_tier0_model(
    coords: np.ndarray,
    coeffs: np.ndarray,
    train_indices_local: np.ndarray,
    val_indices_local: np.ndarray,
    out_dim: int,
    pixel_count: int,
    out_path: Path,
    seed: int,
    max_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(seed)
    coord_mean = coords[train_indices_local].mean(axis=0)
    coord_std = coords[train_indices_local].std(axis=0) + 1.0e-6
    model = FourierMLP(coord_mean, coord_std, out_dim=out_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=1.0e-5)
    scale = math.sqrt(pixel_count)

    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    coeffs_t = torch.tensor(coeffs / scale, dtype=torch.float32, device=device)
    train_ids_t = torch.tensor(train_indices_local, dtype=torch.long, device=device)
    val_ids_t = torch.tensor(val_indices_local, dtype=torch.long, device=device)

    batch_size = 256
    eval_interval = 200
    patience = 1600
    best_val = float("inf")
    best_step = 0
    best_state = None
    history = []
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        model.train()
        batch_pos = torch.randint(0, len(train_ids_t), (batch_size,), device=device)
        ids = train_ids_t[batch_pos]
        pred = model(coords_t[ids])
        loss = F.mse_loss(pred, coeffs_t[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        if step % eval_interval == 0 or step == 1:
            model.eval()
            vals = []
            with torch.no_grad():
                for start in range(0, len(val_ids_t), 512):
                    ids_val = val_ids_t[start : start + 512]
                    val_pred = model(coords_t[ids_val])
                    val_loss = F.mse_loss(val_pred, coeffs_t[ids_val]).item()
                    vals.append(val_loss)
            val = float(np.mean(vals))
            history.append({"step": step, "train_loss": float(loss.item()), "val_coeff_mse_scaled": val})
            if val < best_val:
                best_val = val
                best_step = step
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"model": best_state, "step": step, "best_val": best_val}, out_path)
            if step - best_step >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    result = {
        "best_step": int(best_step),
        "best_val_coeff_mse_scaled": float(best_val),
        "steps_run": int(history[-1]["step"] if history else 0),
        "elapsed_s": float(time.perf_counter() - t0),
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "coord_mean": coord_mean.tolist(),
        "coord_std": coord_std.tolist(),
        "target_scale_sqrt_pixels": scale,
    }
    return result


def predict_coeffs(
    model_path: Path,
    coords_all: np.ndarray,
    out_dim: int,
    ids_global: np.ndarray,
    train_coord_mean: np.ndarray,
    train_coord_std: np.ndarray,
    pixel_count: int,
    device: torch.device,
) -> np.ndarray:
    model = FourierMLP(train_coord_mean, train_coord_std, out_dim=out_dim).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    coords_t = torch.tensor(coords_all[ids_global], dtype=torch.float32, device=device)
    scale = math.sqrt(pixel_count)
    outs = []
    with torch.no_grad():
        for start in range(0, len(ids_global), 512):
            out = model(coords_t[start : start + 512]).detach().cpu().numpy() * scale
            outs.append(out)
    return np.concatenate(outs, axis=0).astype(np.float64)


def image_metrics_from_arrays(gt: np.ndarray, pred: np.ndarray, shape: tuple[int, int]) -> dict[str, float]:
    mse_vals = np.mean((gt - pred) ** 2, axis=1)
    psnr_vals = 10.0 * np.log10(1.0 / np.maximum(mse_vals, 1.0e-12))
    ssim_vals = []
    h, w = shape
    for i in range(len(gt)):
        ssim_vals.append(float(ssim(gt[i].reshape(h, w), pred[i].reshape(h, w), data_range=1.0)))
    ssim_vals_np = np.asarray(ssim_vals)
    return {
        "mse": float(mse_vals.mean()),
        "mse_median": float(np.median(mse_vals)),
        "psnr": float(psnr_vals.mean()),
        "ssim": float(ssim_vals_np.mean()),
    }


def evaluate_coeff_prediction(
    s_test: np.ndarray,
    basis: np.ndarray,
    coeff_true: np.ndarray,
    coeff_pred: np.ndarray,
    shape: tuple[int, int],
) -> dict[str, float]:
    preds = coeff_pred @ basis.T
    return image_metrics_from_arrays(s_test, preds, shape)


def unit_test_coeff_pixel_equivalence(s: np.ndarray, basis: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    n = min(32, len(s))
    ids = rng.choice(len(s), size=n, replace=False)
    c_true = s[ids] @ basis
    c_pred = c_true + rng.normal(scale=0.1, size=c_true.shape)
    pixel_pred = c_pred @ basis.T
    pixel_err = np.mean((pixel_pred - c_true @ basis.T) ** 2, axis=1)
    coeff_err = np.sum((c_pred - c_true) ** 2, axis=1) / s.shape[1]
    return {
        "max_abs_diff": float(np.max(np.abs(pixel_err - coeff_err))),
        "mean_abs_diff": float(np.mean(np.abs(pixel_err - coeff_err))),
    }


def run_tier0_for_split(
    info: DatasetInfo,
    out_dir: Path,
    split_name: str,
    ranks_to_train: list[int],
    seed: int,
    max_steps: int,
) -> dict[str, Any]:
    s_all = open_matrix(info)
    floor_dir = out_dir / "floor" / split_name
    train_idx = np.load(floor_dir / "train_indices.npy")
    test_idx = np.load(floor_dir / "test_indices.npy")
    basis256 = np.load(floor_dir / "basis_rank256.npy")
    train_matrix = np.asarray(s_all[train_idx], dtype=np.float64)
    test_matrix = np.asarray(s_all[test_idx], dtype=np.float64)
    split_out = ensure_dir(out_dir / "tier0" / split_name)
    rng = np.random.default_rng(seed)
    local_perm = rng.permutation(len(train_idx))
    n_val = max(1, int(round(0.1 * len(train_idx))))
    val_local = np.sort(local_perm[:n_val])
    train_local = np.sort(local_perm[n_val:])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result: dict[str, Any] = {}

    for r in ranks_to_train:
        print(f"Tier0 training {split_name} r={r}", flush=True)
        basis = basis256[:, :r]
        coeff_train = coeffs_from_basis(train_matrix, basis)
        coeff_test = coeffs_from_basis(test_matrix, basis)
        r_dir = ensure_dir(split_out / f"r{r}")
        model_path = r_dir / "best_model.pt"
        train_meta_path = r_dir / "train_meta.json"
        if train_meta_path.exists() and model_path.exists():
            train_meta = json.load(open(train_meta_path, "r", encoding="utf-8"))
        else:
            train_meta = train_tier0_model(
                coords=info.coords[train_idx],
                coeffs=coeff_train,
                train_indices_local=train_local,
                val_indices_local=val_local,
                out_dim=r,
                pixel_count=info.meta["flattened_pixels"],
                out_path=model_path,
                seed=seed + r,
                max_steps=max_steps,
                device=device,
            )
            save_json(train_meta_path, train_meta)
        coeff_pred = predict_coeffs(
            model_path=model_path,
            coords_all=info.coords,
            out_dim=r,
            ids_global=test_idx,
            train_coord_mean=np.asarray(train_meta["coord_mean"], dtype=np.float64),
            train_coord_std=np.asarray(train_meta["coord_std"], dtype=np.float64),
            pixel_count=info.meta["flattened_pixels"],
            device=device,
        )
        metrics = evaluate_coeff_prediction(test_matrix, basis, coeff_test, coeff_pred, info.shape)
        floor_mse = json.load(open(floor_dir / "floor_curve.csv", "r", encoding="utf-8")) if False else None
        floor_csv = np.loadtxt(floor_dir / "floor_curve.csv", delimiter=",", skiprows=1)
        floor_for_r = float(floor_csv[floor_csv[:, 0] == r][0, 1])
        metrics["mse_over_floor"] = float(metrics["mse"] / max(floor_for_r, 1.0e-12))
        metrics["floor_mse_same_r"] = floor_for_r
        metrics["train_meta"] = {k: v for k, v in train_meta.items() if k != "history"}
        result[f"Tier0-r{r}"] = metrics
        np.save(r_dir / "test_coeff_pred.npy", coeff_pred.astype(np.float32))

    # Baselines use r=64 if available.
    r_base = 64
    basis = basis256[:, :r_base]
    coeff_train = coeffs_from_basis(train_matrix, basis).astype(np.float64)
    coeff_test = coeffs_from_basis(test_matrix, basis).astype(np.float64)
    tree = cKDTree(info.coords[train_idx])
    nn_dist, nn_local = tree.query(info.coords[test_idx], k=1)
    nn_pred = train_matrix[nn_local]
    metrics_1nn = image_metrics_from_arrays(test_matrix, nn_pred, info.shape)
    metrics_1nn["mse_over_floor"] = float(metrics_1nn["mse"] / max(result["Tier0-r64"]["floor_mse_same_r"], 1.0e-12))
    metrics_1nn["mean_nn_distance_m"] = float(np.mean(nn_dist))
    result["1-NN"] = metrics_1nn

    d4, ids4 = tree.query(info.coords[test_idx], k=4)
    weights = 1.0 / np.maximum(d4, 1.0e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    coeff_knn = np.einsum("nk,nkr->nr", weights, coeff_train[ids4])
    metrics_knn = evaluate_coeff_prediction(test_matrix, basis, coeff_test, coeff_knn, info.shape)
    metrics_knn["mse_over_floor"] = float(metrics_knn["mse"] / max(result["Tier0-r64"]["floor_mse_same_r"], 1.0e-12))
    result["kNN-coef-r64"] = metrics_knn

    eq = unit_test_coeff_pixel_equivalence(train_matrix, basis, rng)
    result["coefficient_pixel_mse_equivalence_test_r64"] = eq
    make_visual_examples(info, split_out, split_name, test_idx, test_matrix, basis, result, nn_pred, seed)
    save_json(split_out / "tier0_metrics.json", result)
    return result


def make_visual_examples(
    info: DatasetInfo,
    split_out: Path,
    split_name: str,
    test_idx: np.ndarray,
    test_matrix: np.ndarray,
    basis64: np.ndarray,
    result: dict[str, Any],
    nn_pred: np.ndarray,
    seed: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r_dir = split_out / "r64"
    coeff_pred = np.load(r_dir / "test_coeff_pred.npy").astype(np.float64)
    tier0_pred = coeff_pred @ basis64.T
    rng = np.random.default_rng(seed)
    choose = np.sort(rng.choice(len(test_idx), size=min(5, len(test_idx)), replace=False))
    h, w = info.shape
    fig, axes = plt.subplots(len(choose), 3, figsize=(9.2, 2.0 * len(choose)), dpi=180)
    if len(choose) == 1:
        axes = axes[None, :]
    for row, local_i in enumerate(choose):
        gt = test_matrix[local_i].reshape(h, w)
        pred = tier0_pred[local_i].reshape(h, w)
        nn = nn_pred[local_i].reshape(h, w)
        vmin = float(min(gt.min(), pred.min(), nn.min()))
        vmax = float(max(gt.max(), pred.max(), nn.max()))
        for col, (title, img) in enumerate([("GT", gt), ("Tier0-r64", pred), ("1-NN", nn)]):
            ax = axes[row, col]
            ax.imshow(img, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(f"idx {int(test_idx[local_i])}", fontsize=8)
    fig.suptitle(f"Random test examples: {split_name}", y=1.01, fontsize=10)
    fig.tight_layout()
    fig.savefig(split_out / "visual_gt_tier0_1nn.png", bbox_inches="tight")
    fig.savefig(split_out / "visual_gt_tier0_1nn.pdf", bbox_inches="tight")
    plt.close(fig)


def run_part_d(info: DatasetInfo, out_dir: Path, seed: int, max_steps: int) -> dict[str, Any]:
    metrics_path = out_dir / "tier0" / "tier0_all_metrics.json"
    if metrics_path.exists():
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    all_results = {}
    for split_name in make_splits(info.coords, seed):
        all_results[split_name] = run_tier0_for_split(info, out_dir, split_name, [64, 49], seed, max_steps)
    ensure_dir(metrics_path.parent)
    save_json(metrics_path, all_results)
    return all_results


def write_report(
    info: DatasetInfo,
    out_dir: Path,
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    part_c: dict[str, Any],
    part_d: dict[str, Any],
) -> None:
    report = out_dir / "report.md"
    lines: list[str] = []
    lines.append("# Stage 0 Low-Rank Audit + Tier 0 Subspace Regression Report\n")
    lines.append("## Data Probe\n")
    lines.append(f"- DATA_DIR: `{info.meta['data_dir']}`")
    lines.append(f"- Format: {info.meta['format']}")
    lines.append(f"- Samples: {info.meta['num_samples']}")
    lines.append(f"- Spectrum shape loaded: `{info.meta['spectrum_shape_loaded']}`; flattened P={info.meta['flattened_pixels']}")
    lines.append(f"- Value range: {info.meta['value_range']}; mean={info.meta['mean']:.6f}, std={info.meta['std']:.6f}")
    lines.append(f"- Per-sample max p50={info.meta['per_sample_max']['p50']:.6f}, max={info.meta['per_sample_max']['max']:.6f}")
    lines.append(f"- Likely per-sample max normalized: `{info.meta['likely_per_sample_max_normalized']}`")
    lines.append(f"- Likely dB/log scale: `{info.meta['likely_db_or_log_scale']}`. No log-to-linear branch was run.\n")

    lines.append("## Part A: Low-Rank Decision\n")
    lines.append("![](stage0/stage0_singular_values_first300.png)\n")
    lines.append("![](stage0/stage0_energy_curve.png)\n")
    lines.append("| Quantity | Value |")
    lines.append("|---|---:|")
    for key in ["sigma50_over_sigma1", "sigma65_over_sigma1", "sigma257_over_sigma1", "E49", "E64", "E256", "one_minus_E49", "one_minus_E64", "one_minus_E256"]:
        lines.append(f"| {key} | {part_a[key]:.10g} |")
    lines.append(f"\nDecision branch: **{part_a['decision_branch']}**.")
    lines.append("This means exact rank-49 co-array behavior is not observed literally, but the first 64 modes capture almost all squared energy if E64 is above the 0.998 heuristic.\n")

    lines.append("## Part B: Tx Sampling Geometry\n")
    lines.append("![](geometry/nn_distance_histogram.png)\n")
    nn = part_b["nearest_neighbor_distance_m"]
    lines.append(f"- NN distance median={nn['p50']:.4f} m, mean={nn['mean']:.4f} m, max={nn['max']:.4f} m.")
    lines.append(f"- λ/2={part_b['lambda_over_2_m']:.4f} m; fraction of NN distances below λ/2={part_b['fraction_nn_below_lambda_over_2']:.4f}.")
    lines.append(f"- Bounding box size (m): `{[round(x, 4) for x in part_b['bbox_size_m']]}`.")
    lines.append(f"- Global PCA explained ratio: `{[round(x, 4) for x in part_b['global_pca_explained_ratio']]}`.")
    lines.append(f"- Global PCA participation dimension: {part_b['global_pca_participation_dimension']:.3f}.")
    lines.append(f"- Local PCA participation dimension median: {part_b['local_pca_participation_dimension']['p50']:.3f}; local top-2 explained median: {part_b['local_pca_top2_explained']['p50']:.4f}.\n")

    lines.append("## Part C: Rank-r MSE Floor\n")
    lines.append("![](floor/rank_floor_curves.png)\n")
    lines.append("| Split | r | floor MSE mean | floor MSE median | floor MSE p95 |")
    lines.append("|---|---:|---:|---:|---:|")
    for split_name, split_metrics in part_c.items():
        for r in RANKS:
            item = split_metrics["ranks"][str(r)]
            lines.append(f"| {split_name} | {r} | {item['mse_mean']:.8g} | {item['mse_median']:.8g} | {item['mse_p95']:.8g} |")
    lines.append("")

    lines.append("## Part D: Tier 0 and Baselines\n")
    lines.append("| Method | Split | MSE | PSNR | SSIM | MSE/floor |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for split_name, split_metrics in part_d.items():
        for method in ["Tier0-r64", "Tier0-r49", "1-NN", "kNN-coef-r64"]:
            item = split_metrics[method]
            lines.append(f"| {method} | {split_name} | {item['mse']:.8g} | {item['psnr']:.4f} | {item['ssim']:.4f} | {item['mse_over_floor']:.3f} |")
        eq = split_metrics["coefficient_pixel_mse_equivalence_test_r64"]
        lines.append(f"| coeff-pixel unit test max abs diff | {split_name} | {eq['max_abs_diff']:.3e} |  |  |  |")
    lines.append("")
    for split_name in part_d:
        lines.append(f"### Visuals: {split_name}\n")
        lines.append(f"![](tier0/{split_name}/visual_gt_tier0_1nn.png)\n")

    lines.append("## Conclusions\n")
    lines.append(f"1. Rank decision: `{part_a['decision_branch']}`. σ50/σ1={part_a['sigma50_over_sigma1']:.3e}, E64={part_a['E64']:.6f}.")
    density = "denser than" if part_b["nearest_neighbor_distance_m"]["p50"] < part_b["lambda_over_2_m"] else "sparser than"
    lines.append(f"2. Sampling density: median NN distance is {density} λ/2, with median={part_b['nearest_neighbor_distance_m']['p50']:.4f} m vs λ/2={part_b['lambda_over_2_m']:.4f} m.")
    lines.append("3. Tier0 gap: MSE/floor near 1.5× suggests the coefficient network mostly exploits the linear subspace capacity; much larger than 3× suggests regression capacity/training remains the bottleneck for that split.")
    report.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=8000)
    parser.add_argument("--rebuild_matrix", action="store_true")
    parser.add_argument("--recompute_stage0", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    ensure_dir(out_dir / "cache")
    ensure_dir(out_dir / "stage0")
    ensure_dir(out_dir / "geometry")
    ensure_dir(out_dir / "floor")
    ensure_dir(out_dir / "tier0")

    info = prepare_dataset(args.data_dir, out_dir, rebuild_matrix=args.rebuild_matrix)
    save_json(out_dir / "dataset_probe.json", info.meta)
    part_a = run_part_a(info, out_dir, rebuild=args.recompute_stage0)
    part_b = run_part_b(info, out_dir)
    part_c = run_part_c(info, out_dir, args.seed)
    part_d = run_part_d(info, out_dir, args.seed, args.max_steps)
    write_report(info, out_dir, part_a, part_b, part_c, part_d)
    print(f"Done. Report: {out_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()

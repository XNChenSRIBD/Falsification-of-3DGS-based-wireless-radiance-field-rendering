from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .run_stage0_tier0 import (
    HALF_LAMBDA_M,
    LAMBDA_M,
    coeffs_from_basis,
    ensure_dir,
    evaluate_coeff_prediction,
    image_metrics_from_arrays,
    open_matrix,
    prepare_dataset,
    projection_mse_from_basis,
    save_json,
    set_seed,
    train_svd_basis,
    train_tier0_model,
    predict_coeffs,
)


OFFICIAL_GSRF_SUMMARY = Path("/home/xnchen/projects/rfid_sample_scale_experiments/results/gsrf/k4898_full/scale/inference_iter30000/summary.json")
OFFICIAL_WRF_SUMMARY = Path("/home/xnchen/projects/rfid_sample_scale_experiments/results/wrfgsplus/k4898_full/eval_gsrf_metrics/gsrf_style_summary.json")
RX_AMP_SUMMARY = Path("/home/xnchen/projects/pe_lrsf_nerf2_rfid/results/slac_fourier_rx_amp_R64_mse_tv0p1_warmstart_ep270/metrics.json")


def stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(values.min()),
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


def load_official_split(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    train = np.loadtxt(data_dir / "train_index.txt", dtype=np.int64).reshape(-1)
    test = np.loadtxt(data_dir / "test_index.txt", dtype=np.int64).reshape(-1)
    return np.sort(train), np.sort(test)


def split_seed0_random(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(0.2 * n))
    test = np.sort(perm[:n_test])
    train = np.sort(perm[n_test:])
    return train, test


def split_spatial_block_high_x(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_test = int(round(0.2 * len(coords)))
    order = np.argsort(coords[:, 0])
    test = np.sort(order[-n_test:])
    mask = np.ones(len(coords), dtype=bool)
    mask[test] = False
    return np.where(mask)[0], test


def metric_dict(gt: np.ndarray, pred: np.ndarray, shape: tuple[int, int]) -> dict[str, Any]:
    mse = np.mean((gt - pred) ** 2, axis=1)
    psnr = np.asarray([peak_signal_noise_ratio(gt[i].reshape(shape), pred[i].reshape(shape), data_range=1.0) for i in range(len(gt))])
    ssim = np.asarray([structural_similarity(gt[i].reshape(shape), pred[i].reshape(shape), data_range=1.0) for i in range(len(gt))])
    return {
        "mse": float(mse.mean()),
        "mse_median": float(np.median(mse)),
        "psnr": float(psnr.mean()),
        "psnr_from_mean_mse": float(-10.0 * np.log10(max(float(mse.mean()), 1.0e-12))),
        "ssim": float(ssim.mean()),
        "mse_stats": stats(mse),
        "psnr_stats": stats(psnr),
        "ssim_stats": stats(ssim),
    }


def load_method_summary(path: Path, label: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.load(open(path, "r", encoding="utf-8"))
    if isinstance(data, dict) and "val" in data and isinstance(data["val"], dict):
        val = data["val"]
        if "gsrf_metrics" in val:
            gm = val["gsrf_metrics"]
            return {
                "label": label,
                "path": str(path),
                "mse": gm.get("MSE", {}).get("mean", val.get("mse")),
                "psnr": gm.get("PSNR_dB", {}).get("mean", val.get("psnr")),
                "ssim": gm.get("SSIM", {}).get("mean", val.get("ssim")),
            }
        return {"label": label, "path": str(path), "mse": val.get("mse"), "psnr": val.get("psnr"), "ssim": val.get("ssim")}
    metrics = data.get("metrics", data)
    out: dict[str, Any] = {"label": label, "path": str(path)}
    if "MSE" in metrics:
        out["mse"] = metrics["MSE"].get("mean")
        out["psnr"] = metrics.get("PSNR_dB", {}).get("mean")
        out["ssim"] = metrics.get("SSIM", {}).get("mean")
    else:
        out["mse"] = data.get("mse", data.get("MSE"))
        out["psnr"] = data.get("psnr", data.get("PSNR_dB"))
        out["ssim"] = data.get("ssim", data.get("SSIM"))
    return out


def compute_basis_cache(s_all: np.ndarray, train_idx: np.ndarray, out_dir: Path, max_rank: int = 256) -> tuple[np.ndarray, np.ndarray]:
    ensure_dir(out_dir)
    basis_path = out_dir / f"basis_rank{max_rank}.npy"
    singular_path = out_dir / "train_singular_values.npy"
    if basis_path.exists() and singular_path.exists():
        return np.load(singular_path), np.load(basis_path)
    singular, basis = train_svd_basis(np.asarray(s_all[train_idx], dtype=np.float64), max_rank=max_rank)
    np.save(basis_path, basis)
    np.save(singular_path, singular)
    return singular, basis


def eval_nn_and_knn(
    coords: np.ndarray,
    s_all: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    basis: np.ndarray,
    shape: tuple[int, int],
) -> dict[str, Any]:
    train_s = np.asarray(s_all[train_idx], dtype=np.float64)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    tree = cKDTree(coords[train_idx])
    d1, i1 = tree.query(coords[test_idx], k=1)
    pred_1nn = train_s[i1]
    coeff_train = train_s @ basis
    coeff_test = test_s @ basis
    d4, i4 = tree.query(coords[test_idx], k=min(4, len(train_idx)))
    if d4.ndim == 1:
        d4 = d4[:, None]
        i4 = i4[:, None]
    w = 1.0 / np.maximum(d4, 1.0e-8)
    w = w / w.sum(axis=1, keepdims=True)
    coeff_knn = np.einsum("nk,nkr->nr", w, coeff_train[i4])
    out = {
        "1-NN": metric_dict(test_s, pred_1nn, shape),
        "kNN-coef": evaluate_coeff_prediction(test_s, basis, coeff_test, coeff_knn, shape),
        "mean_test_to_train_nn_distance_m": float(np.mean(d1)),
    }
    out["kNN-coef"]["psnr_from_mean_mse"] = float(-10.0 * np.log10(max(out["kNN-coef"]["mse"], 1.0e-12)))
    out["1-NN"]["psnr_from_mean_mse"] = float(-10.0 * np.log10(max(out["1-NN"]["mse"], 1.0e-12)))
    return out


def train_current_tier0(
    info,
    s_all: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    basis: np.ndarray,
    out_dir: Path,
    rank: int,
    seed: int,
    max_steps: int,
) -> dict[str, Any]:
    ensure_dir(out_dir)
    model_path = out_dir / "best_model.pt"
    meta_path = out_dir / "train_meta.json"
    train_s = np.asarray(s_all[train_idx], dtype=np.float64)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    coeff_train = coeffs_from_basis(train_s, basis[:, :rank])
    coeff_test = coeffs_from_basis(test_s, basis[:, :rank])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_idx))
    n_val = max(1, int(round(0.1 * len(train_idx))))
    val_local = np.sort(perm[:n_val])
    train_local = np.sort(perm[n_val:])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if meta_path.exists() and model_path.exists():
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
    else:
        meta = train_tier0_model(
            coords=info.coords[train_idx],
            coeffs=coeff_train,
            train_indices_local=train_local,
            val_indices_local=val_local,
            out_dim=rank,
            pixel_count=info.meta["flattened_pixels"],
            out_path=model_path,
            seed=seed,
            max_steps=max_steps,
            device=device,
        )
        save_json(meta_path, meta)
    coeff_pred = predict_coeffs(
        model_path=model_path,
        coords_all=info.coords,
        out_dim=rank,
        ids_global=test_idx,
        train_coord_mean=np.asarray(meta["coord_mean"], dtype=np.float64),
        train_coord_std=np.asarray(meta["coord_std"], dtype=np.float64),
        pixel_count=info.meta["flattened_pixels"],
        device=device,
    )
    metrics = evaluate_coeff_prediction(test_s, basis[:, :rank], coeff_test, coeff_pred, info.shape)
    metrics["psnr_from_mean_mse"] = float(-10.0 * np.log10(max(metrics["mse"], 1.0e-12)))
    metrics["train_meta"] = {k: v for k, v in meta.items() if k != "history"}
    np.save(out_dir / "test_coeff_pred.npy", coeff_pred.astype(np.float32))
    return metrics


def t1_protocol_audit(info, s_all: np.ndarray, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    out = ensure_dir(out_dir / "t1_protocol")
    metrics_path = out / "t1_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    train_idx, test_idx = load_official_split(args.data_dir)
    singular, basis256 = compute_basis_cache(s_all, train_idx, out / "official_split_basis", max_rank=256)
    basis64 = basis256[:, :64]
    baselines = eval_nn_and_knn(info.coords, s_all, train_idx, test_idx, basis64, info.shape)
    tier0 = train_current_tier0(info, s_all, train_idx, test_idx, basis256, out / "tier0_r64_official", 64, args.seed + 64, args.tier0_steps)
    method_summaries = [
        load_method_summary(OFFICIAL_GSRF_SUMMARY, "GSRF reproduced full"),
        load_method_summary(OFFICIAL_WRF_SUMMARY, "WRF-GSplus reproduced full"),
        load_method_summary(RX_AMP_SUMMARY, "SLAC-PE-LRSF RxAmp full"),
    ]
    method_summaries = [m for m in method_summaries if m is not None]
    rows = [
        {"method": "1-NN", **{k: baselines["1-NN"][k] for k in ["mse", "psnr", "psnr_from_mean_mse", "ssim"]}},
        {"method": "kNN-coef-r64", **{k: baselines["kNN-coef"][k] for k in ["mse", "psnr", "psnr_from_mean_mse", "ssim"]}},
        {"method": "Tier0-Fourier-r64", **{k: tier0[k] for k in ["mse", "psnr", "psnr_from_mean_mse", "ssim"]}},
    ]
    for m in method_summaries:
        rows.append({"method": m["label"], "mse": m.get("mse"), "psnr": m.get("psnr"), "ssim": m.get("ssim"), "source": m.get("path")})
    best_published_psnr = max([float(m.get("psnr") or -np.inf) for m in method_summaries] or [-np.inf])
    decision = bool(baselines["1-NN"]["psnr"] >= best_published_psnr)
    audit_evidence = [
        {
            "topic": "GSRF metrics",
            "path": "/home/xnchen/projects/GSRF-repro/src/inference_rfid.py",
            "lines": "29-38, 106-109, 125-183",
            "claim": "Per-spectrum MSE is numpy mean; PSNR and SSIM use skimage with data_range=1.0; arrays are averaged after per-sample metrics.",
        },
        {
            "topic": "GSRF split",
            "path": "/home/xnchen/projects/GSRF-repro/src/scene/dataset_readers.py",
            "lines": "68-88, 233-245",
            "claim": "Random split shuffles all indices, uses ratio_train, and writes train_index.txt/test_index.txt unless split_method='files'.",
        },
        {
            "topic": "GSRF config",
            "path": "/home/xnchen/projects/GSRF-repro/src/arguments/configs/rfid/exp1.yaml",
            "lines": "3-22",
            "claim": "RFID config uses random_seed=8371, eval=true, ratio_train=0.8, split_method=random, train/test index files.",
        },
        {
            "topic": "WRF-GSplus GSRF-style metrics",
            "path": "/home/xnchen/projects/WRF-GSplus/train_gsrf_metrics.py",
            "lines": "70-97, 328-345",
            "claim": "The adapted WRF-GSplus evaluation explicitly matches GSRF/PE-LRSF per-spectrum MSE/PSNR/SSIM with data_range=1.0.",
        },
    ]
    result = {
        "official_split": {"train": int(len(train_idx)), "test": int(len(test_idx)), "train_minmax": [int(train_idx.min()), int(train_idx.max())], "test_minmax": [int(test_idx.min()), int(test_idx.max())]},
        "protocol_rows": rows,
        "baselines": baselines,
        "tier0": tier0,
        "published_or_reproduced_methods": method_summaries,
        "decision_1nn_ge_published_level": decision,
        "audit_evidence": audit_evidence,
    }
    save_json(metrics_path, result)
    write_table_csv(out / "protocol_comparison.csv", rows)
    return result


def write_table_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def random_subset(pool: np.ndarray, n: int, seed: int) -> np.ndarray:
    if n >= len(pool):
        return np.sort(pool.copy())
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool, size=n, replace=False))


def fps_subset(coords: np.ndarray, pool: np.ndarray, n: int, seed: int) -> np.ndarray:
    if n >= len(pool):
        return np.sort(pool.copy())
    rng = np.random.default_rng(seed)
    pool_coords = coords[pool]
    start = int(rng.integers(0, len(pool)))
    selected_local = [start]
    diff = pool_coords - pool_coords[start]
    min_d2 = np.sum(diff * diff, axis=1)
    for _ in range(1, n):
        j = int(np.argmax(min_d2))
        selected_local.append(j)
        diff = pool_coords - pool_coords[j]
        min_d2 = np.minimum(min_d2, np.sum(diff * diff, axis=1))
    return np.sort(pool[np.asarray(selected_local, dtype=np.int64)])


def covering_radius(coords: np.ndarray, reference: np.ndarray, selected: np.ndarray) -> float:
    tree = cKDTree(coords[selected])
    d, _ = tree.query(coords[reference], k=1)
    return float(np.max(d))


def t2_sample_scale(info, s_all: np.ndarray, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    out = ensure_dir(out_dir / "t2_sample_scale")
    metrics_path = out / "t2_sample_scale_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    train_pool, test_idx = load_official_split(args.data_dir)
    sizes = [200, 400, 800, 1600, 3200, len(train_pool)]
    rows = []
    for geometry in ["random", "fps"]:
        for n in sizes:
            n_eff = min(n, len(train_pool))
            if geometry == "random":
                train_idx = random_subset(train_pool, n_eff, args.seed + n_eff)
            else:
                train_idx = fps_subset(info.coords, train_pool, n_eff, args.seed)
            delta = covering_radius(info.coords, train_pool, train_idx)
            rank = min(64, max(1, n_eff // 4))
            tag = f"{geometry}_n{n_eff}_r{rank}"
            print(f"T2 {tag}: delta={delta:.4f}m", flush=True)
            singular, basis = compute_basis_cache(s_all, train_idx, out / tag / "basis", max_rank=rank)
            base = eval_nn_and_knn(info.coords, s_all, train_idx, test_idx, basis[:, :rank], info.shape)
            tier0 = train_current_tier0(info, s_all, train_idx, test_idx, basis, out / tag / "tier0_current", rank, args.seed + n_eff + rank, args.tier0_steps_small, )
            for method, item in [("1-NN", base["1-NN"]), ("kNN-coef", base["kNN-coef"]), ("Tier0-current", tier0)]:
                rows.append(
                    {
                        "geometry": geometry,
                        "n_train": int(n_eff),
                        "rank": int(rank),
                        "covering_radius_m": delta,
                        "covering_radius_over_lambda": delta / LAMBDA_M,
                        "method": method,
                        "mse": float(item["mse"]),
                        "psnr": float(item["psnr"]),
                        "psnr_from_mean_mse": float(item.get("psnr_from_mean_mse", -10.0 * np.log10(max(item["mse"], 1.0e-12)))),
                        "ssim": float(item["ssim"]),
                    }
                )
    write_table_csv(out / "sample_scale_rows.csv", rows)
    plot_sample_scale(out, rows, "sample_scale_current")
    def get_row(geometry: str, n: int, method: str) -> dict[str, Any]:
        candidates = [r for r in rows if r["geometry"] == geometry and r["n_train"] == n and r["method"] == method]
        return candidates[0]
    decision = {}
    full_tier0_psnr = 23.3783
    for geometry in ["random", "fps"]:
        row = get_row(geometry, 800, "1-NN")
        decision[geometry] = {
            "n800_1nn_psnr": row["psnr"],
            "reference_full_tier0_psnr_round1": full_tier0_psnr,
            "n800_1nn_beats_full_tier0": bool(row["psnr"] >= full_tier0_psnr),
            "failure_attribution": "model_side" if row["psnr"] >= full_tier0_psnr else "information_side",
        }
    result = {"rows": rows, "decision": decision}
    save_json(metrics_path, result)
    return result


def plot_sample_scale(out_dir: Path, rows: list[dict[str, Any]], stem: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric in ["mse", "psnr"]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=180, sharey=True)
        for ax, geometry in zip(axes, ["random", "fps"]):
            for method in ["1-NN", "kNN-coef", "Tier0-current", "Tier0-hash"]:
                sub = [r for r in rows if r["geometry"] == geometry and r["method"] == method]
                if not sub:
                    continue
                sub = sorted(sub, key=lambda r: r["n_train"])
                ax.plot([r["n_train"] for r in sub], [r[metric] for r in sub], marker="o", label=method)
            ax.set_xscale("log", base=2)
            if metric == "mse":
                ax.set_yscale("log")
            ax.set_title(geometry)
            ax.set_xlabel("train subset size N")
            ax.grid(True, alpha=0.35)
            ax.legend(frameon=False, fontsize=8)
        axes[0].set_ylabel(metric)
        fig.tight_layout()
        fig.savefig(out_dir / f"{stem}_{metric}.png", bbox_inches="tight")
        fig.savefig(out_dir / f"{stem}_{metric}.pdf", bbox_inches="tight")
        plt.close(fig)


class HashGridEncoder(nn.Module):
    def __init__(self, levels: int = 16, base_res: int = 16, finest_res: int = 256, feat_dim: int = 2, log2_hashmap: int = 19) -> None:
        super().__init__()
        self.levels = levels
        self.feat_dim = feat_dim
        self.hashmap_size = 2**log2_hashmap
        growth = math.exp((math.log(finest_res) - math.log(base_res)) / max(levels - 1, 1))
        self.resolutions = [int(math.floor(base_res * (growth**i))) for i in range(levels)]
        self.embeddings = nn.Parameter(torch.empty(levels, self.hashmap_size, feat_dim))
        nn.init.uniform_(self.embeddings, -1.0e-4, 1.0e-4)
        offsets = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=torch.long)
        self.register_buffer("offsets", offsets)
        self.primes = (73856093, 19349663, 83492791)

    def hash(self, idx: torch.Tensor) -> torch.Tensor:
        x, y, z = idx[..., 0], idx[..., 1], idx[..., 2]
        return ((x * self.primes[0]) ^ (y * self.primes[1]) ^ (z * self.primes[2])) % self.hashmap_size

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        x01 = torch.clamp(x01, 0.0, 1.0)
        outs = []
        for li, res in enumerate(self.resolutions):
            pos = x01 * (res - 1)
            base = torch.floor(pos).long()
            frac = pos - base.float()
            idx = torch.clamp(base[:, None, :] + self.offsets[None, :, :], 0, res - 1)
            h = self.hash(idx)
            feat = self.embeddings[li][h]
            ox = self.offsets[:, 0].float().to(x01.device)[None, :]
            oy = self.offsets[:, 1].float().to(x01.device)[None, :]
            oz = self.offsets[:, 2].float().to(x01.device)[None, :]
            wx = torch.where(ox > 0.5, frac[:, 0:1], 1.0 - frac[:, 0:1])
            wy = torch.where(oy > 0.5, frac[:, 1:2], 1.0 - frac[:, 1:2])
            wz = torch.where(oz > 0.5, frac[:, 2:3], 1.0 - frac[:, 2:3])
            w = (wx * wy * wz).unsqueeze(-1)
            outs.append(torch.sum(w * feat, dim=1))
        return torch.cat(outs, dim=1)


class HashGridMLP(nn.Module):
    def __init__(self, coord_min: np.ndarray, coord_max: np.ndarray, out_dim: int) -> None:
        super().__init__()
        self.register_buffer("coord_min", torch.tensor(coord_min, dtype=torch.float32))
        self.register_buffer("coord_scale", torch.tensor(coord_max - coord_min + 1.0e-6, dtype=torch.float32))
        self.encoder = HashGridEncoder()
        self.mlp = nn.Sequential(
            nn.Linear(16 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x01 = (x - self.coord_min) / self.coord_scale
        return self.mlp(self.encoder(x01))


def train_hashgrid(
    info,
    s_all: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    basis: np.ndarray,
    singular: np.ndarray,
    rank: int,
    gamma: float,
    out_dir: Path,
    seed: int,
    max_steps: int,
) -> dict[str, Any]:
    ensure_dir(out_dir)
    model_path = out_dir / "best_model.pt"
    meta_path = out_dir / "train_meta.json"
    train_s = np.asarray(s_all[train_idx], dtype=np.float64)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    coeff_train = (train_s @ basis[:, :rank]).astype(np.float32)
    coeff_test = (test_s @ basis[:, :rank]).astype(np.float64)
    scale = math.sqrt(info.meta["flattened_pixels"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_idx))
    n_val = max(1, int(round(0.1 * len(train_idx))))
    val_local = np.sort(perm[:n_val])
    train_local = np.sort(perm[n_val:])
    coord_min = info.coords[train_idx].min(axis=0)
    coord_max = info.coords[train_idx].max(axis=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    model = HashGridMLP(coord_min, coord_max, rank).to(device)
    if model_path.exists():
        ckpt = torch.load(model_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        if meta_path.exists():
            meta = json.load(open(meta_path, "r", encoding="utf-8"))
        else:
            meta = {
                "best_step": int(ckpt.get("step", 0)),
                "best_val_coeff_mse_scaled": float(ckpt.get("best_val", float("nan"))),
                "steps_run": int(ckpt.get("step", 0)),
                "elapsed_s": None,
                "param_count": int(sum(p.numel() for p in model.parameters())),
                "gamma": gamma,
                "rank": rank,
                "coord_min": coord_min.tolist(),
                "coord_max": coord_max.tolist(),
                "history": [],
                "recovered_from_existing_checkpoint_without_meta": True,
            }
            save_json(meta_path, meta)
    else:
        coords_t = torch.tensor(info.coords[train_idx], dtype=torch.float32, device=device)
        coeff_t = torch.tensor(coeff_train / scale, dtype=torch.float32, device=device)
        train_ids = torch.tensor(train_local, dtype=torch.long, device=device)
        val_ids = torch.tensor(val_local, dtype=torch.long, device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=1.0e-5)
        sig = np.maximum(singular[:rank] / singular[0], 1.0e-8)
        weights_np = sig ** (-gamma)
        weights_np = weights_np / weights_np.mean()
        weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
        best_val = float("inf")
        best_step = 0
        best_state = None
        history = []
        t0 = time.perf_counter()
        patience = max(3000, max_steps // 5)
        eval_interval = 500
        for step in range(1, max_steps + 1):
            model.train()
            ids = train_ids[torch.randint(0, len(train_ids), (256,), device=device)]
            pred = model(coords_t[ids])
            err = (pred - coeff_t[ids]) ** 2
            if step <= max_steps // 2 and gamma > 0:
                loss = (err * weights[None, :]).mean()
            else:
                loss = err.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % eval_interval == 0 or step == 1:
                model.eval()
                vals = []
                with torch.no_grad():
                    for start in range(0, len(val_ids), 1024):
                        idsv = val_ids[start : start + 1024]
                        vals.append(F.mse_loss(model(coords_t[idsv]), coeff_t[idsv]).item())
                val = float(np.mean(vals))
                history.append({"step": step, "train_loss": float(loss.item()), "val_coeff_mse_scaled": val})
                if val < best_val:
                    best_val = val
                    best_step = step
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    torch.save({"model": best_state, "step": step, "best_val": best_val}, model_path)
                if step - best_step >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        meta = {
            "best_step": int(best_step),
            "best_val_coeff_mse_scaled": float(best_val),
            "steps_run": int(history[-1]["step"] if history else 0),
            "elapsed_s": float(time.perf_counter() - t0),
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "gamma": gamma,
            "rank": rank,
            "coord_min": coord_min.tolist(),
            "coord_max": coord_max.tolist(),
            "history": history,
        }
        save_json(meta_path, meta)
    coeff_pred = predict_hashgrid_coeffs(model, info.coords[test_idx], rank, coord_min, coord_max, model_path, scale, device)
    metrics = evaluate_coeff_prediction(test_s, basis[:, :rank], coeff_test, coeff_pred, info.shape)
    metrics["psnr_from_mean_mse"] = float(-10.0 * np.log10(max(metrics["mse"], 1.0e-12)))
    metrics["train_meta"] = {k: v for k, v in meta.items() if k != "history"}
    metrics["inference_ms_per_sample"] = benchmark_hashgrid(model, basis[:, :rank], info.coords[test_idx], scale, device)
    np.save(out_dir / "test_coeff_pred.npy", coeff_pred.astype(np.float32))
    return metrics


def predict_hashgrid_coeffs(model: HashGridMLP, coords: np.ndarray, rank: int, coord_min: np.ndarray, coord_max: np.ndarray, model_path: Path, scale: float, device: torch.device) -> np.ndarray:
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    outs = []
    with torch.no_grad():
        for start in range(0, len(coords), 1024):
            outs.append(model(coords_t[start : start + 1024]).detach().cpu().numpy() * scale)
    return np.concatenate(outs, axis=0).astype(np.float64)


def benchmark_hashgrid(model: HashGridMLP, basis: np.ndarray, coords: np.ndarray, scale: float, device: torch.device) -> dict[str, float]:
    if len(coords) == 0:
        return {"coeff_ms": 0.0, "decode_ms": 0.0, "total_ms": 0.0}
    batch = min(512, len(coords))
    coords_t = torch.tensor(coords[:batch], dtype=torch.float32, device=device)
    basis_t = torch.tensor(basis.T, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            coeff = model(coords_t) * scale
            _ = coeff @ basis_t
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            coeff = model(coords_t) * scale
        if device.type == "cuda":
            torch.cuda.synchronize()
        coeff_ms = (time.perf_counter() - t0) * 1000.0 / (20 * batch)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = coeff @ basis_t
        if device.type == "cuda":
            torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t0) * 1000.0 / (20 * batch)
    return {"coeff_ms": float(coeff_ms), "decode_ms": float(decode_ms), "total_ms": float(coeff_ms + decode_ms)}


def t4_hashgrid(info, s_all: np.ndarray, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    out = ensure_dir(out_dir / "t4_hashgrid")
    metrics_path = out / "t4_hashgrid_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    splits = {
        "random80_20_seed0": split_seed0_random(len(info.coords), args.seed),
        "spatial_block_high_x20": split_spatial_block_high_x(info.coords),
    }
    rows = []
    results = {}
    for split_name, (train_idx, test_idx) in splits.items():
        singular, basis = compute_basis_cache(s_all, train_idx, out / split_name / "basis", max_rank=64)
        floor = float(projection_mse_from_basis(np.asarray(s_all[test_idx], dtype=np.float64), basis[:, :64]).mean())
        for gamma in [0.0, 0.5, 1.0]:
            tag = f"gamma{str(gamma).replace('.', 'p')}"
            print(f"T4 hashgrid {split_name} {tag}", flush=True)
            metrics = train_hashgrid(info, s_all, train_idx, test_idx, basis, singular, 64, gamma, out / split_name / tag, args.seed + int(gamma * 10) + 640, args.hash_steps)
            metrics["mse_over_floor"] = float(metrics["mse"] / max(floor, 1.0e-12))
            rows.append({"split": split_name, "gamma": gamma, "rank": 64, **{k: metrics[k] for k in ["mse", "psnr", "psnr_from_mean_mse", "ssim", "mse_over_floor"]}, "param_count": metrics["train_meta"]["param_count"], **metrics["inference_ms_per_sample"]})
            results[f"{split_name}/{tag}"] = metrics
    write_table_csv(out / "hashgrid_rows.csv", rows)
    result = {"rows": rows, "results": results}
    save_json(metrics_path, result)
    return result


def target_fps_subset(coords: np.ndarray, pool: np.ndarray, target_delta: float, seed: int, max_n: int | None = None) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    pool_coords = coords[pool]
    start = int(rng.integers(0, len(pool)))
    selected = [start]
    min_d2 = np.sum((pool_coords - pool_coords[start]) ** 2, axis=1)
    while math.sqrt(float(min_d2.max())) > target_delta:
        if max_n is not None and len(selected) >= max_n:
            break
        j = int(np.argmax(min_d2))
        selected.append(j)
        min_d2 = np.minimum(min_d2, np.sum((pool_coords - pool_coords[j]) ** 2, axis=1))
        if len(selected) >= len(pool):
            break
    subset = np.sort(pool[np.asarray(selected, dtype=np.int64)])
    return subset, math.sqrt(float(min_d2.max()))


def t5_density_scan(info, s_all: np.ndarray, out_dir: Path, args: argparse.Namespace, t4: dict[str, Any] | None) -> dict[str, Any]:
    out = ensure_dir(out_dir / "t5_density_scan")
    metrics_path = out / "t5_density_scan_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    train_pool, test_idx = load_official_split(args.data_dir)
    targets = [LAMBDA_M / 8, LAMBDA_M / 4, LAMBDA_M / 2, LAMBDA_M, 2 * LAMBDA_M]
    rows = []
    for target in targets:
        train_idx, delta = target_fps_subset(info.coords, train_pool, target, args.seed)
        rank = min(64, max(1, len(train_idx) // 4))
        tag = f"delta{target:.3f}_n{len(train_idx)}_r{rank}".replace(".", "p")
        print(f"T5 {tag}: actual delta={delta:.4f}", flush=True)
        singular, basis = compute_basis_cache(s_all, train_idx, out / tag / "basis", max_rank=rank)
        base = eval_nn_and_knn(info.coords, s_all, train_idx, test_idx, basis[:, :rank], info.shape)
        for method, item in [("1-NN", base["1-NN"]), ("kNN-coef", base["kNN-coef"])]:
            rows.append({"target_delta_m": target, "actual_delta_m": delta, "n_train": int(len(train_idx)), "rank": rank, "method": method, "mse": item["mse"], "psnr": item["psnr"], "ssim": item["ssim"]})
        if not args.skip_t5_hash:
            metrics = train_hashgrid(info, s_all, train_idx, test_idx, basis, singular, rank, args.t5_gamma, out / tag / "tier0_hash", args.seed + len(train_idx), args.hash_steps_density)
            rows.append({"target_delta_m": target, "actual_delta_m": delta, "n_train": int(len(train_idx)), "rank": rank, "method": "Tier0-hash", "mse": metrics["mse"], "psnr": metrics["psnr"], "ssim": metrics["ssim"]})
    write_table_csv(out / "density_scan_rows.csv", rows)
    plot_density_scan(out, rows)
    result = {"rows": rows}
    save_json(metrics_path, result)
    return result


def plot_density_scan(out: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=180)
    for method in ["1-NN", "kNN-coef", "Tier0-hash"]:
        sub = sorted([r for r in rows if r["method"] == method], key=lambda r: r["actual_delta_m"])
        if not sub:
            continue
        ax.plot([r["actual_delta_m"] for r in sub], [r["mse"] for r in sub], marker="o", linewidth=2, label=method)
    ax.axvline(HALF_LAMBDA_M, color="gray", linestyle="--", label="lambda/2")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("actual covering radius delta (m)")
    ax.set_ylabel("MSE")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "density_scan_mse_vs_delta.png", bbox_inches="tight")
    fig.savefig(out / "density_scan_mse_vs_delta.pdf", bbox_inches="tight")
    plt.close(fig)


def synthetic_spectrum_metrics(info, s_all: np.ndarray, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    out = ensure_dir(out_dir / "t3_synthetic_tail")
    metrics_path = out / "synthetic_tail_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    h, w = info.shape
    az = np.deg2rad(np.arange(w))
    el = np.deg2rad(np.arange(h))
    aa, ee = np.meshgrid(az, el)
    dirs = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1).reshape(-1, 3)
    k0 = 2.0 * np.pi / LAMBDA_M
    grid_xy = np.array([(i, j, 0.0) for i in range(4) for j in range(4)], dtype=np.float64) * (LAMBDA_M / 2.0)
    grid_xy -= grid_xy.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(args.seed)
    n = info.meta["num_samples"]
    real_singular = np.load(out_dir.parent / "stage0" / "singular_values_all.npy") if (out_dir.parent / "stage0" / "singular_values_all.npy").exists() else None

    def make_variant(name: str, pos_sigma: float = 0.0, quantize: bool = False, gain: bool = False) -> np.ndarray:
        pos = grid_xy + rng.normal(scale=pos_sigma, size=grid_xy.shape)
        gains = np.ones(16, dtype=np.complex128)
        if gain:
            amp = np.exp(rng.normal(scale=0.15, size=16))
            phase = rng.normal(scale=0.2, size=16)
            gains = amp * np.exp(1j * phase)
        a_grid = np.exp(-1j * k0 * (dirs @ pos.T)) * gains[None, :]
        spectra = np.empty((n, h * w), dtype=np.float64)
        for start in range(0, n, 256):
            b = min(256, n - start)
            paths = rng.integers(3, 9, size=b)
            hh = np.zeros((b, 16), dtype=np.complex128)
            for bi, pnum in enumerate(paths):
                los_dir = info.coords[start + bi] - np.array([5.0, 0.26, 0.0])
                los_dir = los_dir / max(np.linalg.norm(los_dir), 1.0e-9)
                all_dirs = [los_dir]
                rand_dirs = rng.normal(size=(pnum - 1, 3))
                rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)
                all_dirs.extend(list(rand_dirs))
                for pi, u in enumerate(all_dirs):
                    amp = (1.0 if pi == 0 else rng.uniform(0.1, 0.45)) * np.exp(1j * rng.uniform(0, 2 * np.pi))
                    hh[bi] += amp * (np.exp(-1j * k0 * (pos @ u)) * gains)
            spec = np.abs(hh @ a_grid.conj().T) ** 2
            spec = spec / np.maximum(spec.max(axis=1, keepdims=True), 1.0e-12)
            if quantize:
                spec = np.round(spec * 255.0) / 255.0
            spectra[start : start + b] = spec
        gram = spectra @ spectra.T
        sv = np.sqrt(np.clip(np.linalg.eigvalsh(gram), 0.0, None))[::-1]
        np.save(out / f"singular_{name}.npy", sv)
        return sv

    variants = {
        "a_float64_nominal": make_variant("a_float64_nominal", quantize=False),
        "b_uint8_roundtrip": make_variant("b_uint8_roundtrip", quantize=True),
        "c_jitter_1mm": make_variant("c_jitter_1mm", pos_sigma=0.001, quantize=True),
        "c_jitter_5mm": make_variant("c_jitter_5mm", pos_sigma=0.005, quantize=True),
        "d_gain_perturb": make_variant("d_gain_perturb", quantize=True, gain=True),
    }
    rows = []
    for name, sv in variants.items():
        e = np.cumsum(sv**2) / np.sum(sv**2)
        rows.append({"variant": name, "sigma50_over_sigma1": float(sv[49] / sv[0]), "sigma65_over_sigma1": float(sv[64] / sv[0]), "sigma257_over_sigma1": float(sv[256] / sv[0]), "E49": float(e[48]), "E64": float(e[63]), "E256": float(e[255])})
    write_table_csv(out / "synthetic_tail_rows.csv", rows)
    plot_synthetic_tail(out, variants, real_singular)
    result = {"rows": rows}
    save_json(metrics_path, result)
    return result


def plot_synthetic_tail(out: Path, variants: dict[str, np.ndarray], real: np.ndarray | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=180)
    k = np.arange(1, 301)
    if real is not None:
        ax.plot(k, real[:300] / real[0], linewidth=2.4, color="black", label="real")
    for name, sv in variants.items():
        ax.plot(k, sv[:300] / sv[0], linewidth=1.4, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel("sigma_k / sigma_1")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "synthetic_vs_real_singular_tail.png", bbox_inches="tight")
    fig.savefig(out / "synthetic_vs_real_singular_tail.pdf", bbox_inches="tight")
    plt.close(fig)


def t6_rx_origin(info, s_all: np.ndarray, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    out = ensure_dir(out_dir / "t6_rx_origin")
    metrics_path = out / "rx_origin_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    h, w = info.shape
    peak = np.asarray(np.argmax(s_all, axis=1)).astype(np.int64)
    rows = peak // w
    cols = peak % w
    az = np.deg2rad(cols.astype(np.float64))
    el = np.deg2rad(rows.astype(np.float64))
    u = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    x = info.coords

    def residual(o: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        xx = x if mask is None else x[mask]
        uu = u if mask is None else u[mask]
        v = xx - o[None, :]
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-9)
        cosang = np.clip(np.sum(uu * v, axis=1), -1.0, 1.0)
        return np.arccos(cosang)

    starts = [np.array([5.0, 0.26, 0.0]), x.mean(axis=0), np.array([x[:, 0].max() + 1.0, x[:, 1].mean(), x[:, 2].mean()])]
    best = None
    mask = None
    for _ in range(4):
        for st in starts if best is None else [best.x]:
            res = least_squares(lambda o: residual(o, mask), st, loss="soft_l1", f_scale=np.deg2rad(10.0), max_nfev=300)
            if best is None or res.cost < best.cost:
                best = res
        r = residual(best.x)
        cutoff = np.percentile(r, 70)
        mask = r <= cutoff
    final = residual(best.x)
    dist = np.linalg.norm(x - best.x[None, :], axis=1)
    result = {
        "estimated_origin": best.x.tolist(),
        "angle_residual_deg": stats(np.rad2deg(final)),
        "used_robust_70_percent_mask_count": int(mask.sum()) if mask is not None else len(x),
        "distance_to_origin_m": stats(dist),
        "distance_dynamic_range_over_lambda": float((dist.max() - dist.min()) / LAMBDA_M),
        "z_range_m": float(x[:, 2].max() - x[:, 2].min()),
        "deep_leverage_pass": bool((dist.max() - dist.min()) >= 3 * LAMBDA_M),
        "los_peak_median_lt_5deg": bool(np.median(np.rad2deg(final)) < 5.0),
    }
    save_json(metrics_path, result)
    plot_rx_origin(out, final, dist)
    return result


def plot_rx_origin(out: Path, residual_rad: np.ndarray, dist: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=180)
    axes[0].hist(np.rad2deg(residual_rad), bins=60, color="#5b8fd9")
    axes[0].axvline(5.0, color="red", linestyle="--", label="5 deg")
    axes[0].set_xlabel("peak-LoS angle residual (deg)")
    axes[0].set_ylabel("count")
    axes[0].legend(frameon=False)
    axes[1].hist(dist, bins=60, color="#74c476")
    axes[1].set_xlabel("||Tx - estimated origin|| (m)")
    axes[1].set_ylabel("count")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "rx_origin_residual_and_distance.png", bbox_inches="tight")
    fig.savefig(out / "rx_origin_residual_and_distance.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report2(out_dir: Path, t1: dict[str, Any], t2: dict[str, Any], t3: dict[str, Any] | None, t4: dict[str, Any] | None, t5: dict[str, Any] | None, t6: dict[str, Any] | None) -> None:
    lines = ["# Round 2 Report: Protocol Audit, Failure Attribution, Tier0 Revision\n"]
    lines.append("## Decision Gates\n")
    lines.append(f"- **T1**: 1-NN >= reproduced published-method level under GSRF protocol: **{t1['decision_1nn_ge_published_level']}**.")
    for geo, dec in t2["decision"].items():
        lines.append(f"- **T2/{geo}**: N=800 1-NN beats full Tier0 23.4 dB: **{dec['n800_1nn_beats_full_tier0']}** -> {dec['failure_attribution']}.")
    lines.append("\n## T1 Protocol Audit\n")
    lines.append("| Method | MSE | PSNR mean | PSNR from mean MSE | SSIM | Source |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for row in t1["protocol_rows"]:
        lines.append(f"| {row.get('method')} | {fmt(row.get('mse'))} | {fmt(row.get('psnr'))} | {fmt(row.get('psnr_from_mean_mse'))} | {fmt(row.get('ssim'))} | {row.get('source','round2')} |")
    lines.append("\nEvidence:")
    for e in t1["audit_evidence"]:
        lines.append(f"- `{e['path']}:{e['lines']}`: {e['claim']}")
    lines.append("\n## T2 Sample-Scale Failure Attribution\n")
    lines.append("![](t2_sample_scale/sample_scale_current_psnr.png)\n")
    lines.append("![](t2_sample_scale/sample_scale_current_mse.png)\n")
    lines.append("| Geometry | N | Method | rank | δ(m) | PSNR | MSE | SSIM |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for row in t2["rows"]:
        lines.append(f"| {row['geometry']} | {row['n_train']} | {row['method']} | {row['rank']} | {row['covering_radius_m']:.4f} | {row['psnr']:.3f} | {row['mse']:.6g} | {row['ssim']:.4f} |")
    if t3 is not None:
        lines.append("\n## T3 Synthetic Rank-Tail Attribution\n")
        lines.append("![](t3_synthetic_tail/synthetic_vs_real_singular_tail.png)\n")
        lines.append("| Variant | σ50/σ1 | σ65/σ1 | σ257/σ1 | E49 | E64 | E256 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in t3["rows"]:
            lines.append(f"| {r['variant']} | {r['sigma50_over_sigma1']:.3e} | {r['sigma65_over_sigma1']:.3e} | {r['sigma257_over_sigma1']:.3e} | {r['E49']:.6f} | {r['E64']:.6f} | {r['E256']:.6f} |")
    if t4 is not None:
        lines.append("\n## T4 Hash-Grid Tier0\n")
        lines.append("| Split | gamma | MSE | PSNR | SSIM | MSE/floor | coeff ms | decode ms | params |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in t4["rows"]:
            lines.append(f"| {r['split']} | {r['gamma']} | {r['mse']:.6g} | {r['psnr']:.3f} | {r['ssim']:.4f} | {r['mse_over_floor']:.2f} | {r['coeff_ms']:.4f} | {r['decode_ms']:.4f} | {r['param_count']} |")
    if t5 is not None:
        lines.append("\n## T5 Density Scan\n")
        lines.append("![](t5_density_scan/density_scan_mse_vs_delta.png)\n")
        lines.append("| target δ | actual δ | N | rank | method | MSE | PSNR | SSIM |")
        lines.append("|---:|---:|---:|---:|---|---:|---:|---:|")
        for r in t5["rows"]:
            lines.append(f"| {r['target_delta_m']:.4f} | {r['actual_delta_m']:.4f} | {r['n_train']} | {r['rank']} | {r['method']} | {r['mse']:.6g} | {r['psnr']:.3f} | {r['ssim']:.4f} |")
    if t6 is not None:
        lines.append("\n## T6 RX Origin and Depth Leverage\n")
        lines.append("![](t6_rx_origin/rx_origin_residual_and_distance.png)\n")
        lines.append(f"- Estimated origin: `{[round(x, 4) for x in t6['estimated_origin']]}`")
        lines.append(f"- Median angular residual: {t6['angle_residual_deg']['p50']:.3f} deg; LoS-dominant pass: **{t6['los_peak_median_lt_5deg']}**.")
        lines.append(f"- Distance dynamic range / λ: {t6['distance_dynamic_range_over_lambda']:.2f}; depth leverage pass: **{t6['deep_leverage_pass']}**.")
    (out_dir / "report2.md").write_text("\n".join(lines), encoding="utf-8")


def fmt(x: Any) -> str:
    if x is None:
        return ""
    try:
        return f"{float(x):.6g}"
    except Exception:
        return str(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("/home/xnchen/projects/GSRF-repro/src/data/rfid"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid/outputs/round2"))
    parser.add_argument("--stage1_out_dir", type=Path, default=Path("/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid/outputs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tier0_steps", type=int, default=5000)
    parser.add_argument("--tier0_steps_small", type=int, default=4000)
    parser.add_argument("--hash_steps", type=int, default=20000)
    parser.add_argument("--hash_steps_density", type=int, default=12000)
    parser.add_argument("--t5_gamma", type=float, default=0.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip_t3", action="store_true")
    parser.add_argument("--skip_t4", action="store_true")
    parser.add_argument("--skip_t5", action="store_true")
    parser.add_argument("--skip_t5_hash", action="store_true")
    parser.add_argument("--skip_t6", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    info = prepare_dataset(args.data_dir, args.stage1_out_dir, rebuild_matrix=False)
    s_all = open_matrix(info)
    t1 = t1_protocol_audit(info, s_all, out_dir, args)
    t2 = t2_sample_scale(info, s_all, out_dir, args)
    t3 = None if args.skip_t3 else synthetic_spectrum_metrics(info, s_all, out_dir, args)
    t4 = None if args.skip_t4 else t4_hashgrid(info, s_all, out_dir, args)
    t5 = None if args.skip_t5 else t5_density_scan(info, s_all, out_dir, args, t4)
    t6 = None if args.skip_t6 else t6_rx_origin(info, s_all, out_dir, args)
    write_report2(out_dir, t1, t2, t3, t4, t5, t6)
    print(f"Round2 done: {out_dir / 'report2.md'}", flush=True)


if __name__ == "__main__":
    main()

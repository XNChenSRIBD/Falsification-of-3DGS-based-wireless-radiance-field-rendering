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
from scipy.spatial import cKDTree

from .run_stage0_tier0 import (
    HALF_LAMBDA_M,
    LAMBDA_M,
    ensure_dir,
    open_matrix,
    prepare_dataset,
    save_json,
    set_seed,
)
from .run_round2 import (
    compute_basis_cache,
    covering_radius,
    fps_subset,
    metric_dict,
    split_spatial_block_high_x,
    train_current_tier0,
)


SIZES = [50, 100, 200, 400, 800, 1600, 4898]
M1_RANK_GRID = [8, 16, 32, 64]
M1_FREQ_GRID = {
    "f1": [1.0],
    "f1_2": [1.0, 2.0],
    "f1_2_4": [1.0, 2.0, 4.0],
}
BIN_EDGES_M = [0.0, 0.05, 0.15, 0.30, float("inf")]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(values.min()),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
    }


def scale_invariant_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    denom = pred.square().sum(dim=1, keepdim=True).clamp_min(1.0e-10)
    alpha = (pred * target).sum(dim=1, keepdim=True) / denom
    return (alpha * pred - target).square().mean()


def align_scale_numpy(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    denom = np.sum(pred * pred, axis=1, keepdims=True)
    denom = np.maximum(denom, 1.0e-12)
    alpha = np.sum(pred * target, axis=1, keepdims=True) / denom
    return alpha * pred, alpha.reshape(-1)


class LowFreqMLP(nn.Module):
    def __init__(
        self,
        coord_mean: np.ndarray,
        coord_std: np.ndarray,
        out_dim: int,
        freqs: list[float],
        hidden_dim: int = 128,
        num_hidden: int = 2,
    ) -> None:
        super().__init__()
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


def make_round4_split(
    coords: np.ndarray,
    n_train: int,
    seed: int,
    test_count: int,
) -> dict[str, Any]:
    all_idx = np.arange(len(coords), dtype=np.int64)
    train_idx = fps_subset(coords, all_idx, min(n_train, len(all_idx)), seed)
    mask = np.ones(len(coords), dtype=bool)
    mask[train_idx] = False
    complement = np.where(mask)[0]
    n_test = min(test_count, len(complement))
    test_idx = fps_subset(coords, complement, n_test, seed + 1000 + n_train)
    tree = cKDTree(coords[train_idx])
    d_test, _ = tree.query(coords[test_idx], k=1)
    d_all, _ = tree.query(coords[all_idx], k=1)
    return {
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_idx": train_idx,
        "test_idx": test_idx,
        "delta_test_m": float(d_test.max()),
        "delta_all_m": float(d_all.max()),
        "test_nn_distance_m": d_test.astype(np.float64),
    }


def eval_nn_knn_with_samples(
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
    d4, i4 = tree.query(coords[test_idx], k=min(4, len(train_idx)))
    if d4.ndim == 1:
        d4 = d4[:, None]
        i4 = i4[:, None]
    w = 1.0 / np.maximum(d4, 1.0e-8)
    w = w / w.sum(axis=1, keepdims=True)
    coeff_knn = np.einsum("nk,nkr->nr", w, coeff_train[i4])
    pred_knn = coeff_knn @ basis.T

    mse_1 = np.mean((pred_1nn - test_s) ** 2, axis=1)
    mse_k = np.mean((pred_knn - test_s) ** 2, axis=1)
    return {
        "metrics": {
            "1-NN": metric_dict(test_s, pred_1nn, shape),
            "kNN-coef": metric_dict(test_s, pred_knn, shape),
        },
        "mse_samples": {
            "1-NN": mse_1,
            "kNN-coef": mse_k,
        },
        "nn_distance_m": d1.astype(np.float64),
    }


def train_m1_candidate(
    coords: np.ndarray,
    train_s: np.ndarray,
    train_local: np.ndarray,
    val_local: np.ndarray,
    basis: np.ndarray,
    out_dir: Path,
    rank: int,
    freq_name: str,
    freqs: list[float],
    scale_invariant: bool,
    seed: int,
    max_steps: int,
    pixel_batch: int,
    val_pixel_batch: int,
    batch_size: int,
    force: bool,
) -> dict[str, Any]:
    ensure_dir(out_dir)
    meta_path = out_dir / "train_meta.json"
    model_path = out_dir / "best_model.pt"
    if meta_path.exists() and model_path.exists() and not force:
        return json.load(open(meta_path, "r", encoding="utf-8"))

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coord_mean = coords[train_local].mean(axis=0)
    coord_std = coords[train_local].std(axis=0) + 1.0e-6
    model = LowFreqMLP(coord_mean, coord_std, rank, freqs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=2.0e-5)

    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    train_s_t = torch.tensor(train_s, dtype=torch.float32, device=device)
    basis_t = torch.tensor(basis[:, :rank], dtype=torch.float32, device=device)
    train_ids_t = torch.tensor(train_local, dtype=torch.long, device=device)
    val_ids_t = torch.tensor(val_local, dtype=torch.long, device=device)

    rng = np.random.default_rng(seed)
    p = train_s.shape[1]
    val_pixels_np = rng.choice(p, size=min(val_pixel_batch, p), replace=False)
    val_pixels = torch.tensor(val_pixels_np, dtype=torch.long, device=device)
    basis_val = basis_t[val_pixels]

    best_val = float("inf")
    best_step = 0
    best_state = None
    history: list[dict[str, float]] = []
    eval_interval = max(100, min(250, max_steps // 12))
    patience = max(500, max_steps // 3)
    t0 = time.perf_counter()

    for step in range(1, max_steps + 1):
        model.train()
        b = min(batch_size, len(train_local))
        ids = train_ids_t[torch.randint(0, len(train_ids_t), (b,), device=device)]
        pix = torch.randint(0, p, (min(pixel_batch, p),), device=device)
        coeff = model(coords_t[ids])
        pred = (coeff @ basis_t[pix].T).square()
        target = train_s_t[ids][:, pix]
        loss = scale_invariant_loss(pred, target) if scale_invariant else F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        if step == 1 or step % eval_interval == 0:
            model.eval()
            vals = []
            with torch.no_grad():
                for start in range(0, len(val_ids_t), 256):
                    ids_v = val_ids_t[start : start + 256]
                    coeff_v = model(coords_t[ids_v])
                    pred_v = (coeff_v @ basis_val.T).square()
                    target_v = train_s_t[ids_v][:, val_pixels]
                    val_loss = scale_invariant_loss(pred_v, target_v) if scale_invariant else F.mse_loss(pred_v, target_v)
                    vals.append(float(val_loss.item()))
            val = float(np.mean(vals))
            history.append({"step": float(step), "train_loss": float(loss.item()), "val_loss": val})
            if val < best_val and math.isfinite(val):
                best_val = val
                best_step = step
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"model": best_state, "best_step": best_step, "best_val": best_val}, model_path)
            if step - best_step >= patience:
                break

    param_count = int(sum(p_.numel() for p_ in model.parameters()))
    meta = {
        "rank": int(rank),
        "freq_name": freq_name,
        "freqs_per_m": freqs,
        "scale_invariant": bool(scale_invariant),
        "best_step": int(best_step),
        "best_val_loss": float(best_val),
        "steps_run": int(history[-1]["step"] if history else 0),
        "elapsed_s": float(time.perf_counter() - t0),
        "param_count": param_count,
        "coord_mean": coord_mean.tolist(),
        "coord_std": coord_std.tolist(),
        "history": history,
        "pixel_batch": int(pixel_batch),
        "val_pixel_batch": int(len(val_pixels_np)),
    }
    save_json(meta_path, meta)
    del coords_t, train_s_t, basis_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def predict_m1(
    coords: np.ndarray,
    target_s: np.ndarray,
    basis: np.ndarray,
    meta: dict[str, Any],
    model_path: Path,
    batch_size: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = int(meta["rank"])
    model = LowFreqMLP(
        np.asarray(meta["coord_mean"], dtype=np.float64),
        np.asarray(meta["coord_std"], dtype=np.float64),
        rank,
        list(meta["freqs_per_m"]),
    ).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    basis_t = torch.tensor(basis[:, :rank], dtype=torch.float32, device=device)
    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    preds = []
    alphas = []
    with torch.no_grad():
        for start in range(0, len(coords), batch_size):
            end = min(start + batch_size, len(coords))
            coeff = model(coords_t[start:end])
            pred = (coeff @ basis_t.T).square().detach().cpu().numpy().astype(np.float64)
            pred, alpha = align_scale_numpy(pred, target_s[start:end])
            preds.append(pred)
            alphas.append(alpha)
    return np.concatenate(preds, axis=0), np.concatenate(alphas, axis=0)


def run_m1_grid_for_size(
    info,
    s_all: np.ndarray,
    split: dict[str, Any],
    basis: np.ndarray,
    out_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics_path = out_dir / "m1_selected_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))

    train_idx = split["train_idx"]
    test_idx = split["test_idx"]
    train_s = np.asarray(s_all[train_idx], dtype=np.float32)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    rng = np.random.default_rng(args.seed + int(split["n_train"]))
    perm = rng.permutation(len(train_idx))
    n_val = max(1, int(round(0.1 * len(train_idx))))
    val_local = np.sort(perm[:n_val])
    train_local = np.sort(perm[n_val:])
    candidate_rows = []

    for rank in M1_RANK_GRID:
        if rank > basis.shape[1]:
            continue
        for freq_name, freqs in M1_FREQ_GRID.items():
            cand_dir = ensure_dir(out_dir / "m1_grid" / f"r{rank}_{freq_name}_si")
            print(f"M1 N={split['n_train']} rank={rank} freqs={freq_name} scale-invariant", flush=True)
            meta = train_m1_candidate(
                coords=info.coords[train_idx],
                train_s=train_s,
                train_local=train_local,
                val_local=val_local,
                basis=basis,
                out_dir=cand_dir,
                rank=rank,
                freq_name=freq_name,
                freqs=freqs,
                scale_invariant=True,
                seed=args.seed + int(split["n_train"]) + rank * 10 + len(freqs),
                max_steps=args.m1_steps,
                pixel_batch=args.pixel_batch,
                val_pixel_batch=args.val_pixel_batch,
                batch_size=args.batch_size,
                force=args.force,
            )
            candidate_rows.append(
                {
                    "rank": rank,
                    "freq_name": freq_name,
                    "scale_invariant": True,
                    "best_val_loss": float(meta["best_val_loss"]),
                    "best_step": int(meta["best_step"]),
                    "elapsed_s": float(meta["elapsed_s"]),
                    "param_count": int(meta["param_count"]),
                    "dir": str(cand_dir),
                }
            )

    write_csv(out_dir / "m1_candidate_rows.csv", candidate_rows)
    best = min(candidate_rows, key=lambda r: r["best_val_loss"])
    best_dir = Path(best["dir"])
    best_meta = json.load(open(best_dir / "train_meta.json", "r", encoding="utf-8"))
    pred, alpha = predict_m1(info.coords[test_idx], test_s, basis, best_meta, best_dir / "best_model.pt")
    metrics = metric_dict(test_s, pred, info.shape)
    mse_samples = np.mean((pred - test_s) ** 2, axis=1)
    np.savez_compressed(out_dir / "m1_selected_mse_samples.npz", mse=mse_samples, alpha=alpha)
    result = {
        "selected": best,
        "metrics": metrics,
        "alpha_stats": stats(alpha),
        "mse_sample_stats": stats(mse_samples),
    }
    save_json(metrics_path, result)
    return result


def run_m1_ablation(
    info,
    s_all: np.ndarray,
    split: dict[str, Any],
    basis: np.ndarray,
    selected: dict[str, Any],
    out_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    if split["n_train"] not in [200, 800]:
        return []
    rows_path = out_dir / "m1_scale_ablation_rows.csv"
    if rows_path.exists() and not args.force:
        rows = []
        with open(rows_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append(row)
        return rows

    train_idx = split["train_idx"]
    test_idx = split["test_idx"]
    train_s = np.asarray(s_all[train_idx], dtype=np.float32)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    rng = np.random.default_rng(args.seed + int(split["n_train"]))
    perm = rng.permutation(len(train_idx))
    n_val = max(1, int(round(0.1 * len(train_idx))))
    val_local = np.sort(perm[:n_val])
    train_local = np.sort(perm[n_val:])
    rank = int(selected["rank"])
    freq_name = str(selected["freq_name"])
    freqs = M1_FREQ_GRID[freq_name]
    rows = []
    for si in [True, False]:
        tag = "si_on" if si else "si_off"
        cand_dir = ensure_dir(out_dir / "m1_ablation" / f"r{rank}_{freq_name}_{tag}")
        print(f"M1 ablation N={split['n_train']} {tag}", flush=True)
        meta = train_m1_candidate(
            coords=info.coords[train_idx],
            train_s=train_s,
            train_local=train_local,
            val_local=val_local,
            basis=basis,
            out_dir=cand_dir,
            rank=rank,
            freq_name=freq_name,
            freqs=freqs,
            scale_invariant=si,
            seed=args.seed + int(split["n_train"]) + rank * 100 + (1 if si else 2),
            max_steps=args.m1_steps,
            pixel_batch=args.pixel_batch,
            val_pixel_batch=args.val_pixel_batch,
            batch_size=args.batch_size,
            force=args.force,
        )
        pred, alpha = predict_m1(info.coords[test_idx], test_s, basis, meta, cand_dir / "best_model.pt")
        metrics = metric_dict(test_s, pred, info.shape)
        rows.append(
            {
                "N": int(split["n_train"]),
                "rank": rank,
                "freq_name": freq_name,
                "scale_invariant_train": si,
                "mse": metrics["mse"],
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "alpha_p50": float(np.median(alpha)),
                "best_val_loss": meta["best_val_loss"],
                "best_step": meta["best_step"],
            }
        )
    write_csv(rows_path, rows)
    return rows


def eval_tier0_for_size(
    info,
    s_all: np.ndarray,
    split: dict[str, Any],
    basis: np.ndarray,
    rank: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics_path = out_dir / "tier0_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    metrics = train_current_tier0(
        info=info,
        s_all=s_all,
        train_idx=split["train_idx"],
        test_idx=split["test_idx"],
        basis=basis,
        out_dir=out_dir,
        rank=rank,
        seed=args.seed + int(split["n_train"]) + 9100,
        max_steps=args.tier0_steps,
    )
    test_s = np.asarray(s_all[split["test_idx"]], dtype=np.float64)
    coeff_pred = np.load(out_dir / "test_coeff_pred.npy")
    pred = coeff_pred @ basis[:, :rank].T
    mse_samples = np.mean((pred - test_s) ** 2, axis=1)
    np.savez_compressed(out_dir / "tier0_mse_samples.npz", mse=mse_samples)
    save_json(metrics_path, metrics)
    return metrics


def grid_dirs_from_round3_convention(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    rows = np.arange(h, dtype=np.float64)
    cols = np.arange(w, dtype=np.float64)
    az = np.deg2rad((cols + 270.0) % 360.0)
    theta = np.deg2rad((h - 1) - rows)
    aa, tt = np.meshgrid(az, theta)
    dirs = np.stack([np.sin(tt) * np.cos(aa), np.sin(tt) * np.sin(aa), np.cos(tt)], axis=-1)
    dirs = dirs.reshape(-1, 3)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1.0e-12)
    return dirs


def spherical_fps(points: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = np.asarray(points, dtype=np.float64)
    points = points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1.0e-12)
    start = int(rng.integers(0, len(points)))
    selected = [start]
    score = 1.0 - points @ points[start]
    for _ in range(1, k):
        j = int(np.argmax(score))
        selected.append(j)
        score = np.minimum(score, 1.0 - points @ points[j])
    return points[np.asarray(selected)]


class SparseVMFModel(nn.Module):
    def __init__(
        self,
        coord_mean: np.ndarray,
        coord_std: np.ndarray,
        grid_dirs: np.ndarray,
        anchor_dirs: np.ndarray,
        freqs: list[float],
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.k = len(anchor_dirs)
        self.register_buffer("coord_mean", torch.tensor(coord_mean, dtype=torch.float32))
        self.register_buffer("coord_std", torch.tensor(coord_std, dtype=torch.float32))
        self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))
        self.register_buffer("grid_dirs", torch.tensor(grid_dirs, dtype=torch.float32))
        self.register_buffer("anchor_dirs", torch.tensor(anchor_dirs, dtype=torch.float32))
        in_dim = 3 + 2 * len(freqs) * 3
        out_dim = self.k * 5
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.coord_mean) / torch.clamp(self.coord_std, min=1.0e-6)
        phase = 2.0 * math.pi * x[..., None, :] * self.freqs[None, :, None]
        ff = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-2).flatten(start_dim=1)
        return torch.cat([x_norm, ff], dim=1)

    def params(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(self.encode(x)).reshape(x.shape[0], self.k, 5)
        delta = 0.30 * torch.tanh(raw[..., :3])
        mu = F.normalize(self.anchor_dirs[None, :, :] + delta, dim=-1)
        amp = F.softplus(raw[..., 3]) + 1.0e-6
        kappa = F.softplus(raw[..., 4]) + 4.0
        return mu, amp, kappa

    def forward_pixels(self, x: torch.Tensor, pixel_ids: torch.Tensor | None = None) -> torch.Tensor:
        mu, amp, kappa = self.params(x)
        dirs = self.grid_dirs if pixel_ids is None else self.grid_dirs[pixel_ids]
        sim = torch.einsum("pd,bkd->bkp", dirs, mu)
        kernels = torch.exp(torch.clamp(kappa[:, :, None] * (sim - 1.0), min=-50.0, max=0.0))
        return torch.sum(amp[:, :, None] * kernels, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_pixels(x, None)


def train_sparse_vmf_candidate(
    coords: np.ndarray,
    train_s: np.ndarray,
    train_local: np.ndarray,
    val_local: np.ndarray,
    grid_dirs: np.ndarray,
    anchor_dirs: np.ndarray,
    out_dir: Path,
    seed: int,
    max_steps: int,
    pixel_batch: int,
    val_pixel_batch: int,
    batch_size: int,
    force: bool,
) -> dict[str, Any]:
    ensure_dir(out_dir)
    meta_path = out_dir / "train_meta.json"
    model_path = out_dir / "best_model.pt"
    if meta_path.exists() and model_path.exists() and not force:
        return json.load(open(meta_path, "r", encoding="utf-8"))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coord_mean = coords[train_local].mean(axis=0)
    coord_std = coords[train_local].std(axis=0) + 1.0e-6
    model = SparseVMFModel(coord_mean, coord_std, grid_dirs, anchor_dirs, [1.0, 2.0]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=2.0e-5)
    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    train_s_t = torch.tensor(train_s, dtype=torch.float32, device=device)
    train_ids_t = torch.tensor(train_local, dtype=torch.long, device=device)
    val_ids_t = torch.tensor(val_local, dtype=torch.long, device=device)
    rng = np.random.default_rng(seed)
    p = train_s.shape[1]
    val_pixels_np = rng.choice(p, size=min(val_pixel_batch, p), replace=False)
    val_pixels = torch.tensor(val_pixels_np, dtype=torch.long, device=device)
    best_val = float("inf")
    best_step = 0
    best_state = None
    history = []
    patience = max(500, max_steps // 3)
    eval_interval = max(100, min(250, max_steps // 12))
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        model.train()
        ids = train_ids_t[torch.randint(0, len(train_ids_t), (min(batch_size, len(train_ids_t)),), device=device)]
        pix = torch.randint(0, p, (min(pixel_batch, p),), device=device)
        pred = model.forward_pixels(coords_t[ids], pix)
        target = train_s_t[ids][:, pix]
        loss = scale_invariant_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step == 1 or step % eval_interval == 0:
            model.eval()
            vals = []
            with torch.no_grad():
                for start in range(0, len(val_ids_t), 128):
                    ids_v = val_ids_t[start : start + 128]
                    pred_v = model.forward_pixels(coords_t[ids_v], val_pixels)
                    target_v = train_s_t[ids_v][:, val_pixels]
                    vals.append(float(scale_invariant_loss(pred_v, target_v).item()))
            val = float(np.mean(vals))
            history.append({"step": float(step), "train_loss": float(loss.item()), "val_loss": val})
            if val < best_val and math.isfinite(val):
                best_val = val
                best_step = step
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"model": best_state, "best_step": best_step, "best_val": best_val}, model_path)
            if step - best_step >= patience:
                break
    meta = {
        "K": int(len(anchor_dirs)),
        "freqs_per_m": [1.0, 2.0],
        "best_step": int(best_step),
        "best_val_loss": float(best_val),
        "steps_run": int(history[-1]["step"] if history else 0),
        "elapsed_s": float(time.perf_counter() - t0),
        "param_count": int(sum(p_.numel() for p_ in model.parameters())),
        "coord_mean": coord_mean.tolist(),
        "coord_std": coord_std.tolist(),
        "anchor_dirs": anchor_dirs.tolist(),
        "history": history,
    }
    save_json(meta_path, meta)
    del coords_t, train_s_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def predict_sparse_vmf(
    coords: np.ndarray,
    target_s: np.ndarray,
    grid_dirs: np.ndarray,
    meta: dict[str, Any],
    model_path: Path,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SparseVMFModel(
        np.asarray(meta["coord_mean"], dtype=np.float64),
        np.asarray(meta["coord_std"], dtype=np.float64),
        grid_dirs,
        np.asarray(meta["anchor_dirs"], dtype=np.float64),
        list(meta["freqs_per_m"]),
    ).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    preds = []
    alphas = []
    with torch.no_grad():
        for start in range(0, len(coords), batch_size):
            end = min(start + batch_size, len(coords))
            pred = model(coords_t[start:end]).detach().cpu().numpy().astype(np.float64)
            pred, alpha = align_scale_numpy(pred, target_s[start:end])
            preds.append(pred)
            alphas.append(alpha)
    return np.concatenate(preds, axis=0), np.concatenate(alphas, axis=0)


def run_g3_sparse_vmf(
    info,
    s_all: np.ndarray,
    splits: dict[int, dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics_path = out_dir / "g3_sparse_vmf_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    grid_dirs = grid_dirs_from_round3_convention(info.shape)
    rows = []
    results = {}
    for n in [200, 800]:
        split = splits[n]
        train_idx = split["train_idx"]
        test_idx = split["test_idx"]
        train_s = np.asarray(s_all[train_idx], dtype=np.float32)
        test_s = np.asarray(s_all[test_idx], dtype=np.float64)
        peak_ids = np.argmax(train_s, axis=1)
        peak_dirs = grid_dirs[peak_ids]
        rng = np.random.default_rng(args.seed + n + 333)
        perm = rng.permutation(len(train_idx))
        n_val = max(1, int(round(0.1 * len(train_idx))))
        val_local = np.sort(perm[:n_val])
        train_local = np.sort(perm[n_val:])
        for k in [8, 16]:
            anchors = spherical_fps(peak_dirs, k, args.seed + n + k)
            run_dir = ensure_dir(out_dir / f"N{n}_K{k}")
            print(f"G3 sparse-vMF N={n} K={k}", flush=True)
            meta = train_sparse_vmf_candidate(
                coords=info.coords[train_idx],
                train_s=train_s,
                train_local=train_local,
                val_local=val_local,
                grid_dirs=grid_dirs,
                anchor_dirs=anchors,
                out_dir=run_dir,
                seed=args.seed + n + k * 100,
                max_steps=args.g3_steps,
                pixel_batch=args.pixel_batch,
                val_pixel_batch=args.val_pixel_batch,
                batch_size=min(args.batch_size, 64),
                force=args.force,
            )
            pred, alpha = predict_sparse_vmf(info.coords[test_idx], test_s, grid_dirs, meta, run_dir / "best_model.pt")
            metrics = metric_dict(test_s, pred, info.shape)
            mse_samples = np.mean((pred - test_s) ** 2, axis=1)
            np.savez_compressed(run_dir / "mse_samples.npz", mse=mse_samples, alpha=alpha)
            row = {
                "N": n,
                "K": k,
                "mse": metrics["mse"],
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "best_val_loss": meta["best_val_loss"],
                "best_step": meta["best_step"],
                "param_count": meta["param_count"],
                "alpha_p50": float(np.median(alpha)),
            }
            rows.append(row)
            results[f"N{n}_K{k}"] = {"metrics": metrics, "meta": meta}
    write_csv(out_dir / "g3_sparse_vmf_rows.csv", rows)
    result = {
        "note": "Lightweight direct angular vMF source model; it is a conditional M2 proxy, not the full three-stage curriculum.",
        "rows": rows,
        "results": results,
    }
    save_json(metrics_path, result)
    return result


def make_center_hole_split(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_test = int(round(0.2 * len(coords)))
    center = coords.mean(axis=0)
    dist = np.linalg.norm(coords - center[None, :], axis=1)
    test_idx = np.sort(np.argsort(dist)[:n_test])
    mask = np.ones(len(coords), dtype=bool)
    mask[test_idx] = False
    return np.where(mask)[0], test_idx


def run_stress_split(
    info,
    s_all: np.ndarray,
    name: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    m1_config: dict[str, Any],
    out_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    ensure_dir(out_dir)
    metrics_path = out_dir / "stress_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))["rows"]
    rank = min(64, len(train_idx))
    _, basis = compute_basis_cache(s_all, train_idx, out_dir / "basis", max_rank=rank)
    base = eval_nn_knn_with_samples(info.coords, s_all, train_idx, test_idx, basis[:, :rank], info.shape)
    rows = []
    for method in ["1-NN", "kNN-coef"]:
        m = base["metrics"][method]
        rows.append({"stress_split": name, "method": method, "N_train": int(len(train_idx)), "rank": rank, "mse": m["mse"], "psnr": m["psnr"], "ssim": m["ssim"]})

    m1_rank = min(int(m1_config["rank"]), basis.shape[1])
    freq_name = str(m1_config["freq_name"])
    freqs = M1_FREQ_GRID[freq_name]
    train_s = np.asarray(s_all[train_idx], dtype=np.float32)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    rng = np.random.default_rng(args.seed + 404)
    perm = rng.permutation(len(train_idx))
    n_val = max(1, int(round(0.1 * len(train_idx))))
    val_local = np.sort(perm[:n_val])
    train_local = np.sort(perm[n_val:])
    m1_dir = ensure_dir(out_dir / f"m1_r{m1_rank}_{freq_name}")
    meta = train_m1_candidate(
        coords=info.coords[train_idx],
        train_s=train_s,
        train_local=train_local,
        val_local=val_local,
        basis=basis[:, :m1_rank],
        out_dir=m1_dir,
        rank=m1_rank,
        freq_name=freq_name,
        freqs=freqs,
        scale_invariant=True,
        seed=args.seed + 777,
        max_steps=args.m1_steps,
        pixel_batch=args.pixel_batch,
        val_pixel_batch=args.val_pixel_batch,
        batch_size=args.batch_size,
        force=args.force,
    )
    pred, _ = predict_m1(info.coords[test_idx], test_s, basis[:, :m1_rank], meta, m1_dir / "best_model.pt")
    m = metric_dict(test_s, pred, info.shape)
    rows.append({"stress_split": name, "method": "M1", "N_train": int(len(train_idx)), "rank": m1_rank, "freq_name": freq_name, "mse": m["mse"], "psnr": m["psnr"], "ssim": m["ssim"]})
    save_json(metrics_path, {"rows": rows})
    return rows


def error_bins_for_size(out_dir: Path, n: int, distances_m: np.ndarray, method_mse: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    for i in range(len(BIN_EDGES_M) - 1):
        lo = BIN_EDGES_M[i]
        hi = BIN_EDGES_M[i + 1]
        mask = (distances_m >= lo) & (distances_m < hi)
        label = f"[{lo*100:.0f},{'inf' if math.isinf(hi) else f'{hi*100:.0f}'}) cm"
        for method, mse in method_mse.items():
            rows.append(
                {
                    "N": n,
                    "distance_bin": label,
                    "count": int(mask.sum()),
                    "method": method,
                    "mse": float(np.mean(mse[mask])) if mask.any() else float("nan"),
                }
            )
    write_csv(out_dir / f"error_bins_N{n}.csv", rows)
    return rows


def plot_main_curves(out_dir: Path, rows: list[dict[str, Any]], sampling_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["M1", "kNN-coef", "Tier0-old", "1-NN"]
    colors = {"M1": "#d62728", "kNN-coef": "#2ca02c", "Tier0-old": "#1f77b4", "1-NN": "#7f7f7f"}
    for metric, ylabel, yscale in [("mse", "MSE", "log"), ("ssim", "SSIM", "linear")]:
        fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=180)
        for method in methods:
            sub = sorted([r for r in rows if r["method"] == method], key=lambda r: r["N"])
            if not sub:
                continue
            ax.plot([r["N"] for r in sub], [r[metric] for r in sub], marker="o", linewidth=2.0, label=method, color=colors.get(method))
        ax.set_xscale("log", base=2)
        if yscale == "log":
            ax.set_yscale("log")
        ax.set_xlabel("FPS train samples N")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.35)
        ax.legend(frameon=False)
        text = "delta_test(m): " + ", ".join([f"{r['N']}:{r['delta_test_m']:.2f}" for r in sampling_rows])
        ax.text(0.01, -0.22, text, transform=ax.transAxes, fontsize=7, va="top")
        fig.tight_layout()
        fig.savefig(out_dir / f"g2_{metric}_vs_N.png", bbox_inches="tight")
        fig.savefig(out_dir / f"g2_{metric}_vs_N.pdf", bbox_inches="tight")
        plt.close(fig)


def plot_error_bins(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for n in [200, 800]:
        subn = [r for r in rows if int(r["N"]) == n]
        if not subn:
            continue
        labels = []
        for r in subn:
            if r["distance_bin"] not in labels:
                labels.append(r["distance_bin"])
        fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=180)
        for method in ["M1", "kNN-coef", "Tier0-old", "1-NN"]:
            vals = []
            for label in labels:
                mrows = [r for r in subn if r["method"] == method and r["distance_bin"] == label]
                vals.append(float(mrows[0]["mse"]) if mrows else np.nan)
            ax.plot(labels, vals, marker="o", linewidth=2, label=method)
        ax.set_yscale("log")
        ax.set_xlabel("test distance to nearest train sample")
        ax.set_ylabel("MSE")
        ax.grid(True, which="both", alpha=0.35)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"error_bins_N{n}.png", bbox_inches="tight")
        fig.savefig(out_dir / f"error_bins_N{n}.pdf", bbox_inches="tight")
        plt.close(fig)


def plot_sampling_audit(out_dir: Path, coords: np.ndarray, splits: dict[int, dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [n for n in [50, 200, 800, 4898] if n in splits]
    if not shown:
        shown = sorted(splits)[:4]
    fig, axes = plt.subplots(2, len(shown), figsize=(3.2 * len(shown), 6.0), dpi=180)
    if len(shown) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for col, n in enumerate(shown):
        split = splits[n]
        tr = split["train_idx"]
        te = split["test_idx"]
        axes[0, col].scatter(coords[te, 0], coords[te, 1], s=2, color="#bbbbbb", alpha=0.35, label="test")
        axes[0, col].scatter(coords[tr, 0], coords[tr, 1], s=8, color="#d62728", alpha=0.85, label="train")
        axes[0, col].set_title(f"N={n}, xy")
        axes[1, col].scatter(coords[te, 0], coords[te, 2], s=2, color="#bbbbbb", alpha=0.35)
        axes[1, col].scatter(coords[tr, 0], coords[tr, 2], s=8, color="#d62728", alpha=0.85)
        axes[1, col].set_title(f"N={n}, xz")
        for ax in axes[:, col]:
            ax.grid(True, alpha=0.25)
            ax.set_aspect("equal", adjustable="box")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "sampling_audit_scatter.png", bbox_inches="tight")
    fig.savefig(out_dir / "sampling_audit_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report4(
    out_dir: Path,
    sampling_rows: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    bin_rows: list[dict[str, Any]],
    g3: dict[str, Any] | None,
    stress_rows: list[dict[str, Any]],
) -> None:
    def fmt(x: Any) -> str:
        try:
            return f"{float(x):.6g}"
        except Exception:
            return str(x)

    m1_wins = []
    available_ns = sorted({int(r["N"]) for r in metric_rows})
    for n in available_ns:
        if n > 800:
            continue
        m1 = [r for r in metric_rows if r["N"] == n and r["method"] == "M1"]
        knn = [r for r in metric_rows if r["N"] == n and r["method"] == "kNN-coef"]
        if m1 and knn and m1[0]["mse"] < knn[0]["mse"]:
            m1_wins.append(n)
    g3_wins = []
    if g3 is not None:
        for row in g3.get("rows", []):
            n = int(row["N"])
            knn = [r for r in metric_rows if r["N"] == n and r["method"] == "kNN-coef"]
            if knn and float(row["mse"]) < float(knn[0]["mse"]):
                g3_wins.append((n, int(row["K"])))

    lines = ["# Round 4 Report: Sparse Uniform Sweet-Zone Scan\n"]
    lines.append("## Binary conclusion\n")
    lines.append(f"- M1 beats kNN-coef at some N<=800: **{bool(m1_wins)}**. Winning N: {m1_wins if m1_wins else 'none'}.")
    if g3 is None:
        lines.append("- G3/M2 branch: not triggered because M1 already crossed kNN-coef, or skipped by command-line option.")
    else:
        lines.append(f"- G3 sparse-vMF proxy beats kNN-coef: **{bool(g3_wins)}**. Winning (N,K): {g3_wins if g3_wins else 'none'}.")
        lines.append(f"- G3 note: {g3.get('note','')}")
    lines.append("\n## Sampling audit\n")
    lines.append("![](sampling_audit_scatter.png)\n")
    lines.append("| N | test count | delta_test (m) | delta_all (m) | delta_test / lambda | delta_test / (lambda/2) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in sampling_rows:
        lines.append(f"| {r['N']} | {r['n_test']} | {r['delta_test_m']:.4f} | {r['delta_all_m']:.4f} | {r['delta_test_over_lambda']:.3f} | {r['delta_test_over_half_lambda']:.3f} |")
    lines.append("\n## G2 main curves\n")
    lines.append("![](g2_mse_vs_N.png)\n")
    lines.append("![](g2_ssim_vs_N.png)\n")
    lines.append("| N | delta_test (m) | method | rank | freq | MSE | PSNR | SSIM |")
    lines.append("|---:|---:|---|---:|---|---:|---:|---:|")
    for r in metric_rows:
        lines.append(f"| {r['N']} | {r['delta_test_m']:.4f} | {r['method']} | {r.get('rank','')} | {r.get('freq_name','')} | {fmt(r['mse'])} | {fmt(r['psnr'])} | {fmt(r['ssim'])} |")
    lines.append("\n## Scale-invariant ablation\n")
    lines.append("| N | rank | freq | SI training | MSE | PSNR | SSIM | alpha p50 |")
    lines.append("|---:|---:|---|---|---:|---:|---:|---:|")
    for r in ablation_rows:
        lines.append(f"| {r['N']} | {r['rank']} | {r['freq_name']} | {r['scale_invariant_train']} | {fmt(r['mse'])} | {fmt(r['psnr'])} | {fmt(r['ssim'])} | {fmt(r['alpha_p50'])} |")
    lines.append("\n## Error bins\n")
    lines.append("![](error_bins_N200.png)\n")
    lines.append("![](error_bins_N800.png)\n")
    lines.append("| N | nearest-train distance bin | count | method | MSE |")
    lines.append("|---:|---|---:|---|---:|")
    for r in bin_rows:
        lines.append(f"| {r['N']} | {r['distance_bin']} | {r['count']} | {r['method']} | {fmt(r['mse'])} |")
    if g3 is not None:
        lines.append("\n## G3 conditional sparse-source branch\n")
        lines.append("| N | K | MSE | PSNR | SSIM | best step | params |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for r in g3.get("rows", []):
            lines.append(f"| {r['N']} | {r['K']} | {fmt(r['mse'])} | {fmt(r['psnr'])} | {fmt(r['ssim'])} | {r['best_step']} | {r['param_count']} |")
    lines.append("\n## G4 support-hole stress tests\n")
    lines.append("| split | method | train N | rank | freq | MSE | PSNR | SSIM |")
    lines.append("|---|---|---:|---:|---|---:|---:|---:|")
    for r in stress_rows:
        lines.append(f"| {r['stress_split']} | {r['method']} | {r['N_train']} | {r.get('rank','')} | {r.get('freq_name','')} | {fmt(r['mse'])} | {fmt(r['psnr'])} | {fmt(r['ssim'])} |")
    lines.append("\n## Discussion note\n")
    lines.append(
        "kNN-coef has an implicit coefficient-space local-smoothness prior, which is close to the M1 slow-field prior. "
        "On this small, quasi-2D, over-Nyquist dataset, nonparametric interpolation can remain extremely competitive. "
        "If neither M1 nor the sparse-source branch crosses kNN, the data geometry does not support a strong 'structure prior > interpolation' claim."
    )
    (out_dir / "report4.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("/home/xnchen/projects/GSRF-repro/src/data/rfid"))
    parser.add_argument("--stage1_out_dir", type=Path, default=Path("/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid/outputs"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid/outputs/round4"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test_count", type=int, default=1225)
    parser.add_argument("--sizes", type=str, default="50,100,200,400,800,1600,4898")
    parser.add_argument("--m1_steps", type=int, default=1800)
    parser.add_argument("--tier0_steps", type=int, default=2200)
    parser.add_argument("--g3_steps", type=int, default=1600)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--pixel_batch", type=int, default=4096)
    parser.add_argument("--val_pixel_batch", type=int, default=8192)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip_g3", action="store_true")
    parser.add_argument("--skip_g4", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    info = prepare_dataset(args.data_dir, args.stage1_out_dir, rebuild_matrix=False)
    s_all = open_matrix(info)

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    splits: dict[int, dict[str, Any]] = {}
    sampling_rows = []
    metric_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []

    for n in sizes:
        split = make_round4_split(info.coords, n, args.seed, args.test_count)
        splits[n] = split
        sampling_rows.append(
            {
                "N": int(n),
                "n_test": int(split["n_test"]),
                "delta_test_m": split["delta_test_m"],
                "delta_all_m": split["delta_all_m"],
                "delta_test_over_lambda": split["delta_test_m"] / LAMBDA_M,
                "delta_test_over_half_lambda": split["delta_test_m"] / HALF_LAMBDA_M,
            }
        )
        size_dir = ensure_dir(out_dir / f"N{n}")
        max_rank = min(64, int(split["n_train"]))
        print(f"Round4 N={n}: train={split['n_train']} test={split['n_test']} max_rank={max_rank}", flush=True)
        _, basis = compute_basis_cache(s_all, split["train_idx"], size_dir / "basis", max_rank=max_rank)

        base = eval_nn_knn_with_samples(info.coords, s_all, split["train_idx"], split["test_idx"], basis[:, :max_rank], info.shape)
        np.savez_compressed(size_dir / "baseline_mse_samples.npz", **base["mse_samples"], nn_distance_m=base["nn_distance_m"])
        for method in ["kNN-coef", "1-NN"]:
            m = base["metrics"][method]
            metric_rows.append(
                {
                    "N": n,
                    "delta_test_m": split["delta_test_m"],
                    "method": method,
                    "rank": max_rank,
                    "mse": m["mse"],
                    "psnr": m["psnr"],
                    "ssim": m["ssim"],
                }
            )

        m1 = run_m1_grid_for_size(info, s_all, split, basis, size_dir, args)
        m = m1["metrics"]
        selected = m1["selected"]
        metric_rows.append(
            {
                "N": n,
                "delta_test_m": split["delta_test_m"],
                "method": "M1",
                "rank": int(selected["rank"]),
                "freq_name": selected["freq_name"],
                "mse": m["mse"],
                "psnr": m["psnr"],
                "ssim": m["ssim"],
            }
        )
        ablation_rows.extend(run_m1_ablation(info, s_all, split, basis, selected, size_dir, args))

        tier0 = eval_tier0_for_size(info, s_all, split, basis, max_rank, size_dir / "tier0_old", args)
        metric_rows.append(
            {
                "N": n,
                "delta_test_m": split["delta_test_m"],
                "method": "Tier0-old",
                "rank": max_rank,
                "freq_name": "1-2-4-8-16",
                "mse": tier0["mse"],
                "psnr": tier0["psnr"],
                "ssim": tier0["ssim"],
            }
        )

        if n in [200, 800]:
            method_mse = {
                "1-NN": base["mse_samples"]["1-NN"],
                "kNN-coef": base["mse_samples"]["kNN-coef"],
                "M1": np.load(size_dir / "m1_selected_mse_samples.npz")["mse"],
                "Tier0-old": np.load(size_dir / "tier0_old" / "tier0_mse_samples.npz")["mse"],
            }
            bin_rows.extend(error_bins_for_size(size_dir, n, base["nn_distance_m"], method_mse))

        write_csv(out_dir / "sampling_audit_rows.csv", sampling_rows)
        write_csv(out_dir / "g2_metric_rows.csv", metric_rows)
        write_csv(out_dir / "m1_scale_ablation_rows.csv", ablation_rows)
        write_csv(out_dir / "error_bin_rows.csv", bin_rows)

    plot_sampling_audit(out_dir, info.coords, splits)
    plot_main_curves(out_dir, metric_rows, sampling_rows)
    plot_error_bins(out_dir, bin_rows)

    m1_wins = False
    for n in [50, 100, 200, 400, 800]:
        if n not in splits:
            continue
        m1 = [r for r in metric_rows if r["N"] == n and r["method"] == "M1"][0]
        knn = [r for r in metric_rows if r["N"] == n and r["method"] == "kNN-coef"][0]
        if float(m1["mse"]) < float(knn["mse"]):
            m1_wins = True
            break
    g3 = None
    if not m1_wins and not args.skip_g3 and 200 in splits and 800 in splits:
        g3 = run_g3_sparse_vmf(info, s_all, splits, ensure_dir(out_dir / "g3_sparse_vmf"), args)

    stress_rows: list[dict[str, Any]] = []
    if not args.skip_g4:
        preferred = 800 if 800 in splits else max(sizes)
        m1_config = [r for r in metric_rows if r["N"] == preferred and r["method"] == "M1"][0]
        hx_train, hx_test = split_spatial_block_high_x(info.coords)
        stress_rows.extend(run_stress_split(info, s_all, "high_x20", hx_train, hx_test, m1_config, ensure_dir(out_dir / "g4_high_x20"), args))
        ch_train, ch_test = make_center_hole_split(info.coords)
        stress_rows.extend(run_stress_split(info, s_all, "center_hole20", ch_train, ch_test, m1_config, ensure_dir(out_dir / "g4_center_hole20"), args))
        write_csv(out_dir / "g4_stress_rows.csv", stress_rows)

    write_report4(out_dir, sampling_rows, metric_rows, ablation_rows, bin_rows, g3, stress_rows)
    save_json(
        out_dir / "round4_summary.json",
        {
            "sampling_rows": sampling_rows,
            "metric_rows": metric_rows,
            "ablation_rows": ablation_rows,
            "bin_rows": bin_rows,
            "g3": g3,
            "stress_rows": stress_rows,
        },
    )
    print(f"Round4 done: {out_dir / 'report4.md'}", flush=True)


if __name__ == "__main__":
    main()

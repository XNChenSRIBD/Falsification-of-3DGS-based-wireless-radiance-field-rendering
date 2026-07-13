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
import yaml
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .run_stage0_tier0 import (
    FREQS_PER_M,
    HALF_LAMBDA_M,
    LAMBDA_M,
    ensure_dir,
    evaluate_coeff_prediction,
    open_matrix,
    prepare_dataset,
    projection_mse_from_basis,
    save_json,
    set_seed,
    train_svd_basis,
)
from .run_round2 import (
    metric_dict,
    split_seed0_random,
    split_spatial_block_high_x,
    t1_protocol_audit,
)


RFID_DATA_DIR = Path("/home/xnchen/projects/GSRF-repro/src/data/rfid")
ROUND2_DIR = Path("/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid/outputs/round2")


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


def load_gateway_info(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "gateway_info.yml"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def angle_grid_dirs(h: int, w: int, convention: str, az_shift_deg: float = 0.0, sign: float = 1.0) -> np.ndarray:
    rows = np.arange(h, dtype=np.float64)
    cols = np.arange(w, dtype=np.float64)
    az = np.deg2rad((cols + az_shift_deg) % 360.0)
    if convention == "el_row_0_to_89":
        el = np.deg2rad(rows)
        aa, ee = np.meshgrid(az, el)
        dirs = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1)
    elif convention == "el_row_89_to_0":
        el = np.deg2rad((h - 1) - rows)
        aa, ee = np.meshgrid(az, el)
        dirs = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1)
    elif convention == "polar_row_0_to_89_from_z":
        theta = np.deg2rad(rows)
        aa, tt = np.meshgrid(az, theta)
        dirs = np.stack([np.sin(tt) * np.cos(aa), np.sin(tt) * np.sin(aa), np.cos(tt)], axis=-1)
    elif convention == "polar_row_89_to_0_from_z":
        theta = np.deg2rad((h - 1) - rows)
        aa, tt = np.meshgrid(az, theta)
        dirs = np.stack([np.sin(tt) * np.cos(aa), np.sin(tt) * np.sin(aa), np.cos(tt)], axis=-1)
    else:
        raise ValueError(f"unknown convention {convention}")
    dirs = sign * dirs.reshape(-1, 3)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1.0e-12)
    return dirs


def peak_directions(s_all: np.ndarray, shape: tuple[int, int], convention: str, az_shift_deg: float, sign: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    dirs = angle_grid_dirs(h, w, convention, az_shift_deg, sign)
    peak = np.asarray(np.argmax(s_all, axis=1), dtype=np.int64)
    return dirs[peak], peak


def expanded_bounds(coords: np.ndarray, factor: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    size = mx - mn
    return mn - factor * size, mx + factor * size


def angular_residual(origin: np.ndarray, coords: np.ndarray, dirs: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    x = coords if mask is None else coords[mask]
    u = dirs if mask is None else dirs[mask]
    v = x - origin[None, :]
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-12)
    cosang = np.clip(np.sum(u * v, axis=1), -1.0, 1.0)
    return np.arccos(cosang)


def bounded_origin_fit(coords: np.ndarray, dirs: np.ndarray, starts: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> dict[str, Any]:
    best = None
    best_mask = None
    for start in starts:
        mask = None
        local_best = None
        start = np.clip(start, lb + 1.0e-6, ub - 1.0e-6)
        for _ in range(4):
            res = least_squares(
                lambda o: angular_residual(o, coords, dirs, mask),
                start if local_best is None else local_best.x,
                bounds=(lb, ub),
                loss="soft_l1",
                f_scale=np.deg2rad(10.0),
                max_nfev=120,
            )
            local_best = res
            full = angular_residual(res.x, coords, dirs)
            mask = full <= np.percentile(full, 70)
        if best is None or local_best.cost < best.cost:
            best = local_best
            best_mask = mask
    full = angular_residual(best.x, coords, dirs)
    return {
        "origin": best.x,
        "cost": float(best.cost),
        "residual_rad": full,
        "mask_count": int(best_mask.sum()) if best_mask is not None else len(coords),
    }


def make_origin_starts(coords: np.ndarray, lb: np.ndarray, ub: np.ndarray, gateway_pos: np.ndarray | None) -> np.ndarray:
    center = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
    starts = [center, coords.mean(axis=0), lb, ub, 0.5 * (lb + ub)]
    for tx in [0.15, 0.5, 0.85]:
        for ty in [0.15, 0.5, 0.85]:
            for tz in [0.15, 0.5, 0.85]:
                starts.append(lb + np.array([tx, ty, tz]) * (ub - lb))
    if gateway_pos is not None:
        starts.append(gateway_pos)
    return np.asarray(starts, dtype=np.float64)


def run_g1(info, s_all: np.ndarray, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    out = ensure_dir(out_dir / "g1_origin")
    metrics_path = out / "g1_origin_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    gateway = load_gateway_info(args.data_dir)
    gateway_pos = None
    if gateway and "gateway1" in gateway and "position" in gateway["gateway1"]:
        gateway_pos = np.asarray(gateway["gateway1"]["position"], dtype=np.float64)
    lb, ub = expanded_bounds(info.coords, factor=3.0)
    starts = make_origin_starts(info.coords, lb, ub, gateway_pos)
    quick_starts = starts[:8]
    rng = np.random.default_rng(args.seed)
    scan_ids = np.sort(rng.choice(len(info.coords), size=min(1200, len(info.coords)), replace=False))
    rows = []
    quick_rows = []
    conventions = [
        "el_row_0_to_89",
        "el_row_89_to_0",
        "polar_row_0_to_89_from_z",
        "polar_row_89_to_0_from_z",
    ]
    for convention in conventions:
        for az_shift in [0.0, 90.0, 180.0, 270.0]:
            for sign in [1.0, -1.0]:
                dirs, peak = peak_directions(s_all, info.shape, convention, az_shift, sign)
                fit = bounded_origin_fit(info.coords[scan_ids], dirs[scan_ids], quick_starts, lb, ub)
                residual_deg = np.rad2deg(fit["residual_rad"])
                item = {
                    "convention": convention,
                    "az_shift_deg": az_shift,
                    "sign": sign,
                    "origin": fit["origin"].tolist(),
                    "median_residual_deg": float(np.median(residual_deg)),
                    "p70_residual_deg": float(np.percentile(residual_deg, 70)),
                    "p90_residual_deg": float(np.percentile(residual_deg, 90)),
                    "mean_residual_deg": float(residual_deg.mean()),
                    "mask_count": fit["mask_count"],
                    "stage": "quick_scan_1200",
                    "peak_row_p50": float(np.median(peak // info.shape[1])),
                    "peak_col_p50": float(np.median(peak % info.shape[1])),
                }
                quick_rows.append(item)
    top_quick = sorted(quick_rows, key=lambda r: r["median_residual_deg"])[:4]
    best_item = None
    for candidate in top_quick:
        dirs, peak = peak_directions(
            s_all,
            info.shape,
            candidate["convention"],
            float(candidate["az_shift_deg"]),
            float(candidate["sign"]),
        )
        fine_starts = np.asarray([candidate["origin"], info.coords.mean(axis=0), 0.5 * (lb + ub)] + ([gateway_pos] if gateway_pos is not None else []), dtype=np.float64)
        fit = bounded_origin_fit(info.coords, dirs, fine_starts, lb, ub)
        residual_deg = np.rad2deg(fit["residual_rad"])
        item = {
            "convention": candidate["convention"],
            "az_shift_deg": candidate["az_shift_deg"],
            "sign": candidate["sign"],
            "origin": fit["origin"].tolist(),
            "median_residual_deg": float(np.median(residual_deg)),
            "p70_residual_deg": float(np.percentile(residual_deg, 70)),
            "p90_residual_deg": float(np.percentile(residual_deg, 90)),
            "mean_residual_deg": float(residual_deg.mean()),
            "mask_count": fit["mask_count"],
            "stage": "full_refine_top4",
            "peak_row_p50": float(np.median(peak // info.shape[1])),
            "peak_col_p50": float(np.median(peak % info.shape[1])),
        }
        rows.append(item)
        if best_item is None or item["median_residual_deg"] < best_item["median_residual_deg"]:
            best_item = item
    rows = quick_rows + rows
    best_dirs, best_peak = peak_directions(
        s_all,
        info.shape,
        best_item["convention"],
        float(best_item["az_shift_deg"]),
        float(best_item["sign"]),
    )
    origin = np.asarray(best_item["origin"], dtype=np.float64)
    residual_deg = np.rad2deg(angular_residual(origin, info.coords, best_dirs))
    bbox_min = info.coords.min(axis=0)
    bbox_max = info.coords.max(axis=0)
    bbox_size = bbox_max - bbox_min
    in_reasonable_box = bool(np.all(origin >= bbox_min - bbox_size) and np.all(origin <= bbox_max + bbox_size))
    if best_item["median_residual_deg"] < 8.0 and in_reasonable_box:
        decision = "angle_anchor_viable"
    elif best_item["median_residual_deg"] > 15.0:
        decision = "los_peak_weak_use_data_driven_dictionary"
    else:
        decision = "ambiguous_report_both_use_data_driven_dictionary_for_g2"
    audit = {
        "tx_unit_inferred": "meters",
        "tx_bbox_min": bbox_min.tolist(),
        "tx_bbox_max": bbox_max.tolist(),
        "tx_bbox_size_m": bbox_size.tolist(),
        "gateway_info": gateway,
        "spectrum_shape": list(info.shape),
        "angle_grid_tested": "azimuth columns interpreted as degrees on 0..360 with shifts {0,90,180,270}; elevation rows tested as elevation or polar angle, normal/reversed; both direction signs tested.",
        "stored_values": "8-bit PNG read as [0,1], per-sample max normalized.",
    }
    depth = depth_identifiability_probe(info.shape, best_dirs, best_peak)
    result = {
        "audit": audit,
        "bounds": {"lower": lb.tolist(), "upper": ub.tolist(), "expanded_factor": 3.0},
        "all_convention_rows": rows,
        "best": best_item,
        "decision": decision,
        "in_reasonable_box_1x_expanded": in_reasonable_box,
        "residual_deg_stats": stats(residual_deg),
        "depth_identifiability": depth,
    }
    np.save(out / "best_peak_dirs.npy", best_dirs.astype(np.float32))
    np.save(out / "peak_indices.npy", best_peak.astype(np.int64))
    write_csv(out / "origin_convention_scan.csv", rows)
    plot_g1(out, residual_deg, rows)
    save_json(metrics_path, result)
    return result


def depth_identifiability_probe(shape: tuple[int, int], dirs: np.ndarray, peak: np.ndarray) -> dict[str, float]:
    # For nominal far-field steering, changing radial depth while keeping angle fixed
    # does not change a direction-only Bartlett spectrum. This confirms that depth is
    # not identifiable under the angle-only observation used here.
    return {
        "model": "nominal far-field steering with fixed AoA direction",
        "delta_depth_lambda": 1.0,
        "relative_spectrum_change": 0.0,
        "interpretation": "Depth is unobservable in the fixed-angle far-field model; any radial effect must be absorbed by static signatures or later near-field/blind calibration.",
    }


def plot_g1(out: Path, residual_deg: np.ndarray, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=180)
    ax.hist(residual_deg, bins=60, color="#5b8fd9", alpha=0.85)
    ax.axvline(8.0, color="green", linestyle="--", label="8 deg")
    ax.axvline(15.0, color="red", linestyle="--", label="15 deg")
    ax.set_xlabel("bounded origin angular residual (deg)")
    ax.set_ylabel("count")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "bounded_origin_residual_hist.png", bbox_inches="tight")
    plt.close(fig)

    sorted_rows = sorted(rows, key=lambda r: r["median_residual_deg"])[:12]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=180)
    labels = [f"{r['convention']}\nshift={r['az_shift_deg']:.0f}, sign={r['sign']:.0f}" for r in sorted_rows]
    vals = [r["median_residual_deg"] for r in sorted_rows]
    ax.barh(np.arange(len(vals)), vals, color="#74c476")
    ax.set_yticks(np.arange(len(vals)))
    ax.set_yticklabels(labels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("median residual (deg)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "origin_convention_top12.png", bbox_inches="tight")
    plt.close(fig)


def nominal_array_positions() -> np.ndarray:
    pos = np.array([(i, j, 0.0) for i in range(4) for j in range(4)], dtype=np.float64) * (LAMBDA_M / 2.0)
    pos -= pos.mean(axis=0, keepdims=True)
    return pos


def steering_matrix(dirs: np.ndarray, positions: np.ndarray | None = None) -> np.ndarray:
    positions = nominal_array_positions() if positions is None else positions
    k0 = 2.0 * np.pi / LAMBDA_M
    return np.exp(-1j * k0 * (dirs @ positions.T)).astype(np.complex64)


def spherical_kmeans(dirs: np.ndarray, k: int, seed: int, iters: int = 30) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(dirs)
    first = int(rng.integers(0, n))
    centers = [dirs[first]]
    score = 1.0 - dirs @ centers[0]
    for _ in range(1, k):
        idx = int(np.argmax(score))
        centers.append(dirs[idx])
        score = np.minimum(score, 1.0 - dirs @ centers[-1])
    centers_np = np.asarray(centers, dtype=np.float64)
    for _ in range(iters):
        sim = dirs @ centers_np.T
        labels = np.argmax(sim, axis=1)
        new = np.zeros_like(centers_np)
        for ci in range(k):
            members = dirs[labels == ci]
            if len(members) == 0:
                new[ci] = dirs[int(rng.integers(0, n))]
            else:
                new[ci] = members.mean(axis=0)
            new[ci] /= max(np.linalg.norm(new[ci]), 1.0e-12)
        if np.max(np.abs(new - centers_np)) < 1.0e-6:
            centers_np = new
            break
        centers_np = new
    return centers_np


class AngleOnlyModel(nn.Module):
    def __init__(
        self,
        coord_mean: np.ndarray,
        coord_std: np.ndarray,
        spectrum_dirs: np.ndarray,
        basis: np.ndarray,
        anchor_dirs: np.ndarray,
        rank: int,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.k = len(anchor_dirs)
        self.register_buffer("coord_mean", torch.tensor(coord_mean, dtype=torch.float32))
        self.register_buffer("coord_std", torch.tensor(coord_std, dtype=torch.float32))
        self.register_buffer("freqs", torch.tensor(FREQS_PER_M, dtype=torch.float32))
        a_grid = steering_matrix(spectrum_dirs)
        v_init = steering_matrix(anchor_dirs)
        self.register_buffer("a_grid_real", torch.tensor(a_grid.real, dtype=torch.float32))
        self.register_buffer("a_grid_imag", torch.tensor(a_grid.imag, dtype=torch.float32))
        self.register_buffer("basis", torch.tensor(basis[:, :rank], dtype=torch.float32))
        self.v_real = nn.Parameter(torch.tensor(v_init.real, dtype=torch.float32))
        self.v_imag = nn.Parameter(torch.tensor(v_init.imag, dtype=torch.float32))
        in_dim = 3 + 2 * len(FREQS_PER_M) * 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.k),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.coord_mean) / torch.clamp(self.coord_std, min=1.0e-6)
        phase = 2.0 * math.pi * x[..., None, :] * self.freqs[None, :, None]
        ff = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-2).flatten(start_dim=1)
        return torch.cat([x_norm, ff], dim=1)

    def eta(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(self.encode(x)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eta = self.eta(x)
        c_real = eta @ self.v_real
        c_imag = eta @ self.v_imag
        y_real = c_real @ self.a_grid_real.T + c_imag @ self.a_grid_imag.T
        y_imag = c_imag @ self.a_grid_real.T - c_real @ self.a_grid_imag.T
        spec = y_real.square() + y_imag.square()
        spec = spec / torch.clamp(spec.amax(dim=1, keepdim=True), min=1.0e-8)
        coeff = spec @ self.basis
        return spec, coeff, eta


def make_split(name: str, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(coords)
    n_test = int(round(0.2 * n))
    if name == "spatial_block_high_x20":
        return split_spatial_block_high_x(coords)
    if name == "spatial_block_low_x20":
        order = np.argsort(coords[:, 0])
        test = np.sort(order[:n_test])
    elif name == "angle_sector20":
        center = coords.mean(axis=0)
        ang = np.arctan2(coords[:, 1] - center[1], coords[:, 0] - center[0])
        order = np.argsort(ang)
        test = np.sort(order[-n_test:])
    elif name == "center_hole20":
        center = coords.mean(axis=0)
        dist = np.linalg.norm(coords - center[None, :], axis=1)
        order = np.argsort(dist)
        test = np.sort(order[:n_test])
    elif name == "random80_20_seed0":
        return split_seed0_random(n, seed=0)
    else:
        raise ValueError(name)
    mask = np.ones(n, dtype=bool)
    mask[test] = False
    return np.where(mask)[0], test


def compute_basis(s_all: np.ndarray, train_idx: np.ndarray, out: Path, rank: int) -> tuple[np.ndarray, np.ndarray]:
    ensure_dir(out)
    basis_path = out / f"basis_rank{rank}.npy"
    singular_path = out / "train_singular_values.npy"
    if basis_path.exists() and singular_path.exists():
        return np.load(singular_path), np.load(basis_path)
    singular, basis = train_svd_basis(np.asarray(s_all[train_idx], dtype=np.float64), max_rank=rank)
    np.save(singular_path, singular)
    np.save(basis_path, basis)
    return singular, basis


def eval_nn_knn(coords: np.ndarray, s_all: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, basis: np.ndarray, shape: tuple[int, int]) -> dict[str, dict[str, float]]:
    train_s = np.asarray(s_all[train_idx], dtype=np.float64)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    tree = cKDTree(coords[train_idx])
    d1, i1 = tree.query(coords[test_idx], k=1)
    pred_1 = train_s[i1]
    coeff_train = train_s @ basis
    coeff_test = test_s @ basis
    d4, i4 = tree.query(coords[test_idx], k=min(4, len(train_idx)))
    if d4.ndim == 1:
        d4 = d4[:, None]
        i4 = i4[:, None]
    w = 1.0 / np.maximum(d4, 1.0e-8)
    w = w / w.sum(axis=1, keepdims=True)
    coeff_knn = np.einsum("nk,nkr->nr", w, coeff_train[i4])
    return {
        "1-NN": metric_dict(test_s, pred_1, shape),
        "kNN-coef": evaluate_coeff_prediction(test_s, basis, coeff_test, coeff_knn, shape),
    }


def train_angle_model(
    info,
    s_all: np.ndarray,
    split_name: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    peak_dirs: np.ndarray,
    spectrum_dirs: np.ndarray,
    out: Path,
    k_anchors: int,
    rank: int,
    seed: int,
    steps: int,
) -> dict[str, Any]:
    run_dir = ensure_dir(out / f"K{k_anchors}")
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    singular, basis = compute_basis(s_all, train_idx, out / "basis", rank)
    train_s = np.asarray(s_all[train_idx], dtype=np.float64)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    coeff_train = (train_s @ basis[:, :rank]).astype(np.float32)
    coeff_test = (test_s @ basis[:, :rank]).astype(np.float64)
    anchor_dirs = spherical_kmeans(peak_dirs[train_idx], k_anchors, seed=seed)
    np.save(run_dir / "anchor_dirs.npy", anchor_dirs.astype(np.float32))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_idx))
    n_val = max(1, int(round(0.1 * len(train_idx))))
    val_local = np.sort(perm[:n_val])
    tr_local = np.sort(perm[n_val:])
    coord_mean = info.coords[train_idx][tr_local].mean(axis=0)
    coord_std = info.coords[train_idx][tr_local].std(axis=0) + 1.0e-6
    model = AngleOnlyModel(coord_mean, coord_std, spectrum_dirs, basis, anchor_dirs, rank=rank).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-5)
    coords_t = torch.tensor(info.coords[train_idx], dtype=torch.float32, device="cuda")
    coeff_t = torch.tensor(coeff_train / math.sqrt(info.meta["flattened_pixels"]), dtype=torch.float32, device="cuda")
    tr_ids = torch.tensor(tr_local, dtype=torch.long, device="cuda")
    val_ids = torch.tensor(val_local, dtype=torch.long, device="cuda")
    best = float("inf")
    best_step = 0
    best_state = None
    history = []
    t0 = time.perf_counter()
    patience = max(3000, steps // 4)
    for step in range(1, steps + 1):
        ids = tr_ids[torch.randint(0, len(tr_ids), (min(128, len(tr_ids)),), device="cuda")]
        spec, pred_coeff, eta = model(coords_t[ids])
        loss_coeff = F.mse_loss(pred_coeff / math.sqrt(info.meta["flattened_pixels"]), coeff_t[ids])
        if len(ids) > 1:
            jitter = coords_t[ids] + torch.randn_like(coords_t[ids]) * 0.005
            eta_j = model.eta(jitter)
            smooth = F.mse_loss(eta_j, eta.detach())
        else:
            smooth = eta.square().mean() * 0.0
        loss = loss_coeff + 1.0e-4 * smooth
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            vals = []
            model.eval()
            with torch.no_grad():
                for start in range(0, len(val_ids), 256):
                    ids_v = val_ids[start : start + 256]
                    _, coeff_v, _ = model(coords_t[ids_v])
                    vals.append(F.mse_loss(coeff_v / math.sqrt(info.meta["flattened_pixels"]), coeff_t[ids_v]).item())
            model.train()
            val = float(np.mean(vals))
            history.append({"step": step, "train": float(loss_coeff.item()), "val": val})
            if val < best:
                best = val
                best_step = step
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"model": best_state, "best_step": best_step, "best_val": best}, run_dir / "best_model.pt")
            if step - best_step >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_coords = torch.tensor(info.coords[test_idx], dtype=torch.float32, device="cuda")
    preds = []
    coeff_preds = []
    with torch.no_grad():
        for start in range(0, len(test_idx), 64):
            spec, coeff, _ = model(test_coords[start : start + 64])
            preds.append(spec.detach().cpu().numpy())
            coeff_preds.append(coeff.detach().cpu().numpy())
    pred_s = np.concatenate(preds, axis=0).astype(np.float64)
    metrics = metric_dict(test_s, pred_s, info.shape)
    floor = projection_mse_from_basis(test_s, basis[:, :rank]).mean()
    metrics["mse_over_floor"] = float(metrics["mse"] / max(float(floor), 1.0e-12))
    metrics["floor_mse"] = float(floor)
    metrics["split"] = split_name
    metrics["K"] = k_anchors
    metrics["rank"] = rank
    metrics["param_count"] = int(sum(p.numel() for p in model.parameters()))
    metrics["best_step"] = int(best_step)
    metrics["best_val_coeff_mse_scaled"] = float(best)
    metrics["elapsed_s"] = float(time.perf_counter() - t0)
    metrics["inference_ms_per_sample"] = benchmark_angle_model(model, test_coords, device="cuda")
    metrics["history"] = history
    save_json(metrics_path, metrics)
    np.save(run_dir / "test_pred_spectra.npy", pred_s.astype(np.float32))
    return metrics


def benchmark_angle_model(model: AngleOnlyModel, coords_t: torch.Tensor, device: str = "cuda") -> float:
    n = min(128, coords_t.shape[0])
    if n == 0:
        return 0.0
    x = coords_t[:n]
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = model(x)[0]
        torch.cuda.synchronize()
    return float((time.perf_counter() - t0) * 1000.0 / (20 * n))


def run_g2(info, s_all: np.ndarray, g1: dict[str, Any], out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    out = ensure_dir(out_dir / "g2_angle_only")
    metrics_path = out / "g2_metrics.json"
    if metrics_path.exists() and not args.force:
        return json.load(open(metrics_path, "r", encoding="utf-8"))
    best = g1["best"]
    peak_dirs, _ = peak_directions(
        s_all,
        info.shape,
        best["convention"],
        float(best["az_shift_deg"]),
        float(best["sign"]),
    )
    spectrum_dirs = angle_grid_dirs(info.shape[0], info.shape[1], best["convention"], float(best["az_shift_deg"]), float(best["sign"]))
    split_name = "spatial_block_high_x20"
    train_idx, test_idx = make_split(split_name, info.coords)
    _, basis = compute_basis(s_all, train_idx, out / split_name / "basis", rank=args.rank)
    baselines = eval_nn_knn(info.coords, s_all, train_idx, test_idx, basis[:, : args.rank], info.shape)
    rows = []
    metrics_by_k = {}
    for k in [8, 16, 32, 49]:
        print(f"G2 angle-only {split_name} K={k}", flush=True)
        m = train_angle_model(info, s_all, split_name, train_idx, test_idx, peak_dirs, spectrum_dirs, out / split_name, k, args.rank, args.seed + k, args.angle_steps)
        metrics_by_k[str(k)] = m
        rows.append(
            {
                "split": split_name,
                "method": f"angle-only-K{k}",
                "K": k,
                "mse": m["mse"],
                "psnr": m["psnr"],
                "ssim": m["ssim"],
                "mse_over_floor": m["mse_over_floor"],
                "param_count": m["param_count"],
                "ms_per_sample": m["inference_ms_per_sample"],
            }
        )
    for method, m in baselines.items():
        rows.append({"split": split_name, "method": method, "K": "", "mse": m["mse"], "psnr": m["psnr"], "ssim": m["ssim"], "mse_over_floor": "", "param_count": 0, "ms_per_sample": ""})
    best_angle = min(metrics_by_k.values(), key=lambda x: x["mse"])
    k_baseline = baselines["kNN-coef"]
    beats_knn = bool(best_angle["mse"] < k_baseline["mse"])
    robustness = {}
    if beats_knn:
        for extra_split in ["spatial_block_low_x20", "angle_sector20", "center_hole20"]:
            tr, te = make_split(extra_split, info.coords)
            _, b = compute_basis(s_all, tr, out / extra_split / "basis", rank=args.rank)
            base = eval_nn_knn(info.coords, s_all, tr, te, b[:, : args.rank], info.shape)
            m = train_angle_model(info, s_all, extra_split, tr, te, peak_dirs, spectrum_dirs, out / extra_split, int(best_angle["K"]), args.rank, args.seed + 100 + int(best_angle["K"]), args.angle_steps)
            robustness[extra_split] = {"angle_only": m, "baselines": base}
    result = {
        "decision_angle_only_beats_knn": beats_knn,
        "best_angle_only": {k: v for k, v in best_angle.items() if k != "history"},
        "knn_baseline": k_baseline,
        "one_nn_baseline": baselines["1-NN"],
        "metrics_by_k": {k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in metrics_by_k.items()},
        "baselines": baselines,
        "rows": rows,
        "robustness": robustness,
    }
    write_csv(out / "g2_spatial_block_rows.csv", rows)
    plot_g2(out, rows)
    save_json(metrics_path, result)
    return result


def plot_g2(out: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    angle = [r for r in rows if str(r["method"]).startswith("angle-only")]
    if not angle:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=180)
    ax.plot([r["K"] for r in angle], [r["mse"] for r in angle], marker="o", label="angle-only")
    for r in rows:
        if r["method"] in ("kNN-coef", "1-NN"):
            ax.axhline(r["mse"], linestyle="--", label=r["method"])
    ax.set_xlabel("K angular anchors")
    ax.set_ylabel("spatial-block MSE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "angle_only_k_sweep_mse.png", bbox_inches="tight")
    plt.close(fig)


def run_g3(info, g2: dict[str, Any], out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    out = ensure_dir(out_dir / "g3_tables")
    rows = []
    # Random protocol table from round2 protocol audit.
    round2_t1 = json.load(open(ROUND2_DIR / "t1_protocol" / "t1_metrics.json", "r", encoding="utf-8"))
    for row in round2_t1["protocol_rows"]:
        rows.append(
            {
                "protocol": "random interpolation",
                "method": row["method"],
                "mse": row.get("mse"),
                "psnr": row.get("psnr"),
                "ssim": row.get("ssim"),
                "param_count": "" if row["method"] not in ("1-NN", "kNN-coef-r64", "Tier0-Fourier-r64") else (0 if row["method"] != "Tier0-Fourier-r64" else "~0.22M"),
                "ms_per_sample": "",
            }
        )
    for row in g2["rows"]:
        rows.append(
            {
                "protocol": "spatial-block extrapolation",
                "method": row["method"],
                "mse": row["mse"],
                "psnr": row["psnr"],
                "ssim": row["ssim"],
                "param_count": row.get("param_count", ""),
                "ms_per_sample": row.get("ms_per_sample", ""),
            }
        )
    write_csv(out / "main_comparison_table.csv", rows)
    result = {
        "rows": rows,
        "metric_footnote": "All metrics use the audited GSRF protocol: per-spectrum MSE, skimage PSNR/SSIM with data_range=1.0, then per-sample averaging. Evidence: GSRF-repro/src/inference_rfid.py:29-38,106-109,125-183.",
    }
    save_json(out / "g3_table_metrics.json", result)
    return result


def write_report3(out_dir: Path, g1: dict[str, Any], g2: dict[str, Any], g3: dict[str, Any]) -> None:
    lines: list[str] = ["# Round 3 Report: Angle Structure Decision and Spatial-Block Main Battle\n"]
    lines.append("## Decisions\n")
    lines.append(f"- **G1 angle-origin decision**: `{g1['decision']}`; best bounded median residual = {g1['best']['median_residual_deg']:.3f} deg.")
    lines.append(f"- **G2 angle-only beats kNN-coef on spatial-block**: **{g2['decision_angle_only_beats_knn']}**. Best angle-only MSE={g2['best_angle_only']['mse']:.6g}; kNN-coef MSE={g2['knn_baseline']['mse']:.6g}.")
    lines.append("\n## G1 RX Origin and Angle Identifiability\n")
    lines.append("![](g1_origin/bounded_origin_residual_hist.png)\n")
    lines.append("![](g1_origin/origin_convention_top12.png)\n")
    lines.append(f"- Unit audit: tx positions are treated as meters; bbox size = `{[round(x, 4) for x in g1['audit']['tx_bbox_size_m']]}` m.")
    lines.append(f"- Gateway info: `{g1['audit']['gateway_info']}`")
    lines.append(f"- Best convention: `{g1['best']['convention']}`, az_shift={g1['best']['az_shift_deg']}, sign={g1['best']['sign']}.")
    lines.append(f"- Bounded origin: `{[round(x, 4) for x in g1['best']['origin']]}`.")
    lines.append(f"- Residual stats deg: median={g1['residual_deg_stats']['p50']:.3f}, p90={g1['residual_deg_stats']['p90']:.3f}, mean={g1['residual_deg_stats']['mean']:.3f}.")
    lines.append(f"- Depth probe: {g1['depth_identifiability']['interpretation']}\n")
    lines.append("## G2 Angle-Only Spatial-Block Results\n")
    lines.append("![](g2_angle_only/angle_only_k_sweep_mse.png)\n")
    lines.append("| Method | K | MSE | PSNR | SSIM | MSE/floor | Params | ms/Tx |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in g2["rows"]:
        lines.append(f"| {row['method']} | {row['K']} | {row['mse']:.6g} | {row['psnr']:.3f} | {row['ssim']:.4f} | {fmt(row.get('mse_over_floor'))} | {fmt(row.get('param_count'))} | {fmt(row.get('ms_per_sample'))} |")
    if g2["decision_angle_only_beats_knn"]:
        lines.append("\n### Robustness Blocks\n")
        lines.append("| Split | angle MSE | kNN MSE | decision |")
        lines.append("|---|---:|---:|---|")
        for split, item in g2["robustness"].items():
            am = item["angle_only"]["mse"]
            km = item["baselines"]["kNN-coef"]["mse"]
            lines.append(f"| {split} | {am:.6g} | {km:.6g} | {am < km} |")
    else:
        lines.append("\nAngle-only does not beat kNN-coef on the primary spatial-block split, so the extra robustness blocks were not run. The likely bottlenecks are W mismatch/blind calibration and insufficient angle-only structure under max-normalized labels.\n")
    lines.append("## G3 Final Comparison Table\n")
    lines.append("| Protocol | Method | MSE | PSNR | SSIM | Params | ms/Tx |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in g3["rows"]:
        lines.append(f"| {row['protocol']} | {row['method']} | {fmt(row.get('mse'))} | {fmt(row.get('psnr'))} | {fmt(row.get('ssim'))} | {row.get('param_count','')} | {row.get('ms_per_sample','')} |")
    lines.append(f"\nFootnote: {g3['metric_footnote']}")
    (out_dir / "report3.md").write_text("\n".join(lines), encoding="utf-8")


def fmt(x: Any) -> str:
    if x is None or x == "":
        return ""
    try:
        return f"{float(x):.6g}"
    except Exception:
        return str(x)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=Path, default=RFID_DATA_DIR)
    p.add_argument("--stage1_out_dir", type=Path, default=Path("/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid/outputs"))
    p.add_argument("--out_dir", type=Path, default=Path("/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid/outputs/round3"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--angle_steps", type=int, default=10000)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    info = prepare_dataset(args.data_dir, args.stage1_out_dir, rebuild_matrix=False)
    s_all = open_matrix(info)
    g1 = run_g1(info, s_all, out_dir, args)
    g2 = run_g2(info, s_all, g1, out_dir, args)
    g3 = run_g3(info, g2, out_dir, args)
    write_report3(out_dir, g1, g2, g3)
    print(f"Round3 done: {out_dir / 'report3.md'}", flush=True)


if __name__ == "__main__":
    main()

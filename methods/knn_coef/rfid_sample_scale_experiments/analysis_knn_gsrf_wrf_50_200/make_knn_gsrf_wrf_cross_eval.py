from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = Path("/home/xnchen/projects/rfid_sample_scale_experiments")
DOF_ROOT = Path("/home/xnchen/projects/dof_stage0_tier0_nerf2_rfid")
OUT = ROOT / "analysis_knn_gsrf_wrf_50_200"
DATA_DIR = Path("/home/xnchen/projects/GSRF-repro/src/data/rfid")

sys.path.insert(0, str(DOF_ROOT))
from src.run_stage0_tier0 import open_matrix, prepare_dataset, train_svd_basis  # noqa: E402


TAGS = {"k0050": 50, "k0200": 200}
METHODS = ["KNN-COEF", "WRF-GS+", "GSRF"]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def load_index(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.int64).reshape(-1)


def load_csv_metric(path: Path, preferred: list[str]) -> np.ndarray:
    arr = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    names = {name.lower(): name for name in arr.dtype.names}
    for key in preferred:
        if key.lower() in names:
            return np.asarray(arr[names[key.lower()]], dtype=np.float64)
    raise KeyError(f"None of {preferred} found in {path}; columns={arr.dtype.names}")


def write_metric_csv(path: Path, metrics: dict[str, np.ndarray]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "mse", "psnr_db", "ssim"])
        n = len(next(iter(metrics.values())))
        for i in range(n):
            writer.writerow([i, metrics["mse"][i], metrics["psnr"][i], metrics["ssim"][i]])


def compute_knn_for_tag(info, s_all, tag: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    split_dir = ROOT / "data" / "pe_gsrf" / tag
    train_idx = load_index(split_dir / "train_index.txt")
    test_idx = load_index(split_dir / "test_index.txt")
    rank = min(64, len(train_idx))
    out_dir = ensure_dir(OUT / "knn_coef" / tag)
    metrics_path = out_dir / "per_sample_metrics.csv"
    summary_path = out_dir / "summary.json"
    timing_path = out_dir / "single_tx_timing.json"

    train_s = np.asarray(s_all[train_idx], dtype=np.float64)
    test_s = np.asarray(s_all[test_idx], dtype=np.float64)
    singular, basis = train_svd_basis(train_s, max_rank=rank)
    tree = cKDTree(info.coords[train_idx])
    coeff_train = train_s @ basis

    d4, i4 = tree.query(info.coords[test_idx], k=min(4, len(train_idx)))
    if d4.ndim == 1:
        d4 = d4[:, None]
        i4 = i4[:, None]
    weights = 1.0 / np.maximum(d4, 1.0e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    coeff = np.einsum("nk,nkr->nr", weights, coeff_train[i4])
    pred = coeff @ basis.T

    shape = info.shape
    mse = np.mean((pred - test_s) ** 2, axis=1)
    psnr = np.asarray(
        [
            peak_signal_noise_ratio(test_s[i].reshape(shape), pred[i].reshape(shape), data_range=1.0)
            for i in range(len(test_idx))
        ],
        dtype=np.float64,
    )
    ssim = np.asarray(
        [
            structural_similarity(test_s[i].reshape(shape), pred[i].reshape(shape), data_range=1.0)
            for i in range(len(test_idx))
        ],
        dtype=np.float64,
    )
    per = {"mse": mse, "psnr": psnr, "ssim": ssim}
    write_metric_csv(metrics_path, per)

    # Single-Tx timing: precomputed basis/tree/coefficients, one query plus canvas reconstruction.
    sample_x = info.coords[test_idx[0]]

    def render_one() -> np.ndarray:
        d, idx = tree.query(sample_x, k=min(4, len(train_idx)))
        d = np.asarray(d, dtype=np.float64).reshape(-1)
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        w = 1.0 / np.maximum(d, 1.0e-8)
        w = w / w.sum()
        c = np.sum(coeff_train[idx] * w[:, None], axis=0)
        return c @ basis.T

    for _ in range(50):
        render_one()
    repeats = 1000
    t0 = time.perf_counter()
    for _ in range(repeats):
        render_one()
    elapsed = time.perf_counter() - t0
    timing = {
        "method": "KNN-COEF",
        "tag": tag,
        "rank": int(rank),
        "num_train": int(len(train_idx)),
        "num_test": int(len(test_idx)),
        "k_neighbors": int(min(4, len(train_idx))),
        "output_shape_hw": list(shape),
        "warmup": 50,
        "repeats": repeats,
        "cpu_wall_ms_per_tx": float(elapsed * 1000.0 / repeats),
        "note": "CPU timing with precomputed SVD basis, KDTree, and train coefficients; includes one KDTree query and one coefficient-to-canvas reconstruction.",
    }
    timing_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")

    summary = {
        "method": "KNN-COEF",
        "tag": tag,
        "rank": int(rank),
        "num_train": int(len(train_idx)),
        "num_test_samples": int(len(test_idx)),
        "split": "rfid_sample_scale_experiments data/pe_gsrf train_index/test_index",
        "metrics": {
            "MSE": stats(mse),
            "PSNR_dB": stats(psnr),
            "SSIM": stats(ssim),
        },
        "timing": timing,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return per, timing


def load_gsrf(tag: str) -> tuple[dict[str, np.ndarray], dict, dict]:
    base = OUT / "gsrf" / tag / "inference_iter30000"
    per = {
        "mse": load_csv_metric(base / "csv" / "mse.csv", ["MSE", "mse"]),
        "psnr": load_csv_metric(base / "csv" / "psnr.csv", ["PSNR", "PSNR_dB", "psnr_db"]),
        "ssim": load_csv_metric(base / "csv" / "ssim.csv", ["SSIM", "ssim"]),
    }
    summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    timing = json.loads((OUT / "gsrf" / tag / "timing" / "single_render_timing.json").read_text(encoding="utf-8"))
    return per, summary, timing


def load_wrf(tag: str) -> tuple[dict[str, np.ndarray], dict, dict]:
    base = ROOT / "results" / "wrfgsplus" / tag
    csv_path = base / "eval_gsrf_metrics" / "gsrf_style_metrics.csv"
    per = {
        "mse": load_csv_metric(csv_path, ["mse", "MSE"]),
        "psnr": load_csv_metric(csv_path, ["psnr_db", "PSNR_dB", "PSNR"]),
        "ssim": load_csv_metric(csv_path, ["ssim", "SSIM"]),
    }
    summary = json.loads((base / "eval_gsrf_metrics" / "gsrf_style_summary.json").read_text(encoding="utf-8"))
    timing = json.loads((base / "timing" / "wrfgsplus_single_tx_timing.json").read_text(encoding="utf-8"))
    return per, summary, timing


def timing_ms(method: str, timing: dict) -> float:
    if method == "KNN-COEF":
        return float(timing["cpu_wall_ms_per_tx"])
    if method == "WRF-GS+":
        return float(timing["cuda_event_ms_per_tx"])
    if method == "GSRF":
        return float(timing["cuda_event_ms_per_render"])
    raise KeyError(method)


def make_plots(all_data: dict[str, dict[str, dict[str, np.ndarray]]], rows: list[dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"KNN-COEF": "#2ca02c", "WRF-GS+": "#1f77b4", "GSRF": "#d62728"}
    styles = {"KNN-COEF": "-", "WRF-GS+": "--", "GSRF": "-."}
    metric_defs = [
        ("mse", "MSE score (lower is better)"),
        ("psnr", "PSNR score (dB, higher is better)"),
        ("ssim", "SSIM score (higher is better)"),
    ]
    for tag, n in TAGS.items():
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=180)
        for ax, (metric, xlabel) in zip(axes, metric_defs):
            for method in METHODS:
                vals = np.sort(np.asarray(all_data[tag][method][metric], dtype=np.float64))
                y = np.arange(1, len(vals) + 1) / len(vals)
                ax.plot(vals, y, label=method, color=colors[method], linestyle=styles[method], linewidth=2.0)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("CDF")
            ax.grid(True, alpha=0.35)
            if metric == "mse":
                ax.set_xlim(left=0)
            if metric == "ssim":
                ax.set_xlim(0, 1)
        axes[0].legend(loc="lower right", frameon=True)
        fig.suptitle(f"RFID spatial spectrum CDF, train N={n}")
        fig.tight_layout()
        fig.savefig(OUT / f"cdf_metrics_N{n}.png", bbox_inches="tight")
        fig.savefig(OUT / f"cdf_metrics_N{n}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=180, sharey=True)
    for ax, tag in zip(axes, TAGS):
        subset = [r for r in rows if r["tag"] == tag]
        xs = np.arange(len(METHODS))
        ys = [next(float(r["ms_per_tx"]) for r in subset if r["method"] == m) for m in METHODS]
        ax.bar(xs, ys, color=[colors[m] for m in METHODS])
        ax.set_xticks(xs)
        ax.set_xticklabels(METHODS, rotation=20, ha="right")
        ax.set_title(f"N={TAGS[tag]}")
        ax.grid(True, axis="y", alpha=0.35)
        for x, y in zip(xs, ys):
            ax.text(x, y, f"{y:.3f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("ms / Tx")
    fig.suptitle("Single-Tx inference time")
    fig.tight_layout()
    fig.savefig(OUT / "inference_time_ms_per_tx.png", bbox_inches="tight")
    fig.savefig(OUT / "inference_time_ms_per_tx.pdf", bbox_inches="tight")
    plt.close(fig)


def write_tables(rows: list[dict[str, object]]) -> None:
    csv_path = OUT / "summary_table.csv"
    fieldnames = [
        "tag",
        "train_N",
        "method",
        "MSE_mean",
        "MSE_p50",
        "PSNR_mean_dB",
        "PSNR_p50_dB",
        "SSIM_mean",
        "SSIM_p50",
        "ms_per_tx",
        "timing_device",
        "num_test_samples",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| N | Method | MSE mean ↓ | MSE p50 ↓ | PSNR mean ↑ | PSNR p50 ↑ | SSIM mean ↑ | SSIM p50 ↑ | ms/Tx ↓ | Timing |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tag in TAGS:
        for method in METHODS:
            r = next(row for row in rows if row["tag"] == tag and row["method"] == method)
            lines.append(
                f"| {r['train_N']} | {method} | {float(r['MSE_mean']):.6f} | {float(r['MSE_p50']):.6f} | "
                f"{float(r['PSNR_mean_dB']):.4f} | {float(r['PSNR_p50_dB']):.4f} | "
                f"{float(r['SSIM_mean']):.4f} | {float(r['SSIM_p50']):.4f} | "
                f"{float(r['ms_per_tx']):.3f} | {r['timing_device']} |"
            )
    (OUT / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = [
        "# WRF-GS+, GSRF, and KNN-COEF Cross Evaluation",
        "",
        "Split: `rfid_sample_scale_experiments/data/pe_gsrf/k0050` and `k0200`, using the same train_index/test_index files for all three methods. Test set size is 1225 Tx positions.",
        "",
        "Timing: WRF-GS+ and GSRF use CUDA event timing on their renderer forward pass. KNN-COEF uses CPU wall-clock timing with SVD basis, KDTree, and train coefficients precomputed; it includes one KDTree query and one coefficient-to-canvas reconstruction.",
        "",
        "## Summary",
        "",
        (OUT / "summary_table.md").read_text(encoding="utf-8"),
        "",
        "## Figures",
        "",
        "- `cdf_metrics_N50.png`, `cdf_metrics_N200.png`: MSE/PSNR/SSIM CDF curves.",
        "- `inference_time_ms_per_tx.png`: single-Tx inference time comparison.",
    ]
    (OUT / "cross_eval_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    ensure_dir(OUT)
    info = prepare_dataset(DATA_DIR, DOF_ROOT / "outputs", rebuild_matrix=False)
    s_all = open_matrix(info)

    all_data: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    rows: list[dict[str, object]] = []
    raw_summaries: dict[str, dict[str, object]] = {}

    for tag, train_n in TAGS.items():
        all_data[tag] = {}
        knn_per, knn_timing = compute_knn_for_tag(info, s_all, tag)
        all_data[tag]["KNN-COEF"] = knn_per
        raw_summaries[f"{tag}/KNN-COEF"] = json.loads((OUT / "knn_coef" / tag / "summary.json").read_text(encoding="utf-8"))

        wrf_per, wrf_summary, wrf_timing = load_wrf(tag)
        all_data[tag]["WRF-GS+"] = wrf_per
        raw_summaries[f"{tag}/WRF-GS+"] = {"summary": wrf_summary, "timing": wrf_timing}

        gsrf_per, gsrf_summary, gsrf_timing = load_gsrf(tag)
        all_data[tag]["GSRF"] = gsrf_per
        raw_summaries[f"{tag}/GSRF"] = {"summary": gsrf_summary, "timing": gsrf_timing}

        timings = {"KNN-COEF": knn_timing, "WRF-GS+": wrf_timing, "GSRF": gsrf_timing}
        timing_devices = {"KNN-COEF": "CPU", "WRF-GS+": "CUDA", "GSRF": "CUDA"}
        for method in METHODS:
            per = all_data[tag][method]
            rows.append(
                {
                    "tag": tag,
                    "train_N": train_n,
                    "method": method,
                    "MSE_mean": float(np.mean(per["mse"])),
                    "MSE_p50": float(np.percentile(per["mse"], 50)),
                    "PSNR_mean_dB": float(np.mean(per["psnr"])),
                    "PSNR_p50_dB": float(np.percentile(per["psnr"], 50)),
                    "SSIM_mean": float(np.mean(per["ssim"])),
                    "SSIM_p50": float(np.percentile(per["ssim"], 50)),
                    "ms_per_tx": timing_ms(method, timings[method]),
                    "timing_device": timing_devices[method],
                    "num_test_samples": len(per["mse"]),
                }
            )

    make_plots(all_data, rows)
    write_tables(rows)
    (OUT / "raw_summaries.json").write_text(json.dumps(raw_summaries, indent=2), encoding="utf-8")
    print((OUT / "cross_eval_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

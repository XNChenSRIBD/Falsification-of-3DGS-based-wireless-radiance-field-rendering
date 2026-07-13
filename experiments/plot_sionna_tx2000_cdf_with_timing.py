from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/xnchen/projects/sionna_c1_tx2000_grid200_norm100_benchmark")
OUT = ROOT / "analysis" / "cdf_with_timing"


def cdf_xy(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=np.float64))
    y = np.arange(1, x.size + 1, dtype=np.float64) / float(x.size)
    return x, y


def stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def load_metrics() -> dict[str, dict[str, np.ndarray]]:
    knn = pd.read_csv(ROOT / "results/knn_coef/k0200/metrics.csv")
    wrf = pd.read_csv(ROOT / "results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_metrics.csv")
    gsrf_mse = pd.read_csv(ROOT / "results/gsrf/k0200/scale/inference_iter30000/csv/mse.csv")
    gsrf_psnr = pd.read_csv(ROOT / "results/gsrf/k0200/scale/inference_iter30000/csv/psnr.csv")
    gsrf_ssim = pd.read_csv(ROOT / "results/gsrf/k0200/scale/inference_iter30000/csv/ssim.csv")

    return {
        "kNN-coef": {
            "mse": knn["mse"].to_numpy(float),
            "psnr": knn["psnr"].to_numpy(float),
            "ssim": knn["ssim"].to_numpy(float),
        },
        "WRF-GSplus": {
            "mse": wrf["mse"].to_numpy(float),
            "psnr": wrf["psnr_db"].to_numpy(float),
            "ssim": wrf["ssim"].to_numpy(float),
        },
        "GSRF": {
            "mse": gsrf_mse["MSE"].to_numpy(float),
            "psnr": gsrf_psnr["PSNR_dB"].to_numpy(float),
            "ssim": gsrf_ssim["SSIM"].to_numpy(float),
        },
    }


def load_timings() -> dict[str, dict[str, float | str]]:
    knn_summary = json.loads((ROOT / "results/knn_coef/k0200/summary.json").read_text())
    gsrf_timing = json.loads((ROOT / "analysis/timing/gsrf_single_tx_timing.json").read_text())

    # WRF-GSplus does not save the deformation model in chkpnt30000.pth, so post-hoc
    # pure forward timing cannot be reproduced exactly. Use the in-training test
    # evaluation loop timing from logger.log; this includes metric/log/image overhead.
    wrf_start = datetime.fromisoformat("2026-06-22 12:05:21.466")
    wrf_end = datetime.fromisoformat("2026-06-22 12:19:23.253")
    wrf_ms = (wrf_end - wrf_start).total_seconds() * 1000.0 / 1800.0

    timings = {
        "kNN-coef": {
            "ms_per_tx": float(knn_summary["inference_time_ms_per_tx_mean"]),
            "label": "pure coefficient inference",
        },
        "WRF-GSplus": {
            "ms_per_tx": float(wrf_ms),
            "label": "in-training eval loop, includes metric/log/image overhead",
        },
        "GSRF": {
            "ms_per_tx": float(gsrf_timing["cuda_event_ms_per_render"]),
            "label": "pure render, CUDA event",
        },
    }
    return timings


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    timings = load_timings()

    colors = {
        "kNN-coef": "#2563eb",
        "WRF-GSplus": "#16a34a",
        "GSRF": "#dc2626",
    }
    linestyles = {
        "kNN-coef": "-.",
        "WRF-GSplus": ":",
        "GSRF": "-",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=180)
    specs = [
        ("mse", "MSE score (lower is better)", (0.0, 0.14)),
        ("psnr", "PSNR score (dB, higher is better)", (8.0, 40.5)),
        ("ssim", "SSIM score (higher is better)", (0.2, 1.0)),
    ]

    for ax, (key, xlabel, xlim) in zip(axes, specs):
        for name in ["kNN-coef", "WRF-GSplus", "GSRF"]:
            x, y = cdf_xy(metrics[name][key])
            ax.plot(
                x,
                y,
                color=colors[name],
                linestyle=linestyles[name],
                linewidth=2.4,
                label=f"{name} ({timings[name]['ms_per_tx']:.3g} ms/Tx)",
            )
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("CDF", fontsize=11)
        ax.set_xlim(*xlim)
        ax.set_ylim(0.0, 1.01)
        ax.grid(True, alpha=0.34, linewidth=0.7)
        ax.tick_params(axis="both", labelsize=9)

    axes[0].legend(loc="lower right", fontsize=8, frameon=True)
    fig.suptitle("Sionna C1 tx2000 grid-balanced split: CDF with inference time", fontsize=13)
    fig.text(
        0.5,
        0.005,
        "Timing labels: kNN and GSRF are pure inference; WRF-GSplus is the in-training evaluation loop because the checkpoint lacks the Tx-conditioned deformation state.",
        ha="center",
        va="bottom",
        fontsize=8.2,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.94])
    fig.savefig(OUT / "sionna_tx2000_cdf_mse_psnr_ssim_timing.png", bbox_inches="tight")
    fig.savefig(OUT / "sionna_tx2000_cdf_mse_psnr_ssim_timing.pdf", bbox_inches="tight")
    plt.close(fig)

    rows = []
    for name in ["kNN-coef", "WRF-GSplus", "GSRF"]:
        row = {
            "method": name,
            "ms_per_tx": timings[name]["ms_per_tx"],
            "timing_note": timings[name]["label"],
        }
        for key in ["mse", "psnr", "ssim"]:
            st = stats(metrics[name][key])
            row[f"{key}_mean"] = st["mean"]
            row[f"{key}_p50"] = st["p50"]
            row[f"{key}_p95"] = st["p95"]
        rows.append(row)

    with (OUT / "sionna_tx2000_summary_with_timing.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# Sionna C1 tx2000 Grid-Balanced Benchmark",
        "",
        "| Method | MSE mean/p50 (lower) | PSNR mean/p50 (higher) | SSIM mean/p50 (higher) | ms/Tx (lower) | Timing note |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        md.append(
            f"| {row['method']} | {row['mse_mean']:.5f} / {row['mse_p50']:.5f} | "
            f"{row['psnr_mean']:.2f} / {row['psnr_p50']:.2f} | "
            f"{row['ssim_mean']:.4f} / {row['ssim_p50']:.4f} | "
            f"{row['ms_per_tx']:.3g} | {row['timing_note']} |"
        )
    md.extend([
        "",
        f"Figure: `{OUT / 'sionna_tx2000_cdf_mse_psnr_ssim_timing.png'}`",
    ])
    (OUT / "sionna_tx2000_summary_with_timing.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(OUT), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()

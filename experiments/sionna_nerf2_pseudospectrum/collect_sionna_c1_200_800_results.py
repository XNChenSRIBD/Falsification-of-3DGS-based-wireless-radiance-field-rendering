import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/home/xnchen/projects/sionna_c1_200_800_benchmark")
ANALYSIS = ROOT / "analysis"
TIMING = ANALYSIS / "timing"


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_columns(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key in rows[0].keys():
        vals = []
        ok = True
        for row in rows:
            try:
                vals.append(float(row[key]))
            except ValueError:
                ok = False
                break
        if ok:
            out[key] = np.asarray(vals, dtype=np.float64)
    return out


def cdf_xy(values):
    x = np.sort(np.asarray(values, dtype=np.float64))
    y = np.arange(1, len(x) + 1, dtype=np.float64) / len(x)
    return x, y


def nested_metric(summary, metric, stat):
    return summary["metrics"][metric][stat]


def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)

    knn_summary = read_json(ROOT / "results/knn_coef/k0200/eval_gsrf_metrics/gsrf_style_summary.json")
    wrf_summary = read_json(ROOT / "results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_summary.json")
    gsrf_summary = read_json(ROOT / "results/gsrf/k0200/scale/inference_iter30000/summary.json")
    wrf_timing = read_json(TIMING / "wrfgsplus_k0200_single_tx_timing.json")
    gsrf_timing = read_json(TIMING / "gsrf_k0200_single_tx_timing.json")

    rows = [
        {
            "method": "kNN-coef",
            "mse_mean": knn_summary["MSE_mean"],
            "mse_p50": knn_summary["MSE_p50"],
            "psnr_mean": knn_summary["PSNR_mean"],
            "psnr_p50": knn_summary["PSNR_p50"],
            "ssim_mean": knn_summary["SSIM_mean"],
            "ssim_p50": knn_summary["SSIM_p50"],
            "ms_per_tx": knn_summary["inference_time_ms_per_tx_mean"],
            "model_size": f"rank={knn_summary['rank']}, k={knn_summary['k']}",
        },
        {
            "method": "WRF-GS+",
            "mse_mean": nested_metric(wrf_summary, "MSE", "mean"),
            "mse_p50": nested_metric(wrf_summary, "MSE", "p50"),
            "psnr_mean": nested_metric(wrf_summary, "PSNR_dB", "mean"),
            "psnr_p50": nested_metric(wrf_summary, "PSNR_dB", "p50"),
            "ssim_mean": nested_metric(wrf_summary, "SSIM", "mean"),
            "ssim_p50": nested_metric(wrf_summary, "SSIM", "p50"),
            "ms_per_tx": wrf_timing["cuda_event_ms_per_tx"],
            "model_size": f"{wrf_timing['num_gaussians']} Gaussians",
        },
        {
            "method": "GSRF",
            "mse_mean": nested_metric(gsrf_summary, "MSE", "mean"),
            "mse_p50": nested_metric(gsrf_summary, "MSE", "p50"),
            "psnr_mean": nested_metric(gsrf_summary, "PSNR_dB", "mean"),
            "psnr_p50": nested_metric(gsrf_summary, "PSNR_dB", "p50"),
            "ssim_mean": nested_metric(gsrf_summary, "SSIM", "mean"),
            "ssim_p50": nested_metric(gsrf_summary, "SSIM", "p50"),
            "ms_per_tx": gsrf_timing["cuda_event_ms_per_render"],
            "model_size": f"{gsrf_timing['num_gaussians']} Gaussians",
        },
    ]

    csv_path = ANALYSIS / "c1_200_800_method_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = ANALYSIS / "c1_200_800_summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Sionna C1 200:800 Benchmark\n\n")
        f.write("- Dataset: `c1_fixed_rx_tx1000_depth6_nodiff`\n")
        f.write("- Split: 200 Tx for training selected by farthest point sampling; remaining 800 Tx for testing.\n")
        f.write("- Metrics: GSRF-style per-spectrum MSE, PSNR, and SSIM on PNG-quantized 90x360 spectra, `data_range=1.0`.\n")
        f.write("- Timing: single-Tx repeated render on V100S GPU with CUDA events where available.\n\n")
        f.write("| Method | MSE mean ↓ | MSE p50 ↓ | PSNR mean ↑ | PSNR p50 ↑ | SSIM mean ↑ | SSIM p50 ↑ | ms/Tx ↓ | Model |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
        for r in rows:
            f.write(
                f"| {r['method']} | {r['mse_mean']:.6f} | {r['mse_p50']:.6f} | "
                f"{r['psnr_mean']:.3f} | {r['psnr_p50']:.3f} | "
                f"{r['ssim_mean']:.4f} | {r['ssim_p50']:.4f} | "
                f"{r['ms_per_tx']:.3f} | {r['model_size']} |\n"
            )

    metric_sets = {
        "kNN-coef": read_csv_columns(ROOT / "results/knn_coef/k0200/eval_gsrf_metrics/gsrf_style_metrics.csv"),
        "WRF-GS+": read_csv_columns(ROOT / "results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_metrics.csv"),
        "GSRF": {
            "mse": read_csv_columns(ROOT / "results/gsrf/k0200/scale/inference_iter30000/csv/mse.csv")["MSE"],
            "psnr_db": read_csv_columns(ROOT / "results/gsrf/k0200/scale/inference_iter30000/csv/psnr.csv")["PSNR_dB"],
            "ssim": read_csv_columns(ROOT / "results/gsrf/k0200/scale/inference_iter30000/csv/ssim.csv")["SSIM"],
        },
    }

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5), dpi=180)
    specs = [
        ("mse", "MSE score ↓", axes[0]),
        ("psnr_db", "PSNR score (dB) ↑", axes[1]),
        ("ssim", "SSIM score ↑", axes[2]),
    ]
    styles = {
        "kNN-coef": ("#1f77b4", "-"),
        "WRF-GS+": ("#2ca02c", "--"),
        "GSRF": ("#d62728", "-."),
    }
    for key, label, ax in specs:
        for method, vals in metric_sets.items():
            x, y = cdf_xy(vals[key])
            color, ls = styles[method]
            ax.plot(x, y, label=method, color=color, linestyle=ls, linewidth=2.0)
        ax.set_xlabel(label)
        ax.set_ylabel("CDF")
        ax.grid(True, alpha=0.35)
        ax.set_ylim(0, 1.02)
    axes[0].legend(frameon=True, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig_path = ANALYSIS / "c1_200_800_cdf_mse_psnr_ssim.png"
    fig.savefig(fig_path, bbox_inches="tight")
    fig.savefig(ANALYSIS / "c1_200_800_cdf_mse_psnr_ssim.pdf", bbox_inches="tight")

    print(f"summary_md={md_path}")
    print(f"summary_csv={csv_path}")
    print(f"cdf_png={fig_path}")


if __name__ == "__main__":
    main()

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RAW = Path("/home/xnchen/projects/sionna_c1_200_800_benchmark")
NORM = Path("/home/xnchen/projects/sionna_c1_200_800_norm50_benchmark")
OUT = NORM / "analysis" / "norm50_with_knn"


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_numeric_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8") as f:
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


def nested(summary, metric, stat):
    return summary["metrics"][metric][stat]


def cdf(vals):
    x = np.sort(np.asarray(vals, dtype=np.float64))
    y = np.arange(1, len(x) + 1, dtype=np.float64) / len(x)
    return x, y


def summary_row(method, root=None, variant="norm50"):
    if method == "kNN-coef":
        s = read_json(RAW / "results/knn_coef/k0200/eval_gsrf_metrics/gsrf_style_summary.json")
        return {
            "method": method,
            "variant": "same split",
            "mse_mean": s["MSE_mean"],
            "mse_p50": s["MSE_p50"],
            "psnr_mean": s["PSNR_mean"],
            "psnr_p50": s["PSNR_p50"],
            "ssim_mean": s["SSIM_mean"],
            "ssim_p50": s["SSIM_p50"],
            "ms_per_tx": s["inference_time_ms_per_tx_mean"],
            "model": f"rank={s['rank']}, k={s['k']}",
        }
    if method == "WRF-GS+":
        s = read_json(root / "results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_summary.json")
        t = read_json(root / "analysis/timing/wrfgsplus_k0200_single_tx_timing.json")
        return {
            "method": method,
            "variant": variant,
            "mse_mean": nested(s, "MSE", "mean"),
            "mse_p50": nested(s, "MSE", "p50"),
            "psnr_mean": nested(s, "PSNR_dB", "mean"),
            "psnr_p50": nested(s, "PSNR_dB", "p50"),
            "ssim_mean": nested(s, "SSIM", "mean"),
            "ssim_p50": nested(s, "SSIM", "p50"),
            "ms_per_tx": t["cuda_event_ms_per_tx"],
            "model": f"{t['num_gaussians']} Gaussians",
        }
    s = read_json(root / "results/gsrf/k0200/scale/inference_iter30000/summary.json")
    t = read_json(root / "analysis/timing/gsrf_k0200_single_tx_timing.json")
    return {
        "method": method,
        "variant": variant,
        "mse_mean": nested(s, "MSE", "mean"),
        "mse_p50": nested(s, "MSE", "p50"),
        "psnr_mean": nested(s, "PSNR_dB", "mean"),
        "psnr_p50": nested(s, "PSNR_dB", "p50"),
        "ssim_mean": nested(s, "SSIM", "mean"),
        "ssim_p50": nested(s, "SSIM", "p50"),
        "ms_per_tx": t["cuda_event_ms_per_render"],
        "model": f"{t['num_gaussians']} Gaussians",
    }


def metric_arrays(method, root=None):
    if method == "kNN-coef":
        d = read_numeric_csv(RAW / "results/knn_coef/k0200/eval_gsrf_metrics/gsrf_style_metrics.csv")
        return {"MSE": d["mse"], "PSNR_dB": d["psnr_db"], "SSIM": d["ssim"]}
    if method == "WRF-GS+":
        d = read_numeric_csv(root / "results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_metrics.csv")
        return {"MSE": d["mse"], "PSNR_dB": d["psnr_db"], "SSIM": d["ssim"]}
    base = root / "results/gsrf/k0200/scale/inference_iter30000/csv"
    return {
        "MSE": read_numeric_csv(base / "mse.csv")["MSE"],
        "PSNR_dB": read_numeric_csv(base / "psnr.csv")["PSNR_dB"],
        "SSIM": read_numeric_csv(base / "ssim.csv")["SSIM"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [
        summary_row("kNN-coef"),
        summary_row("WRF-GS+", NORM, "norm50"),
        summary_row("GSRF", NORM, "norm50"),
        summary_row("WRF-GS+", RAW, "raw"),
        summary_row("GSRF", RAW, "raw"),
    ]
    csv_path = OUT / "norm50_with_knn_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = OUT / "norm50_with_knn_summary.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# C1 200:800 Norm50 Baselines with kNN-coef\n\n")
        f.write("- kNN-coef uses the same 200/800 split and saved GSRF-style metrics.\n")
        f.write("- WRF-GS+ and GSRF norm50 use `(xyz - [-134, -206, 1.5]) / 25`.\n\n")
        f.write("| Method | Variant | MSE mean ↓ | MSE p50 ↓ | PSNR mean ↑ | PSNR p50 ↑ | SSIM mean ↑ | SSIM p50 ↑ | ms/Tx ↓ | Model |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
        for r in rows:
            f.write(
                f"| {r['method']} | {r['variant']} | {r['mse_mean']:.6f} | {r['mse_p50']:.6f} | "
                f"{r['psnr_mean']:.3f} | {r['psnr_p50']:.3f} | "
                f"{r['ssim_mean']:.4f} | {r['ssim_p50']:.4f} | {r['ms_per_tx']:.3f} | {r['model']} |\n"
            )

    # Main plot: kNN and normalized GS baselines. Raw GS curves are kept faint for context.
    metric_sets = {
        "kNN-coef": metric_arrays("kNN-coef"),
        "WRF-GS+ norm50": metric_arrays("WRF-GS+", NORM),
        "GSRF norm50": metric_arrays("GSRF", NORM),
        "WRF-GS+ raw": metric_arrays("WRF-GS+", RAW),
        "GSRF raw": metric_arrays("GSRF", RAW),
    }
    styles = {
        "kNN-coef": ("#1f77b4", "-", 2.4, 1.0),
        "WRF-GS+ norm50": ("#2ca02c", "-", 2.2, 1.0),
        "GSRF norm50": ("#d62728", "-", 2.2, 1.0),
        "WRF-GS+ raw": ("#2ca02c", "--", 1.5, 0.45),
        "GSRF raw": ("#d62728", "--", 1.5, 0.45),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.6), dpi=180)
    specs = [
        ("MSE", "MSE score ↓"),
        ("PSNR_dB", "PSNR score (dB) ↑"),
        ("SSIM", "SSIM score ↑"),
    ]
    for ax, (key, label) in zip(axes, specs):
        for name, vals in metric_sets.items():
            x, y = cdf(vals[key])
            color, ls, lw, alpha = styles[name]
            ax.plot(x, y, label=name, color=color, linestyle=ls, linewidth=lw, alpha=alpha)
        ax.set_xlabel(label)
        ax.set_ylabel("CDF")
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.35)
    axes[0].legend(fontsize=7, frameon=True, loc="lower right")
    fig.tight_layout()
    png = OUT / "norm50_with_knn_cdf_mse_psnr_ssim.png"
    pdf = OUT / "norm50_with_knn_cdf_mse_psnr_ssim.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"summary_md={md_path}")
    print(f"summary_csv={csv_path}")
    print(f"cdf_png={png}")


if __name__ == "__main__":
    main()

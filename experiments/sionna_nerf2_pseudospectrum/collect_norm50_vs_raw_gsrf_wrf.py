import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RAW = Path("/home/xnchen/projects/sionna_c1_200_800_benchmark")
NORM = Path("/home/xnchen/projects/sionna_c1_200_800_norm50_benchmark")
OUT = NORM / "analysis" / "norm50_vs_raw"


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def nested(summary, metric, stat):
    return summary["metrics"][metric][stat]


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


def cdf(vals):
    x = np.sort(np.asarray(vals, dtype=np.float64))
    y = np.arange(1, len(x) + 1, dtype=np.float64) / len(x)
    return x, y


def method_row(root: Path, method: str, variant: str):
    if method == "WRF-GS+":
        summary = read_json(root / "results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_summary.json")
        timing = read_json(root / "analysis/timing/wrfgsplus_k0200_single_tx_timing.json")
        return {
            "variant": variant,
            "method": method,
            "mse_mean": nested(summary, "MSE", "mean"),
            "mse_p50": nested(summary, "MSE", "p50"),
            "psnr_mean": nested(summary, "PSNR_dB", "mean"),
            "psnr_p50": nested(summary, "PSNR_dB", "p50"),
            "ssim_mean": nested(summary, "SSIM", "mean"),
            "ssim_p50": nested(summary, "SSIM", "p50"),
            "ms_per_tx": timing["cuda_event_ms_per_tx"],
            "num_gaussians": timing["num_gaussians"],
        }
    summary = read_json(root / "results/gsrf/k0200/scale/inference_iter30000/summary.json")
    timing = read_json(root / "analysis/timing/gsrf_k0200_single_tx_timing.json")
    return {
        "variant": variant,
        "method": method,
        "mse_mean": nested(summary, "MSE", "mean"),
        "mse_p50": nested(summary, "MSE", "p50"),
        "psnr_mean": nested(summary, "PSNR_dB", "mean"),
        "psnr_p50": nested(summary, "PSNR_dB", "p50"),
        "ssim_mean": nested(summary, "SSIM", "mean"),
        "ssim_p50": nested(summary, "SSIM", "p50"),
        "ms_per_tx": timing["cuda_event_ms_per_render"],
        "num_gaussians": timing["num_gaussians"],
    }


def load_metric_arrays(root: Path, method: str):
    if method == "WRF-GS+":
        d = read_numeric_csv(root / "results/wrfgsplus/k0200/eval_gsrf_metrics/gsrf_style_metrics.csv")
        return {"MSE": d["mse"], "PSNR_dB": d["psnr_db"], "SSIM": d["ssim"]}
    base = root / "results/gsrf/k0200/scale/inference_iter30000/csv"
    return {
        "MSE": read_numeric_csv(base / "mse.csv")["MSE"],
        "PSNR_dB": read_numeric_csv(base / "psnr.csv")["PSNR_dB"],
        "SSIM": read_numeric_csv(base / "ssim.csv")["SSIM"],
    }


def pct_improve(raw, norm, lower_is_better=True):
    if lower_is_better:
        return (raw - norm) / raw * 100.0
    return (norm - raw) / abs(raw) * 100.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [
        method_row(RAW, "WRF-GS+", "raw"),
        method_row(NORM, "WRF-GS+", "norm50"),
        method_row(RAW, "GSRF", "raw"),
        method_row(NORM, "GSRF", "norm50"),
    ]

    csv_path = OUT / "norm50_vs_raw_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    by_key = {(r["method"], r["variant"]): r for r in rows}
    md_path = OUT / "norm50_vs_raw_summary.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# C1 200:800 Raw vs Norm50 Coordinates\n\n")
        f.write("- Norm50 formula: `(xyz - [-134, -206, 1.5]) / 25`.\n")
        f.write("- Split: same 200 train / 800 test indices as the raw-coordinate benchmark.\n")
        f.write("- Method code and default hyperparameters were kept unchanged.\n\n")
        f.write("| Method | Variant | MSE mean ↓ | MSE p50 ↓ | PSNR mean ↑ | PSNR p50 ↑ | SSIM mean ↑ | SSIM p50 ↑ | ms/Tx ↓ | Gaussians |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                f"| {r['method']} | {r['variant']} | {r['mse_mean']:.6f} | {r['mse_p50']:.6f} | "
                f"{r['psnr_mean']:.3f} | {r['psnr_p50']:.3f} | "
                f"{r['ssim_mean']:.4f} | {r['ssim_p50']:.4f} | "
                f"{r['ms_per_tx']:.3f} | {r['num_gaussians']} |\n"
            )
        f.write("\n## Relative Changes\n\n")
        f.write("| Method | MSE mean change ↓ | PSNR mean change ↑ | SSIM mean change ↑ | ms/Tx change ↓ | Gaussian change ↓ |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for method in ["WRF-GS+", "GSRF"]:
            raw = by_key[(method, "raw")]
            norm = by_key[(method, "norm50")]
            f.write(
                f"| {method} | {pct_improve(raw['mse_mean'], norm['mse_mean'], True):.1f}% | "
                f"{norm['psnr_mean'] - raw['psnr_mean']:+.3f} dB | "
                f"{norm['ssim_mean'] - raw['ssim_mean']:+.4f} | "
                f"{pct_improve(raw['ms_per_tx'], norm['ms_per_tx'], True):.1f}% | "
                f"{pct_improve(raw['num_gaussians'], norm['num_gaussians'], True):.1f}% |\n"
            )

    metric_sets = {
        "WRF raw": load_metric_arrays(RAW, "WRF-GS+"),
        "WRF norm50": load_metric_arrays(NORM, "WRF-GS+"),
        "GSRF raw": load_metric_arrays(RAW, "GSRF"),
        "GSRF norm50": load_metric_arrays(NORM, "GSRF"),
    }
    colors = {
        "WRF raw": "#2ca02c",
        "WRF norm50": "#145a32",
        "GSRF raw": "#d62728",
        "GSRF norm50": "#7f1d1d",
    }
    linestyles = {"WRF raw": "--", "WRF norm50": "-", "GSRF raw": "--", "GSRF norm50": "-"}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5), dpi=180)
    specs = [
        ("MSE", "MSE score ↓"),
        ("PSNR_dB", "PSNR score (dB) ↑"),
        ("SSIM", "SSIM score ↑"),
    ]
    for ax, (key, label) in zip(axes, specs):
        for name, vals in metric_sets.items():
            x, y = cdf(vals[key])
            ax.plot(x, y, label=name, color=colors[name], linestyle=linestyles[name], linewidth=2)
        ax.set_xlabel(label)
        ax.set_ylabel("CDF")
        ax.grid(True, alpha=0.35)
        ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=7, frameon=True, loc="lower right")
    fig.tight_layout()
    png = OUT / "norm50_vs_raw_cdf_mse_psnr_ssim.png"
    pdf = OUT / "norm50_vs_raw_cdf_mse_psnr_ssim.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"summary_md={md_path}")
    print(f"summary_csv={csv_path}")
    print(f"cdf_png={png}")


if __name__ == "__main__":
    main()

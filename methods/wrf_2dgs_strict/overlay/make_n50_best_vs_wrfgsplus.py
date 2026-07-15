import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrf-csv", type=Path, required=True)
    parser.add_argument("--wrf-summary", type=Path, required=True)
    parser.add_argument("--wrf-timing", type=Path, required=True)
    parser.add_argument("--twod-csv", type=Path, required=True)
    parser.add_argument("--twod-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def metric_array(rows, name):
    return np.asarray([float(row[name]) for row in rows], dtype=np.float64)


def ecdf(values):
    ordered = np.sort(values)
    probability = np.arange(1, ordered.size + 1, dtype=np.float64) / ordered.size
    return ordered, probability


def write_source_data(path, wrf_rows, twod_rows):
    fields = ["method", "sample_index", "mse", "psnr_db", "ssim", "l1", "rmse"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method, rows in (("WRF-GS+ 3D", wrf_rows), ("Strict WRF-2DGS", twod_rows)):
            for row in rows:
                mse = float(row["mse"])
                writer.writerow(
                    {
                        "method": method,
                        "sample_index": row["index"],
                        "mse": mse,
                        "psnr_db": float(row["psnr_db"]),
                        "ssim": float(row["ssim"]),
                        "l1": float(row["l1"]),
                        "rmse": float(row.get("rmse", np.sqrt(mse))),
                    }
                )


def make_plot(path_png, path_pdf, wrf_rows, twod_rows):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 10,
            "axes.linewidth": 0.9,
        }
    )
    panels = [
        ("mse", "MSE $\\downarrow$"),
        ("psnr_db", "PSNR (dB) $\\uparrow$"),
        ("ssim", "SSIM $\\uparrow$"),
    ]
    styles = [
        ("WRF-GS+ (3D)", wrf_rows, "#3167b1", "--"),
        ("Strict WRF-2DGS (2D)", twod_rows, "#d9272e", "-"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.05), constrained_layout=True)
    for axis, (field, xlabel) in zip(axes, panels):
        for label, rows, color, linestyle in styles:
            x, y = ecdf(metric_array(rows, field))
            axis.plot(x, y, label=label, color=color, linestyle=linestyle, linewidth=2.2)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("CDF")
        axis.set_ylim(0.0, 1.01)
        axis.grid(True, color="#c8c8c8", linewidth=0.65, alpha=0.8)
        axis.tick_params(direction="in")
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9)
    fig.suptitle("NeRF2 RFID, N=50 train / 1,225 test", fontsize=12, fontweight="bold")
    fig.savefig(path_png, dpi=260, transparent=False)
    fig.savefig(path_pdf)
    plt.close(fig)


def write_comparison(output_dir, wrf_summary, wrf_timing, twod_metrics):
    wrf_gaussians = int(wrf_timing["num_gaussians"])
    rows = [
        {
            "method": "WRF-GS+ 3D",
            "iterations": int(wrf_summary["iteration"]),
            "gaussians": wrf_gaussians,
            "parameters": wrf_gaussians * 14 + 576_618,
            "mse_mean": wrf_summary["metrics"]["MSE"]["mean"],
            "mse_p50": wrf_summary["metrics"]["MSE"]["p50"],
            "psnr_mean_db": wrf_summary["metrics"]["PSNR_dB"]["mean"],
            "psnr_p50_db": wrf_summary["metrics"]["PSNR_dB"]["p50"],
            "ssim_mean": wrf_summary["metrics"]["SSIM"]["mean"],
            "ssim_p50": wrf_summary["metrics"]["SSIM"]["p50"],
            "ms_per_tx": wrf_timing["cuda_event_ms_per_tx"],
        },
        {
            "method": "Strict WRF-2DGS",
            "iterations": int(twod_metrics["iteration"]),
            "gaussians": int(twod_metrics["num_gaussians"]),
            "parameters": int(twod_metrics["total_parameters"]),
            "mse_mean": twod_metrics["metrics"]["MSE"]["mean"],
            "mse_p50": twod_metrics["metrics"]["MSE"]["p50"],
            "psnr_mean_db": twod_metrics["metrics"]["PSNR_dB"]["mean"],
            "psnr_p50_db": twod_metrics["metrics"]["PSNR_dB"]["p50"],
            "ssim_mean": twod_metrics["metrics"]["SSIM"]["mean"],
            "ssim_p50": twod_metrics["metrics"]["SSIM"]["p50"],
            "ms_per_tx": twod_metrics["timing"]["cuda_event_ms_per_tx"],
        },
    ]
    csv_path = output_dir / "n50_best_vs_wrfgsplus_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    markdown = [
        "# N=50 best strict WRF-2DGS versus WRF-GS+",
        "",
        "Both methods use the same 50 nested-FPS training Tx positions and the same 1,225 official test Tx positions.",
        "",
        "| Method | Iterations | Gaussians | Parameters | MSE mean | MSE p50 | PSNR p50 (dB) | SSIM p50 | ms/Tx |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['method']} | {row['iterations']:,} | {row['gaussians']:,} | "
            f"{row['parameters']:,} | {row['mse_mean']:.6f} | {row['mse_p50']:.6f} | "
            f"{row['psnr_p50_db']:.4f} | {row['ssim_p50']:.4f} | {row['ms_per_tx']:.4f} |"
        )
    markdown.extend(
        [
            "",
            "Timing uses CUDA events with 50 warmup calls and 300 measured calls.",
            "WRF-GS+ runtime uses the same forward graph with a newly initialized deform MLP because the public checkpoint omits trained deform weights.",
            "",
        ]
    )
    (output_dir / "n50_best_vs_wrfgsplus_summary.md").write_text(
        "\n".join(markdown), encoding="utf-8"
    )


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wrf_rows = read_rows(args.wrf_csv)
    twod_rows = read_rows(args.twod_csv)
    if len(wrf_rows) != len(twod_rows):
        raise ValueError(f"Sample-count mismatch: {len(wrf_rows)} versus {len(twod_rows)}")

    wrf_summary = json.loads(args.wrf_summary.read_text(encoding="utf-8"))
    wrf_timing = json.loads(args.wrf_timing.read_text(encoding="utf-8"))
    twod_metrics = json.loads(args.twod_metrics.read_text(encoding="utf-8"))
    write_source_data(args.output_dir / "n50_cdf_source_data.csv", wrf_rows, twod_rows)
    make_plot(
        args.output_dir / "n50_best_vs_wrfgsplus_cdf.png",
        args.output_dir / "n50_best_vs_wrfgsplus_cdf.pdf",
        wrf_rows,
        twod_rows,
    )
    write_comparison(args.output_dir, wrf_summary, wrf_timing, twod_metrics)


if __name__ == "__main__":
    main()

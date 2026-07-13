from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = ["GSRF", "PE-LRSF", "WRF-GSplus"]
STYLE = {
    "GSRF": {"color": "#d62728", "linestyle": "-", "linewidth": 2.4},
    "PE-LRSF": {"color": "#1f77b4", "linestyle": "-.", "linewidth": 2.2},
    "WRF-GSplus": {"color": "#2ca02c", "linestyle": ":", "linewidth": 2.6},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect sample-scale RFID experiment results.")
    parser.add_argument("--root", default="/home/xnchen/projects/rfid_sample_scale_experiments")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_numeric_column(path: Path, column: str) -> np.ndarray | None:
    if not path.exists():
        return None
    values = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            return None
        for row in reader:
            values.append(float(row[column]))
    return np.asarray(values, dtype=np.float64)


def stats(values: np.ndarray) -> dict[str, float]:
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


def find_metric_stats(summary: dict, metric: str) -> dict | None:
    aliases = {
        "MSE": ["MSE", "mse"],
        "PSNR": ["PSNR_dB", "PSNR", "psnr_db", "psnr"],
        "SSIM": ["SSIM", "ssim"],
    }[metric]
    metrics = summary.get("metrics", {})
    for key in aliases:
        value = metrics.get(key)
        if isinstance(value, dict):
            return value
    return None


def get_count(summary: dict) -> int | None:
    for key in ["num_test_samples", "num_val_samples", "test_count", "val_count"]:
        if key in summary:
            return int(summary[key])
    return None


def load_manifest(root: Path) -> list[dict]:
    manifest = read_json(root / "split_manifest.json")
    if not manifest:
        raise FileNotFoundError(root / "split_manifest.json")
    return manifest["sizes"]


def pe_paths(root: Path, tag: str) -> dict[str, Path]:
    run_dir = root / "results" / "pe_lrsf" / f"scale_{tag}_cp_slotmix_R64_M2_K12_top8_raw_bs128_e320_div003"
    return {
        "summary": run_dir / "eval_gsrf_metrics" / "summary.json",
        "metrics": run_dir / "eval_gsrf_metrics" / "val_per_sample_metrics.csv",
        "timing": run_dir / "timing" / "single_tx_timing.json",
    }


def wrf_paths(root: Path, tag: str) -> dict[str, Path]:
    run_dir = root / "results" / "wrfgsplus" / tag
    return {
        "summary": run_dir / "eval_gsrf_metrics" / "gsrf_style_summary.json",
        "metrics": run_dir / "eval_gsrf_metrics" / "gsrf_style_metrics.csv",
        "timing": run_dir / "timing" / "wrfgsplus_single_tx_timing.json",
    }


def gsrf_paths(root: Path, tag: str, iterations: int) -> dict[str, Path]:
    run_dir = root / "results" / "gsrf" / tag / "scale"
    infer_dir = run_dir / f"inference_iter{iterations}"
    return {
        "summary": infer_dir / "summary.json",
        "mse": infer_dir / "csv" / "mse.csv",
        "psnr": infer_dir / "csv" / "psnr.csv",
        "ssim": infer_dir / "csv" / "ssim.csv",
        "timing": run_dir / "timing" / "single_render_timing.json",
    }


def load_per_sample(method: str, paths: dict[str, Path]) -> dict[str, np.ndarray]:
    if method == "GSRF":
        mse = read_numeric_column(paths["mse"], "MSE")
        psnr = read_numeric_column(paths["psnr"], "PSNR_dB")
        ssim = read_numeric_column(paths["ssim"], "SSIM")
    elif method == "PE-LRSF":
        mse = read_numeric_column(paths["metrics"], "mse")
        psnr = read_numeric_column(paths["metrics"], "psnr_db")
        ssim = read_numeric_column(paths["metrics"], "ssim")
    else:
        mse = read_numeric_column(paths["metrics"], "mse")
        psnr = read_numeric_column(paths["metrics"], "psnr_db")
        ssim = read_numeric_column(paths["metrics"], "ssim")
    if mse is None or psnr is None or ssim is None:
        return {}
    return {"MSE": mse, "PSNR": psnr, "SSIM": ssim}


def timing_ms(method: str, path: Path) -> float | None:
    data = read_json(path)
    if not data:
        return None
    fields = {
        "GSRF": ["cuda_event_ms_per_render", "wall_loop_ms_per_render"],
        "PE-LRSF": ["forward_only_ms_per_tx", "end_to_end_coord_to_gpu_ms_per_tx"],
        "WRF-GSplus": ["cuda_event_ms_per_tx", "single_call_event_p50_ms"],
    }[method]
    for field in fields:
        if field in data:
            return float(data[field])
    return None


def load_one(root: Path, tag_info: dict, method: str, iterations: int) -> tuple[dict | None, dict[str, np.ndarray]]:
    tag = tag_info["tag"]
    if method == "GSRF":
        paths = gsrf_paths(root, tag, iterations)
    elif method == "PE-LRSF":
        paths = pe_paths(root, tag)
    else:
        paths = wrf_paths(root, tag)

    summary = read_json(paths["summary"])
    if not summary:
        return None, {}

    row = {
        "method": method,
        "tag": tag,
        "train_count": int(tag_info["train_count"]),
        "test_count": get_count(summary),
        "grid_coverage": tag_info.get("diagnostics", {})
        .get("grid_coverage", {})
        .get("coverage_ratio_of_full_occupied"),
        "timing_ms_per_tx": timing_ms(method, paths["timing"]),
    }
    for metric in ["MSE", "PSNR", "SSIM"]:
        metric_stats = find_metric_stats(summary, metric)
        if metric_stats is None:
            continue
        for key in ["mean", "std", "min", "p25", "p50", "p75", "p90", "p95", "max"]:
            if key in metric_stats:
                row[f"{metric}_{key}"] = float(metric_stats[key])

    samples = load_per_sample(method, paths)
    if samples:
        for metric, values in samples.items():
            for key, value in stats(values).items():
                row.setdefault(f"{metric}_{key}", value)
    return row, samples


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "method",
        "tag",
        "train_count",
        "test_count",
        "grid_coverage",
        "MSE_mean",
        "MSE_p50",
        "MSE_p95",
        "PSNR_mean",
        "PSNR_p50",
        "PSNR_p95",
        "SSIM_mean",
        "SSIM_p50",
        "SSIM_p95",
        "timing_ms_per_tx",
    ]
    fieldnames = [x for x in preferred if x in fieldnames] + [x for x in fieldnames if x not in preferred]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict], path: Path) -> None:
    lines = [
        "| Method | Train Tx | MSE mean | MSE p50 | PSNR mean | SSIM mean | Time ms/Tx |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda r: (r["train_count"], METHOD_ORDER.index(r["method"]))):
        time_value = row.get("timing_ms_per_tx")
        time_text = "" if time_value is None else f"{time_value:.3f}"
        lines.append(
            f"| {row['method']} | {row['train_count']} | "
            f"{row.get('MSE_mean', float('nan')):.6f} | "
            f"{row.get('MSE_p50', float('nan')):.6f} | "
            f"{row.get('PSNR_mean', float('nan')):.3f} | "
            f"{row.get('SSIM_mean', float('nan')):.4f} | "
            f"{time_text} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_scale_curves(rows: list[dict], out_dir: Path) -> None:
    setup_matplotlib()
    panels = [
        ("MSE_p50", "MSE p50 $\\downarrow$"),
        ("MSE_mean", "MSE mean $\\downarrow$"),
        ("PSNR_mean", "PSNR mean (dB) $\\uparrow$"),
        ("SSIM_mean", "SSIM mean $\\uparrow$"),
        ("timing_ms_per_tx", "Time (ms/Tx) $\\downarrow$"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(15.2, 3.0), constrained_layout=True)
    for ax, (field, ylabel) in zip(axes, panels):
        for method in METHOD_ORDER:
            items = sorted(
                [row for row in rows if row["method"] == method and row.get(field) is not None],
                key=lambda row: row["train_count"],
            )
            if not items:
                continue
            x = [row["train_count"] for row in items]
            y = [row[field] for row in items]
            ax.plot(x, y, marker="o", markersize=4, label=method, **STYLE[method])
        ax.set_xlabel("Training Tx")
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#b0b0b0", linewidth=0.7, alpha=0.65)
        ax.tick_params(direction="in")
    axes[0].legend(frameon=True)
    fig.savefig(out_dir / "sample_scale_metric_curves.png", dpi=450, bbox_inches="tight")
    fig.savefig(out_dir / "sample_scale_metric_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(values)
    y = np.arange(1, len(x) + 1, dtype=np.float64) / len(x)
    return x, y


def plot_cdfs(per_sample: dict[tuple[str, str], dict[str, np.ndarray]], out_dir: Path) -> None:
    cdf_dir = out_dir / "cdfs"
    cdf_dir.mkdir(parents=True, exist_ok=True)
    setup_matplotlib()
    tags = sorted({tag for _, tag in per_sample.keys()})
    for tag in tags:
        fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0), constrained_layout=True)
        for ax, metric in zip(axes, ["MSE", "PSNR", "SSIM"]):
            all_values = []
            for method in METHOD_ORDER:
                values = per_sample.get((method, tag), {}).get(metric)
                if values is None:
                    continue
                x, y = empirical_cdf(values)
                ax.plot(x, y, label=method, **STYLE[method])
                all_values.append(values)
            if all_values:
                merged = np.concatenate(all_values)
                lo = float(np.percentile(merged, 0.5))
                hi = float(np.percentile(merged, 99.5))
                if metric == "MSE":
                    ax.set_xlim(0.0, max(hi, 1e-4))
                elif metric == "SSIM":
                    ax.set_xlim(max(0.0, lo - 0.04), min(1.0, hi + 0.04))
                else:
                    ax.set_xlim(lo - 0.5, hi + 0.5)
            ax.set_ylim(0, 1.01)
            ax.set_xlabel({"MSE": "MSE $\\downarrow$", "PSNR": "PSNR (dB) $\\uparrow$", "SSIM": "SSIM $\\uparrow$"}[metric])
            ax.set_ylabel("CDF")
            ax.grid(True, color="#b0b0b0", linewidth=0.7, alpha=0.65)
            ax.tick_params(direction="in")
        axes[0].legend(frameon=True)
        fig.suptitle(f"RFID sample-scale CDF: {tag}", y=1.05)
        fig.savefig(cdf_dir / f"cdf_{tag}.png", dpi=450, bbox_inches="tight")
        fig.savefig(cdf_dir / f"cdf_{tag}.pdf", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.output_dir) if args.output_dir else root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    per_sample = {}
    for tag_info in load_manifest(root):
        for method in METHOD_ORDER:
            row, samples = load_one(root, tag_info, method, args.iterations)
            if row is None:
                continue
            rows.append(row)
            if samples:
                per_sample[(method, tag_info["tag"])] = samples

    write_csv(rows, out_dir / "sample_scale_summary.csv")
    write_markdown(rows, out_dir / "sample_scale_summary.md")
    if rows:
        plot_scale_curves(rows, out_dir)
    if per_sample:
        plot_cdfs(per_sample, out_dir)

    status = {
        "root": str(root),
        "output_dir": str(out_dir),
        "completed_rows": len(rows),
        "expected_rows": len(load_manifest(root)) * len(METHOD_ORDER),
        "methods": METHOD_ORDER,
    }
    (out_dir / "sample_scale_collection_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

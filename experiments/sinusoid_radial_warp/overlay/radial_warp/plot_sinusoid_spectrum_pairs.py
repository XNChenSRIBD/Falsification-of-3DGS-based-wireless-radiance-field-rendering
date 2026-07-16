#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radial_warp.effective_parameter_hook import compute_effective_primitives
from radial_warp.run_fixed_rx_radial_warp import (
    build_context,
    load_config,
    render_effective,
    spectrum_from_package,
)
from radial_warp.warp_adapter import MonotonicSinusoidalRadialWarpAdapter


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--per-tx-csv", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--output-stem", required=True)
    parser.add_argument("--amplitude", type=float, default=0.25)
    parser.add_argument(
        "--quantiles", type=float, nargs=4, default=(0.10, 0.35, 0.65, 0.90)
    )
    parser.add_argument(
        "--projection",
        choices=("rectangular", "circular"),
        default="rectangular",
    )
    parser.add_argument("--dpi", type=int, default=320)
    return parser.parse_args()


def select_rows(csv_path, amplitude, quantiles):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if np.isclose(float(row["amplitude"]), amplitude, atol=1.0e-9)
        ]
    if not rows:
        raise RuntimeError(f"No rows found for amplitude={amplitude}")
    rows.sort(key=lambda row: float(row["prediction_pair_mse"]))

    selected = []
    used_offsets = set()
    for quantile in quantiles:
        if not 0.0 <= quantile <= 1.0:
            raise ValueError(f"Invalid quantile: {quantile}")
        rank = int(round(quantile * (len(rows) - 1)))
        candidates = sorted(range(len(rows)), key=lambda index: abs(index - rank))
        for index in candidates:
            offset = int(rows[index]["test_offset"])
            if offset not in used_offsets:
                selected.append((float(quantile), rows[index]))
                used_offsets.add(offset)
                break
    if len(selected) != 4:
        raise RuntimeError("Could not select four distinct test samples")
    return selected


def angular_canvas(array):
    value = np.asarray(array, dtype=np.float32)
    if value.shape == (360, 90):
        value = value.T
    if value.shape != (90, 360):
        raise ValueError(f"Expected a 90x360 angular canvas, got {value.shape}")
    return value


def render_pair(context, adapter, test_offset):
    gt, tx = context.scene.test_set[test_offset]
    effective = compute_effective_primitives(
        context.gaussians, context.deform, tx.cuda()
    )
    original = spectrum_from_package(render_effective(context, effective))
    warped_effective = adapter.warp_effective_primitives(effective)
    warped = spectrum_from_package(render_effective(context, warped_effective))
    return (
        angular_canvas(gt.numpy()),
        angular_canvas(original.detach().cpu().numpy()),
        angular_canvas(warped.detach().cpu().numpy()),
        tx.detach().cpu().numpy().astype(np.float32),
    )


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    csv_path = Path(args.per_tx_csv).resolve()
    summary_path = Path(args.summary_json).resolve()
    output_stem = Path(args.output_stem).resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    radial_extent = float(summary["radial_extent_D"])
    selected = select_rows(csv_path, args.amplitude, args.quantiles)
    context = build_context(load_config(config_path))
    adapter = MonotonicSinusoidalRadialWarpAdapter(
        context.camera.camera_center, args.amplitude, radial_extent
    )

    records = []
    originals = []
    warped = []
    ground_truth = []
    tx_positions = []
    for quantile, source_row in selected:
        test_offset = int(source_row["test_offset"])
        gt, before, after, tx = render_pair(context, adapter, test_offset)
        pair_mse = float(np.mean((after - before) ** 2))
        original_gt_mse = float(np.mean((before - gt) ** 2))
        warped_gt_mse = float(np.mean((after - gt) ** 2))
        dataset_index = str(context.scene.test_set.dataset_index[test_offset])

        ground_truth.append(gt)
        originals.append(before)
        warped.append(after)
        tx_positions.append(tx)
        records.append(
            {
                "selection_quantile": quantile,
                "test_offset": test_offset,
                "dataset_index": dataset_index,
                "tx_position": tx.tolist(),
                "prediction_pair_mse": pair_mse,
                "prediction_max_abs": float(np.max(np.abs(after - before))),
                "original_gt_mse": original_gt_mse,
                "warped_gt_mse": warped_gt_mse,
                "full_sweep_pair_mse": float(source_row["prediction_pair_mse"]),
            }
        )

    originals = np.stack(originals)
    warped = np.stack(warped)
    ground_truth = np.stack(ground_truth)
    tx_positions = np.stack(tx_positions)
    all_predictions = np.concatenate((originals.ravel(), warped.ravel()))
    display_vmax = float(np.percentile(all_predictions, 99.8))
    display_vmax = max(display_vmax, 1.0e-6)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    image = None
    if args.projection == "circular":
        fig, axes = plt.subplots(
            4,
            2,
            figsize=(8.8, 12.2),
            subplot_kw={"projection": "polar"},
        )
        theta_edges = np.linspace(0.0, 2.0 * np.pi, 361)
        radius_edges = np.linspace(0.0, 1.0, 91)
        radius_grid, theta_grid = np.meshgrid(radius_edges, theta_edges)
        outline_theta = np.linspace(0.0, 2.0 * np.pi, 721)
        for row_index, record in enumerate(records):
            for column_index, canvas in enumerate(
                (originals[row_index], warped[row_index])
            ):
                axis = axes[row_index, column_index]
                image = axis.pcolormesh(
                    theta_grid,
                    radius_grid,
                    np.flipud(canvas).T,
                    cmap="turbo",
                    shading="flat",
                    vmin=0.0,
                    vmax=display_vmax,
                    rasterized=True,
                )
                axis.set_ylim(0.0, 1.0)
                axis.grid(False)
                axis.set_axis_off()
                axis.plot(
                    outline_theta,
                    np.ones_like(outline_theta),
                    color="#303030",
                    linewidth=0.65,
                )
            axes[row_index, 0].text(
                0.5,
                -0.075,
                f"Tx {record['dataset_index']}  |  q={record['selection_quantile']:.2f}",
                transform=axes[row_index, 0].transAxes,
                ha="center",
                va="top",
                fontsize=10,
                fontweight="bold",
            )
            axes[row_index, 1].text(
                0.5,
                -0.075,
                f"pair MSE {record['prediction_pair_mse']:.2e}",
                transform=axes[row_index, 1].transAxes,
                ha="center",
                va="top",
                fontsize=10,
                fontweight="bold",
            )
        axes[0, 0].set_title("Before warp", fontweight="bold", pad=16)
        axes[0, 1].set_title(
            f"After sinusoidal warp ($a={args.amplitude:.2f}$)",
            fontweight="bold",
            pad=16,
        )
        fig.subplots_adjust(
            left=0.055,
            right=0.945,
            top=0.955,
            bottom=0.075,
            hspace=0.20,
            wspace=0.12,
        )
        colorbar_axis = fig.add_axes((0.24, 0.026, 0.52, 0.014))
    else:
        fig, axes = plt.subplots(
            4, 2, figsize=(13.0, 8.8), sharex=True, sharey=True
        )
        extent = (-180, 180, 0, 90)
        for row_index, record in enumerate(records):
            for column_index, canvas in enumerate(
                (originals[row_index], warped[row_index])
            ):
                axis = axes[row_index, column_index]
                image = axis.imshow(
                    canvas,
                    origin="lower",
                    extent=extent,
                    aspect="auto",
                    cmap="turbo",
                    vmin=0.0,
                    vmax=display_vmax,
                    interpolation="nearest",
                )
                axis.set_xlim(-180, 180)
                axis.set_ylim(0, 90)
                axis.set_xticks((-180, -90, 0, 90, 180))
                axis.set_yticks((0, 45, 90))
                axis.grid(False)
                for spine in axis.spines.values():
                    spine.set_linewidth(0.8)
            axes[row_index, 0].text(
                0.012,
                0.92,
                f"Tx {record['dataset_index']}  |  q={record['selection_quantile']:.2f}",
                transform=axes[row_index, 0].transAxes,
                ha="left",
                va="top",
                color="white",
                fontsize=9.5,
                fontweight="bold",
                bbox={
                    "facecolor": "black",
                    "alpha": 0.55,
                    "pad": 2.5,
                    "edgecolor": "none",
                },
            )
            axes[row_index, 1].text(
                0.988,
                0.92,
                f"pair MSE {record['prediction_pair_mse']:.2e}",
                transform=axes[row_index, 1].transAxes,
                ha="right",
                va="top",
                color="white",
                fontsize=9.5,
                fontweight="bold",
                bbox={
                    "facecolor": "black",
                    "alpha": 0.55,
                    "pad": 2.5,
                    "edgecolor": "none",
                },
            )
            axes[row_index, 0].set_ylabel("Elevation (deg)")
        axes[0, 0].set_title("Before warp", fontweight="bold", pad=8)
        axes[0, 1].set_title(
            f"After sinusoidal warp ($a={args.amplitude:.2f}$)",
            fontweight="bold",
            pad=8,
        )
        axes[-1, 0].set_xlabel("Azimuth (deg)")
        axes[-1, 1].set_xlabel("Azimuth (deg)")
        for row_index in range(4):
            axes[row_index, 1].tick_params(labelleft=False)
        fig.subplots_adjust(
            left=0.075,
            right=0.975,
            top=0.93,
            bottom=0.105,
            hspace=0.24,
            wspace=0.06,
        )
        colorbar_axis = fig.add_axes((0.26, 0.035, 0.48, 0.018))

    colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Rendered spatial-spectrum magnitude", labelpad=4)
    colorbar.ax.tick_params(labelsize=9)

    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=args.dpi, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(
        output_stem.with_suffix(".npz"),
        ground_truth=ground_truth,
        prediction_original=originals,
        prediction_warped=warped,
        tx_positions=tx_positions,
        test_offsets=np.asarray([record["test_offset"] for record in records]),
        dataset_indices=np.asarray([record["dataset_index"] for record in records]),
        selection_quantiles=np.asarray(args.quantiles, dtype=np.float32),
    )
    metadata = {
        "selection": "nearest samples to pair-MSE quantiles in the full 1225-Tx sweep",
        "amplitude": args.amplitude,
        "radial_extent_D": radial_extent,
        "display_vmin": 0.0,
        "display_vmax_percentile": 99.8,
        "display_vmax": display_vmax,
        "projection": args.projection,
        "records": records,
        "outputs": {
            "png": str(png_path),
            "pdf": str(pdf_path),
            "npz": str(output_stem.with_suffix(".npz")),
        },
    }
    output_stem.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

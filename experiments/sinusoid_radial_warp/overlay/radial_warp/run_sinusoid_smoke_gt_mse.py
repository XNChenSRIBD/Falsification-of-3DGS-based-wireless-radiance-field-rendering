#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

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
    tensor_digest,
    write_csv,
)
from radial_warp.warp_adapter import MonotonicSinusoidalRadialWarpAdapter


DEFAULT_AMPLITUDES = (-0.25, -0.15, -0.08, 0.08, 0.15, 0.25)


def describe(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--amplitudes", type=float, nargs="+", default=DEFAULT_AMPLITUDES)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    context = build_context(load_config(args.config))
    output.mkdir(parents=True, exist_ok=True)
    total = len(context.scene.test_set)
    offsets = np.linspace(0, total - 1, args.count, dtype=int).tolist()
    digest_before = tensor_digest(context.gaussians, context.deform)

    original_predictions = []
    ground_truth = []
    original_mse = []
    active_union = torch.zeros(
        context.gaussians.get_xyz.shape[0], dtype=torch.bool, device="cuda"
    )
    for order, test_offset in enumerate(offsets):
        gt, tx = context.scene.test_set[test_offset]
        effective = compute_effective_primitives(context.gaussians, context.deform, tx.cuda())
        package = render_effective(context, effective)
        prediction = spectrum_from_package(package).cpu().numpy().astype(np.float32)
        gt_np = gt.numpy().astype(np.float32)
        original_predictions.append(prediction)
        ground_truth.append(gt_np)
        original_mse.append(float(np.mean((prediction - gt_np) ** 2)))
        active_union |= package["radii"] > 0
        if (order + 1) % args.progress_every == 0 or order + 1 == len(offsets):
            print(f"ORIGINAL {order + 1}/{len(offsets)}", flush=True)

    rx = context.camera.camera_center.reshape(1, 3)
    distances = torch.linalg.vector_norm(context.gaussians.get_xyz - rx, dim=1)
    radial_extent = 1.05 * float(distances[active_union].max().item())
    rows = []
    summaries = []

    for amplitude in args.amplitudes:
        adapter = MonotonicSinusoidalRadialWarpAdapter(
            context.camera.camera_center, amplitude, radial_extent
        )
        warped_values = []
        differences = []
        ratio_min = None
        ratio_max = None
        for order, test_offset in enumerate(offsets):
            _gt, tx = context.scene.test_set[test_offset]
            effective = compute_effective_primitives(context.gaussians, context.deform, tx.cuda())
            warped_effective = adapter.warp_effective_primitives(effective)
            warped = spectrum_from_package(
                render_effective(context, warped_effective)
            ).cpu().numpy()
            warped_mse = float(np.mean((warped - ground_truth[order]) ** 2))
            difference = warped_mse - original_mse[order]
            warped_values.append(warped_mse)
            differences.append(difference)

            radial_ratio = torch.linalg.vector_norm(
                warped_effective.means3d - rx, dim=1
            ) / (distances + 1.0e-12)
            current_min = float(radial_ratio.min().item())
            current_max = float(radial_ratio.max().item())
            ratio_min = current_min if ratio_min is None else min(ratio_min, current_min)
            ratio_max = current_max if ratio_max is None else max(ratio_max, current_max)
            rows.append(
                {
                    "amplitude": amplitude,
                    "sample_order": order,
                    "test_offset": test_offset,
                    "dataset_index": str(context.scene.test_set.dataset_index[test_offset]),
                    "original_gt_mse": original_mse[order],
                    "warped_gt_mse": warped_mse,
                    "warped_minus_original": difference,
                    "warped_over_original": warped_mse / max(original_mse[order], 1.0e-30),
                    "prediction_pair_mse": float(
                        np.mean((warped - original_predictions[order]) ** 2)
                    ),
                    "prediction_max_abs": float(
                        np.max(np.abs(warped - original_predictions[order]))
                    ),
                }
            )
            if (order + 1) % args.progress_every == 0 or order + 1 == len(offsets):
                print(
                    f"SINUSOID a={amplitude:+.2f} {order + 1}/{len(offsets)}",
                    flush=True,
                )

        summaries.append(
            {
                "amplitude": amplitude,
                "radial_ratio_min": ratio_min,
                "radial_ratio_max": ratio_max,
                "warped_gt_mse": describe(warped_values),
                "warped_minus_original": describe(differences),
                "mean_relative_change": float(
                    np.mean(warped_values) / np.mean(original_mse) - 1.0
                ),
                "median_relative_change": float(
                    np.median(warped_values) / np.median(original_mse) - 1.0
                ),
                "warped_better_count": int(sum(value < 0 for value in differences)),
                "warped_worse_count": int(sum(value > 0 for value in differences)),
            }
        )

    write_csv(output / "per_tx_mse.csv", rows)
    write_csv(
        output / "summary.csv",
        [
            {
                "amplitude": item["amplitude"],
                "radial_ratio_min": item["radial_ratio_min"],
                "radial_ratio_max": item["radial_ratio_max"],
                "original_mse_mean": float(np.mean(original_mse)),
                "original_mse_p50": float(np.median(original_mse)),
                "warped_mse_mean": item["warped_gt_mse"]["mean"],
                "warped_mse_p50": item["warped_gt_mse"]["p50"],
                "mse_delta_mean": item["warped_minus_original"]["mean"],
                "mse_delta_p50": item["warped_minus_original"]["p50"],
                "mean_relative_change": item["mean_relative_change"],
                "warped_better_count": item["warped_better_count"],
                "warped_worse_count": item["warped_worse_count"],
            }
            for item in summaries
        ],
    )
    digest_after = tensor_digest(context.gaussians, context.deform)
    result = {
        "scope": "deterministic evenly spaced subset of the official 1,225-Tx test set",
        "num_samples": len(offsets),
        "test_offsets": offsets,
        "active_union_count": int(active_union.sum().item()),
        "radial_extent_D": radial_extent,
        "original_gt_mse": describe(original_mse),
        "amplitudes": summaries,
        "checkpoint_immutable": digest_before == digest_after,
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if digest_before != digest_after:
        raise RuntimeError("checkpoint changed during sinusoidal smoke test")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np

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
from radial_warp.warp_adapter import FixedRxRadialWarpAdapter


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
    parser.add_argument("--lambda-value", type=float, default=0.8)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    context = build_context(load_config(args.config))
    output.mkdir(parents=True, exist_ok=True)
    total = len(context.scene.test_set)
    offsets = np.linspace(0, total - 1, args.count, dtype=int).tolist()
    adapter = FixedRxRadialWarpAdapter(context.camera.camera_center, args.lambda_value)
    digest_before = tensor_digest(context.gaussians, context.deform)
    rows = []

    for order, test_offset in enumerate(offsets):
        gt, tx = context.scene.test_set[test_offset]
        gt_np = gt.numpy().astype(np.float32)
        effective = compute_effective_primitives(context.gaussians, context.deform, tx.cuda())
        original = spectrum_from_package(render_effective(context, effective)).cpu().numpy()
        warped_effective = adapter.warp_effective_primitives(effective, "full")
        warped = spectrum_from_package(render_effective(context, warped_effective)).cpu().numpy()
        original_mse = float(np.mean((original - gt_np) ** 2))
        warped_mse = float(np.mean((warped - gt_np) ** 2))
        rows.append(
            {
                "sample_order": order,
                "test_offset": test_offset,
                "dataset_index": str(context.scene.test_set.dataset_index[test_offset]),
                "original_gt_mse": original_mse,
                "warped_gt_mse": warped_mse,
                "warped_minus_original": warped_mse - original_mse,
                "warped_over_original": warped_mse / max(original_mse, 1.0e-30),
                "prediction_pair_mse": float(np.mean((warped - original) ** 2)),
                "prediction_max_abs": float(np.max(np.abs(warped - original))),
            }
        )
        print(f"SMOKE {order + 1}/{len(offsets)}", flush=True)

    write_csv(output / "per_tx_mse.csv", rows)
    original_values = [row["original_gt_mse"] for row in rows]
    warped_values = [row["warped_gt_mse"] for row in rows]
    differences = [row["warped_minus_original"] for row in rows]
    digest_after = tensor_digest(context.gaussians, context.deform)
    summary = {
        "scope": "deterministic evenly spaced subset of the official 1,225-Tx test set",
        "num_samples": len(rows),
        "test_offsets": offsets,
        "lambda": args.lambda_value,
        "original_gt_mse": describe(original_values),
        "warped_gt_mse": describe(warped_values),
        "warped_minus_original": describe(differences),
        "mean_relative_change": float(np.mean(warped_values) / np.mean(original_values) - 1.0),
        "median_relative_change": float(np.median(warped_values) / np.median(original_values) - 1.0),
        "warped_better_count": int(sum(value < 0 for value in differences)),
        "warped_worse_count": int(sum(value > 0 for value in differences)),
        "exact_tie_count": int(sum(value == 0 for value in differences)),
        "checkpoint_immutable": digest_before == digest_after,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if digest_before != digest_after:
        raise RuntimeError("checkpoint changed during smoke test")


if __name__ == "__main__":
    main()

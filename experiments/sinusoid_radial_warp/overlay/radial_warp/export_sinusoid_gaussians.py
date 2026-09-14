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
)
from radial_warp.warp_adapter import MonotonicSinusoidalRadialWarpAdapter


def to_numpy(value):
    return value.detach().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--test-offset", type=int, default=399)
    parser.add_argument("--amplitude", type=float, default=0.25)
    parser.add_argument("--radial-extent", type=float, default=24.4030011177063)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    context = build_context(load_config(args.config))
    gt, tx = context.scene.test_set[args.test_offset]
    tx_cuda = tx.cuda()

    effective = compute_effective_primitives(context.gaussians, context.deform, tx_cuda)
    original_package = render_effective(context, effective)
    adapter = MonotonicSinusoidalRadialWarpAdapter(
        context.camera.camera_center,
        args.amplitude,
        args.radial_extent,
    )
    warped_effective = adapter.warp_effective_primitives(effective)
    warped_package = render_effective(context, warped_effective)

    original_prediction = spectrum_from_package(original_package)
    warped_prediction = spectrum_from_package(warped_package)
    gt_cuda = gt.cuda()
    original_mse = float(torch.mean((original_prediction - gt_cuda) ** 2).item())
    warped_mse = float(torch.mean((warped_prediction - gt_cuda) ** 2).item())
    pair_mse = float(torch.mean((warped_prediction - original_prediction) ** 2).item())

    original_radii = original_package["radii"]
    warped_radii = warped_package["radii"]
    active = (original_radii > 0) | (warped_radii > 0)
    index = torch.nonzero(active, as_tuple=False).flatten()
    rx = context.camera.camera_center.reshape(1, 3)
    original_distance = torch.linalg.vector_norm(effective.means3d - rx, dim=1)
    warped_distance = torch.linalg.vector_norm(warped_effective.means3d - rx, dim=1)
    radial_ratio = warped_distance / (original_distance + 1.0e-12)
    signal_norm = torch.linalg.vector_norm(effective.signal.reshape(effective.signal.shape[0], -1), dim=1)

    np.savez_compressed(
        output,
        gaussian_index=to_numpy(index),
        means_original=to_numpy(effective.means3d[index]),
        means_warped=to_numpy(warped_effective.means3d[index]),
        scales_original=to_numpy(effective.scales[index]),
        scales_warped=to_numpy(warped_effective.scales[index]),
        rotations=to_numpy(effective.rotations[index]),
        opacity=to_numpy(effective.opacity[index]).reshape(-1),
        signal_norm=to_numpy(signal_norm[index]),
        radii_original=to_numpy(original_radii[index]),
        radii_warped=to_numpy(warped_radii[index]),
        radial_ratio=to_numpy(radial_ratio[index]),
        rx=to_numpy(context.camera.camera_center),
        tx=to_numpy(tx),
        gt=to_numpy(gt),
        prediction_original=to_numpy(original_prediction),
        prediction_warped=to_numpy(warped_prediction),
    )

    metadata = {
        "test_offset": args.test_offset,
        "dataset_index": str(context.scene.test_set.dataset_index[args.test_offset]),
        "amplitude": args.amplitude,
        "radial_extent": args.radial_extent,
        "total_gaussians": int(effective.means3d.shape[0]),
        "active_union_gaussians": int(index.numel()),
        "original_mse": original_mse,
        "warped_mse": warped_mse,
        "prediction_pair_mse": pair_mse,
        "radial_ratio_min": float(radial_ratio[index].min().item()),
        "radial_ratio_max": float(radial_ratio[index].max().item()),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

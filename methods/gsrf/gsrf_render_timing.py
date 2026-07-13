import argparse
import csv
import json
import os
import re
import time
from argparse import ArgumentParser

import numpy as np
import torch
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams, load_config
from gaussian_renderer import render_rfid as render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state


def stats_dict(values_ms):
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 6),
        "std_ms": round(float(arr.std()), 6),
        "min_ms": round(float(arr.min()), 6),
        "p25_ms": round(float(np.percentile(arr, 25)), 6),
        "p50_ms": round(float(np.percentile(arr, 50)), 6),
        "p75_ms": round(float(np.percentile(arr, 75)), 6),
        "p90_ms": round(float(np.percentile(arr, 90)), 6),
        "p95_ms": round(float(np.percentile(arr, 95)), 6),
        "p99_ms": round(float(np.percentile(arr, 99)), 6),
        "max_ms": round(float(arr.max()), 6),
        "total_timed_s": round(float(arr.sum() / 1000.0), 6),
        "throughput_fps_by_mean": round(float(1000.0 / arr.mean()), 6),
    }


def build_gsrf_args(config_path, input_data_folder, model_path, iterations):
    yaml_cfg = load_config(config_path)
    random_seed = (yaml_cfg or {}).get("random_seed", 8371)

    parser = ArgumentParser(description="GSRF RFID timing parameters")
    parser.add_argument("--config", type=str, default=config_path)
    model_para_cls = ModelParams(parser, yaml_cfg=yaml_cfg)
    optimization_para_cls = OptimizationParams(parser, yaml_cfg=yaml_cfg)
    pipeline_para_cls = PipelineParams(parser, yaml_cfg=yaml_cfg)

    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--quiet", action="store_true", default=False)
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)

    argv = [
        "--config",
        config_path,
        "--input_data_folder",
        input_data_folder,
        "--model_path",
        model_path,
    ]
    if iterations is not None:
        argv.extend(["--iterations", str(iterations)])

    gsrf_args = parser.parse_args(argv)
    gsrf_args.source_path = os.path.join(gsrf_args.input_data_folder, gsrf_args.dataset)
    gsrf_args.model_path = model_path

    return (
        gsrf_args,
        random_seed,
        model_para_cls.extract(gsrf_args),
        optimization_para_cls.extract(gsrf_args),
        pipeline_para_cls.extract(gsrf_args),
    )


def main():
    parser = argparse.ArgumentParser(description="Time RFID render calls for a pretrained GSRF checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input_data_folder", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    (
        gsrf_args,
        random_seed,
        model_para_args,
        optimization_para_args,
        pipeline_para_args,
    ) = build_gsrf_args(args.config, args.input_data_folder, args.model_path, args.iterations)

    checkpoint = args.checkpoint or os.path.join(args.model_path, f"chkpnt{args.iterations}.pth")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    safe_state(gsrf_args.quiet, random_seed, torch.device(gsrf_args.data_device))
    torch.autograd.set_detect_anomaly(gsrf_args.detect_anomaly)

    match = re.search(r"(\d+)", os.path.basename(checkpoint))
    if not match:
        raise ValueError(f"Could not infer iteration from checkpoint name: {checkpoint}")

    gaussians = GaussianModel(model_para_args)
    scene = Scene(model_para_args, gaussians, load_iteration=match.group(1), shuffle=True)
    model_params, _ = torch.load(checkpoint)
    gaussians.restore(model_params, optimization_para_args)

    viewpoints = scene.getTestSpectrums().copy()
    if args.limit is not None:
        viewpoints = viewpoints[: args.limit]

    names = []
    times_ms = []

    with torch.no_grad():
        warmup_views = viewpoints[: min(args.warmup, len(viewpoints))]
        for viewpoint_cam in tqdm(warmup_views, desc="Warmup", leave=False):
            _ = render(viewpoint_cam, gaussians, pipeline_para_args)
        torch.cuda.synchronize()

        for viewpoint_cam in tqdm(viewpoints, desc="Timing"):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = render(viewpoint_cam, gaussians, pipeline_para_args)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            names.append(viewpoint_cam.spectrum_name)
            times_ms.append(elapsed_ms)

    csv_dir = os.path.join(args.output_dir, "csv")
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, "render_time_wall_ms.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "gt_name", "render_time_wall_ms"])
        for idx, (name, elapsed_ms) in enumerate(zip(names, times_ms)):
            writer.writerow([idx, name, f"{elapsed_ms:.6f}"])

    first_view = viewpoints[0] if viewpoints else None
    summary = {
        "checkpoint": checkpoint,
        "num_test_samples": len(times_ms),
        "warmup_samples": len(warmup_views),
        "num_gaussians": int(gaussians.get_xyz.shape[0]),
        "spectrum_shape_hw": [int(first_view.height), int(first_view.width)] if first_view else None,
        "timing_method": "wall-clock per render call with torch.cuda.synchronize before and after each call",
        "render_time": stats_dict(times_ms),
        "csv": csv_path,
    }
    summary_path = os.path.join(args.output_dir, "render_time_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
import os
import re
import time
from argparse import ArgumentParser

import torch

from arguments import ModelParams, OptimizationParams, PipelineParams, load_config
from gaussian_renderer import render_rfid as render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state


def build_gsrf_args(config_path, input_data_folder, model_path, iterations, dataset=None, split_method=None):
    yaml_cfg = load_config(config_path)
    random_seed = (yaml_cfg or {}).get("random_seed", 8371)

    parser = ArgumentParser(description="GSRF RFID single render timing parameters")
    parser.add_argument("--config", type=str, default=config_path)
    model_para_cls = ModelParams(parser, yaml_cfg=yaml_cfg)
    optimization_para_cls = OptimizationParams(parser, yaml_cfg=yaml_cfg)
    pipeline_para_cls = PipelineParams(parser, yaml_cfg=yaml_cfg)

    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--quiet", action="store_true", default=False)
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)

    argv = ["--config", config_path, "--input_data_folder", input_data_folder, "--model_path", model_path]
    if dataset:
        argv.extend(["--dataset", dataset])
    if split_method:
        argv.extend(["--split_method", split_method])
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
    parser = argparse.ArgumentParser(description="Benchmark one GSRF RFID render repeatedly.")
    parser.add_argument("--config", default="arguments/configs/rfid/exp1.yaml")
    parser.add_argument("--input_data_folder", default="data")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split_method", default=None)
    parser.add_argument("--model_path", default="weights/rfid")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    (
        gsrf_args,
        random_seed,
        model_para_args,
        optimization_para_args,
        pipeline_para_args,
    ) = build_gsrf_args(
        args.config,
        args.input_data_folder,
        args.model_path,
        args.iterations,
        dataset=args.dataset,
        split_method=args.split_method,
    )

    checkpoint = args.checkpoint or os.path.join(args.model_path, f"chkpnt{args.iterations}.pth")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(checkpoint)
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
    viewpoint = viewpoints[int(args.sample) % len(viewpoints)]

    with torch.no_grad():
        for _ in range(args.warmup):
            render(viewpoint, gaussians, pipeline_para_args)["render"]
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.repeats):
            render(viewpoint, gaussians, pipeline_para_args)["render"]
        end.record()
        torch.cuda.synchronize()
        cuda_event_ms = start.elapsed_time(end) / args.repeats

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.repeats):
            render(viewpoint, gaussians, pipeline_para_args)["render"]
        torch.cuda.synchronize()
        wall_loop_ms = (time.perf_counter() - t0) * 1000.0 / args.repeats

        per_call = []
        single_repeats = min(args.repeats, 200)
        for _ in range(single_repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            render(viewpoint, gaussians, pipeline_para_args)["render"]
            torch.cuda.synchronize()
            per_call.append((time.perf_counter() - t0) * 1000.0)

    result = {
        "checkpoint": checkpoint,
        "device": "cuda",
        "sample_offset": int(args.sample) % len(viewpoints),
        "spectrum_name": viewpoint.spectrum_name,
        "output_shape_hw": [int(viewpoint.height), int(viewpoint.width)],
        "num_gaussians": int(gaussians.get_xyz.shape[0]),
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "cuda_event_ms_per_render": float(cuda_event_ms),
        "wall_loop_ms_per_render": float(wall_loop_ms),
        "wall_single_call_mean_ms": float(torch.tensor(per_call).mean().item()),
        "wall_single_call_p50_ms": float(torch.tensor(per_call).median().item()),
        "cuda_event_renders_per_second": float(1000.0 / cuda_event_ms),
        "wall_loop_renders_per_second": float(1000.0 / wall_loop_ms),
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()

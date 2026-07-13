import argparse
import json
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from scene import DeformModel, GaussianModel, Scene
from utils.generate_camera import generate_new_cam


def main():
    parser = argparse.ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--include-magnitude", action="store_true")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.cuda.set_device(0)

    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    gaussians.gaussian_init()
    scene = Scene(dataset, gaussians)
    scene.dataset_init()
    model_params, iteration = torch.load(args.checkpoint)
    gaussians.restore(model_params, opt)

    deform = DeformModel()
    deform.deform.eval()

    test_set = scene.test_set
    _, tx_pos = test_set[args.sample_offset]
    tx_pos = tx_pos.cuda().unsqueeze(0)

    r_o = scene.r_o
    gateway_orientation = scene.gateway_orientation
    rotation = torch.from_numpy(Rotation.from_quat(gateway_orientation).as_matrix()).float()
    viewpoint_cam = generate_new_cam(rotation, r_o)
    background = torch.zeros((3), dtype=torch.float32, device="cuda")
    n_gaussians = gaussians.get_xyz.shape[0]
    xyz_detached = gaussians.get_xyz.detach()

    def forward_once():
        time_input = tx_pos.expand(n_gaussians, -1)
        d_xyz, d_rotation, d_scaling, d_signal = deform.step(xyz_detached, time_input)
        image = render(
            viewpoint_cam,
            gaussians,
            pipe,
            background,
            d_xyz,
            d_rotation,
            d_scaling,
            d_signal,
        )["render"]
        if args.include_magnitude:
            spectrum = torch.abs(image[0] + 1j * image[1])
            return spectrum
        return image

    for _ in range(args.warmup):
        forward_once()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.repeats):
        forward_once()
    end.record()
    torch.cuda.synchronize()
    cuda_ms = start.elapsed_time(end) / args.repeats

    wall_samples = []
    for _ in range(50):
        torch.cuda.synchronize()
        wall_start = torch.cuda.Event(enable_timing=True)
        wall_end = torch.cuda.Event(enable_timing=True)
        wall_start.record()
        forward_once()
        wall_end.record()
        torch.cuda.synchronize()
        wall_samples.append(wall_start.elapsed_time(wall_end))

    result = {
        "checkpoint": args.checkpoint,
        "checkpoint_iteration": int(iteration),
        "device": "cuda",
        "sample_offset": int(args.sample_offset),
        "num_gaussians": int(n_gaussians),
        "output_shape": list(forward_once().shape),
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "include_magnitude": bool(args.include_magnitude),
        "cuda_event_ms_per_tx": float(cuda_ms),
        "single_call_event_mean_ms": float(np.mean(wall_samples)),
        "single_call_event_p50_ms": float(np.percentile(wall_samples, 50)),
        "spectra_per_second": float(1000.0 / cuda_ms),
        "note": "WRF-GSplus checkpoint does not include trained deform weights in the public training script; this benchmarks the same forward graph with a freshly initialized DeformModel.",
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

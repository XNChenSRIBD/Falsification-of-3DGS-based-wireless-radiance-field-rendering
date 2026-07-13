import argparse
import json
import os

import torch
from scipy.spatial.transform import Rotation

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from scene import DeformModel, GaussianModel, Scene
from utils.generate_camera import generate_new_cam


def time_cuda(fn, warmup=100, repeats=1000):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        torch.cuda.synchronize()
    return float(start.elapsed_time(end) / repeats)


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

    _, tx_pos = scene.test_set[args.sample_offset]
    tx_pos = tx_pos.cuda().unsqueeze(0)
    n_gaussians = gaussians.get_xyz.shape[0]
    xyz_detached = gaussians.get_xyz.detach()
    time_input = tx_pos.expand(n_gaussians, -1)

    rotation = torch.from_numpy(Rotation.from_quat(scene.gateway_orientation).as_matrix()).float()
    viewpoint_cam = generate_new_cam(rotation, scene.r_o)
    background = torch.zeros((3), dtype=torch.float32, device="cuda")

    def deform_once():
        return deform.step(xyz_detached, time_input)

    d_xyz, d_rotation, d_scaling, d_signal = deform_once()

    def render_only():
        return render(
            viewpoint_cam,
            gaussians,
            pipe,
            background,
            d_xyz,
            d_rotation,
            d_scaling,
            d_signal,
        )["render"]

    image = render_only()

    def magnitude_only():
        return torch.abs(image[0] + 1j * image[1])

    def full_forward():
        d_xyz_i, d_rotation_i, d_scaling_i, d_signal_i = deform_once()
        image_i = render(
            viewpoint_cam,
            gaussians,
            pipe,
            background,
            d_xyz_i,
            d_rotation_i,
            d_scaling_i,
            d_signal_i,
        )["render"]
        return torch.abs(image_i[0] + 1j * image_i[1])

    result = {
        "checkpoint": args.checkpoint,
        "checkpoint_iteration": int(iteration),
        "num_gaussians": int(n_gaussians),
        "output_shape_hw": [int(viewpoint_cam.image_height), int(viewpoint_cam.image_width)],
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "cuda_event_ms": {
            "deform_only": time_cuda(deform_once, args.warmup, args.repeats),
            "cuda_rasterizer_only_fixed_deform": time_cuda(render_only, args.warmup, args.repeats),
            "magnitude_only": time_cuda(magnitude_only, args.warmup, args.repeats),
            "full_deform_render_magnitude": time_cuda(full_forward, args.warmup, args.repeats),
        },
        "note": "The public WRF-GSplus checkpoint does not save trained deform weights; timing uses the same graph with freshly initialized DeformModel. Rasterizer timing is the C++/CUDA diff-gaussian-rasterization path.",
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

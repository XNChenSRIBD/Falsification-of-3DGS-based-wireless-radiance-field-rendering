import argparse
import os
import re
from argparse import ArgumentParser

import torch

from arguments import ModelParams, OptimizationParams, PipelineParams, load_config
from gaussian_renderer import render_rfid as render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state


def build_args(config_path, input_data_folder, model_path, iterations):
    yaml_cfg = load_config(config_path)
    random_seed = (yaml_cfg or {}).get("random_seed", 8371)

    parser = ArgumentParser(description="GSRF RFID TX/RX diagnostic")
    parser.add_argument("--config", type=str, default=config_path)
    model_cls = ModelParams(parser, yaml_cfg=yaml_cfg)
    opt_cls = OptimizationParams(parser, yaml_cfg=yaml_cfg)
    pipe_cls = PipelineParams(parser, yaml_cfg=yaml_cfg)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--quiet", action="store_true", default=False)
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)

    argv = [
        "--config", config_path,
        "--input_data_folder", input_data_folder,
        "--model_path", model_path,
        "--iterations", str(iterations),
    ]
    args = parser.parse_args(argv)
    args.source_path = os.path.join(args.input_data_folder, args.dataset)
    args.model_path = model_path
    return (
        args,
        random_seed,
        model_cls.extract(args),
        opt_cls.extract(args),
        pipe_cls.extract(args),
    )


def summarize_diff(name, a, b):
    diff = (a - b).abs()
    print(
        f"{name}: max={diff.max().item():.9g}, "
        f"mean={diff.mean().item():.9g}, "
        f"l2={torch.linalg.vector_norm(diff).item():.9g}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input_data_folder", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--iterations", type=int, default=30000)
    args = parser.parse_args()

    (
        gsrf_args,
        random_seed,
        model_args,
        opt_args,
        pipe_args,
    ) = build_args(args.config, args.input_data_folder, args.model_path, args.iterations)

    checkpoint = os.path.join(args.model_path, f"chkpnt{args.iterations}.pth")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(checkpoint)

    safe_state(gsrf_args.quiet, random_seed, torch.device(gsrf_args.data_device))

    match = re.search(r"(\d+)", os.path.basename(checkpoint))
    gaussians = GaussianModel(model_args)
    scene = Scene(model_args, gaussians, load_iteration=match.group(1), shuffle=False)
    model_params, _ = torch.load(checkpoint)
    gaussians.restore(model_params, opt_args)

    views = scene.getTestSpectrums().copy()
    if len(views) < 2:
        views = scene.getTrainSpectrums().copy()
    v0 = views[0]
    v1 = views[1]

    device = gaussians.get_xyz.device
    dtype = gaussians.get_xyz.dtype
    tx0 = v0.T_tx.to(device=device, dtype=dtype)
    tx1 = v1.T_tx.to(device=device, dtype=dtype)
    rx0 = v0.T_rx.to(device=device, dtype=dtype)

    with torch.no_grad():
        y0 = render(v0, gaussians, pipe_args)["render"]
        y_same_tx_changed_rx = render(
            v0._replace(T_rx=(rx0 + torch.tensor([1.0, -2.0, 0.5], device=device, dtype=dtype)).cpu()),
            gaussians,
            pipe_args,
        )["render"]
        y_changed_tx_same_rx = render(
            v0._replace(T_tx=tx1.cpu(), T_rx=rx0.cpu()),
            gaussians,
            pipe_args,
        )["render"]
        y_v1 = render(v1, gaussians, pipe_args)["render"]

    print(f"v0 name={v0.spectrum_name}")
    print(f"v1 name={v1.spectrum_name}")
    print(f"v0 TX={tx0.detach().cpu().tolist()}")
    print(f"v1 TX={tx1.detach().cpu().tolist()}")
    print(f"v0 RX={rx0.detach().cpu().tolist()}")
    summarize_diff("same TX, changed RX", y0, y_same_tx_changed_rx)
    summarize_diff("changed TX, same RX", y0, y_changed_tx_same_rx)
    summarize_diff("different sample render", y0, y_v1)


if __name__ == "__main__":
    main()

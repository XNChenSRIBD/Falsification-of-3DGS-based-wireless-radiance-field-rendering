import argparse
import os
import re
from argparse import ArgumentParser

import torch
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams, load_config
from gaussian_renderer import render_rfid as render
from scene import GaussianModel, Scene
from utils.data_painter import paint_hemisphere_spectrum
from utils.general_utils import safe_state


def build_gsrf_args(config_path, input_data_folder, model_path, iterations):
    yaml_cfg = load_config(config_path)
    random_seed = (yaml_cfg or {}).get("random_seed", 8371)

    parser = ArgumentParser(description="GSRF RFID hemisphere sample parameters")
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
    parser = argparse.ArgumentParser(description="Render selected RFID spectra as hemisphere plots.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input_data_folder", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--sample_stride", type=int, default=50)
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

    match = re.search(r"(\d+)", os.path.basename(checkpoint))
    if not match:
        raise ValueError(f"Could not infer iteration from checkpoint name: {checkpoint}")

    gaussians = GaussianModel(model_para_args)
    scene = Scene(model_para_args, gaussians, load_iteration=match.group(1), shuffle=True)
    model_params, _ = torch.load(checkpoint)
    gaussians.restore(model_params, optimization_para_args)

    viewpoints = scene.getTestSpectrums().copy()
    if args.names:
        wanted = set(args.names)
        selected = [view for view in viewpoints if view.spectrum_name in wanted]
    else:
        selected = [
            view for idx, view in enumerate(viewpoints)
            if idx % args.sample_stride == 0 or idx == len(viewpoints) - 1
        ]

    hemi_dir = os.path.join(args.output_dir, "rendered_hemisphere")
    os.makedirs(hemi_dir, exist_ok=True)

    with torch.no_grad():
        for viewpoint_cam in tqdm(selected, desc="Hemisphere"):
            render_pkg = render(viewpoint_cam, gaussians, pipeline_para_args)
            pred_np = render_pkg["render"].detach().cpu().numpy()
            save_path = os.path.join(hemi_dir, f"{viewpoint_cam.spectrum_name}.png")
            paint_hemisphere_spectrum(pred_np, save_path=save_path)

    print(f"Saved {len(selected)} hemisphere plots to {hemi_dir}")


if __name__ == "__main__":
    main()

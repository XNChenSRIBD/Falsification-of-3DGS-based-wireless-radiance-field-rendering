import argparse
import json
import os
import re
from argparse import ArgumentParser

import torch

from arguments import ModelParams, OptimizationParams, PipelineParams, load_config
from complex_gaussian_tracer import ComplexGaussianTracer, ComplexGaussianTracerSettings
from gaussian_renderer import calculate_gaussian_radii, create_sphere_rays
from scene import GaussianModel, Scene
from utils.fle_utils import eval_fle
from utils.general_utils import safe_state


def build_gsrf_args(config_path, input_data_folder, model_path, iterations):
    yaml_cfg = load_config(config_path)
    random_seed = (yaml_cfg or {}).get("random_seed", 8371)
    parser = ArgumentParser(description="GSRF RFID timing breakdown parameters")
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
    if iterations is not None:
        argv.extend(["--iterations", str(iterations)])
    args = parser.parse_args(argv)
    args.source_path = os.path.join(args.input_data_folder, args.dataset)
    args.model_path = model_path
    return (
        args,
        random_seed,
        model_para_cls.extract(args),
        optimization_para_cls.extract(args),
        pipeline_para_cls.extract(args),
    )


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
    parser.add_argument("--config", default="arguments/configs/rfid/exp1.yaml")
    parser.add_argument("--input_data_folder", default="data")
    parser.add_argument("--model_path", default="weights/rfid")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    (
        gsrf_args,
        random_seed,
        model_args,
        opt_args,
        pipe_args,
    ) = build_gsrf_args(args.config, args.input_data_folder, args.model_path, args.iterations)

    checkpoint = args.checkpoint or os.path.join(args.model_path, f"chkpnt{args.iterations}.pth")
    safe_state(gsrf_args.quiet, random_seed, torch.device(gsrf_args.data_device))
    match = re.search(r"(\d+)", os.path.basename(checkpoint))
    if not match:
        raise ValueError(f"Could not infer iteration from {checkpoint}")

    gaussians = GaussianModel(model_args)
    scene = Scene(model_args, gaussians, load_iteration=match.group(1), shuffle=True)
    model_params, iteration = torch.load(checkpoint)
    gaussians.restore(model_params, opt_args)
    viewpoints = scene.getTestSpectrums().copy()
    viewpoint = viewpoints[int(args.sample) % len(viewpoints)]

    scaling_modifier = 1.0
    radii_scale = 3.0
    radius_rx = pipe_args.radius_rx
    means_3d = gaussians.get_xyz
    fle_coeffs = gaussians.get_features
    attenuation = gaussians.get_attenuation
    tvec_sphere_center = viewpoint.T_tx.to(means_3d.device, dtype=means_3d.dtype)

    def covariance_once():
        return gaussians.get_covariance(scaling_modifier)

    cov3d_precomp, actual_cov3d = covariance_once()

    def rays_once():
        ray_dirs = create_sphere_rays(
            n_azimuth=int(viewpoint.width),
            n_elevation=int(viewpoint.height),
            radius=radius_rx,
        ).to(means_3d.device, dtype=means_3d.dtype)
        return (ray_dirs + tvec_sphere_center[:, None]).permute(1, 0)

    spectrum_3d_fine = rays_once()

    fle_view = fle_coeffs.transpose(1, 2).view(
        -1, gaussians.num_channels, (gaussians.max_fle_degree + 1) ** 2
    )

    def fle_once():
        dir_pp = means_3d - tvec_sphere_center.repeat(means_3d.shape[0], 1)
        dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        fle_re, fle_im = eval_fle(gaussians.active_fle_degree, fle_view, dir_pp_normalized)
        return torch.stack((fle_re, fle_im), dim=1)

    stacked_signal = fle_once()

    def radii_once():
        return calculate_gaussian_radii(actual_cov3d, scale=radii_scale)

    radii = radii_once()

    raster_settings = ComplexGaussianTracerSettings(
        height=int(viewpoint.height),
        width=int(viewpoint.width),
        fle_degree_active=gaussians.active_fle_degree,
        spectrum_3d_fine=spectrum_3d_fine,
        sphere_center=tvec_sphere_center,
        sphere_radius=radius_rx,
        debug=pipe_args.debug,
        gaus_radii=radii,
    )
    rasterizer = ComplexGaussianTracer(raster_settings=raster_settings)

    def tracer_once():
        return rasterizer(
            means_3d=means_3d,
            cov3d_precomp=cov3d_precomp,
            signal_precomp=stacked_signal,
            attenuation=attenuation,
        )

    complex_image = tracer_once()

    def magnitude_once():
        return torch.sqrt(complex_image[0] ** 2 + complex_image[1] ** 2 + 1e-8)

    def full_render_once():
        cov_i, actual_cov_i = covariance_once()
        spectrum_i = rays_once()
        signal_i = fle_once()
        radii_i = calculate_gaussian_radii(actual_cov_i, scale=radii_scale)
        settings_i = ComplexGaussianTracerSettings(
            height=int(viewpoint.height),
            width=int(viewpoint.width),
            fle_degree_active=gaussians.active_fle_degree,
            spectrum_3d_fine=spectrum_i,
            sphere_center=tvec_sphere_center,
            sphere_radius=radius_rx,
            debug=pipe_args.debug,
            gaus_radii=radii_i,
        )
        complex_i = ComplexGaussianTracer(settings_i)(
            means_3d=means_3d,
            cov3d_precomp=cov_i,
            signal_precomp=signal_i,
            attenuation=attenuation,
        )
        return torch.sqrt(complex_i[0] ** 2 + complex_i[1] ** 2 + 1e-8)

    result = {
        "checkpoint": checkpoint,
        "checkpoint_iteration": int(iteration),
        "sample_offset": int(args.sample) % len(viewpoints),
        "spectrum_name": viewpoint.spectrum_name,
        "num_gaussians": int(means_3d.shape[0]),
        "output_shape_hw": [int(viewpoint.height), int(viewpoint.width)],
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "cuda_event_ms": {
            "covariance_only": time_cuda(covariance_once, args.warmup, args.repeats),
            "ray_grid_only": time_cuda(rays_once, args.warmup, args.repeats),
            "fle_only": time_cuda(fle_once, args.warmup, args.repeats),
            "radii_only": time_cuda(radii_once, args.warmup, args.repeats),
            "complex_cuda_tracer_only_fixed_inputs": time_cuda(tracer_once, args.warmup, args.repeats),
            "magnitude_only": time_cuda(magnitude_once, args.warmup, args.repeats),
            "full_render": time_cuda(full_render_once, args.warmup, args.repeats),
        },
        "note": "The tracer-only entry is the custom complex_gaussian_tracer C++/CUDA extension with fixed precomputed covariances, rays, FLE signal and radii.",
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

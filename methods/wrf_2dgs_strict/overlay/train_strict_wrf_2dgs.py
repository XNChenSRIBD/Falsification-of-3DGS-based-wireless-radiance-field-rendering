import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim
from torch.utils.data import DataLoader

from gaussian_renderer_2d import render
from scene.dataloader import Spectrum_dataset
from scene.deform_model_2d import DeformModel2D
from scene.gaussian_model_2d import GaussianModel2D
from utils.generate_camera import generate_new_cam
from utils.loss_utils import l1_loss, ssim as torch_ssim

try:
    from fused_ssim import fused_ssim

    FUSED_SSIM_AVAILABLE = True
except ImportError:
    FUSED_SSIM_AVAILABLE = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Strict WRF-GS+ query model with direct 2D angular Gaussians"
    )
    parser.add_argument("--data-root", default="./data_test200")
    parser.add_argument("--train-index", default=None)
    parser.add_argument("--test-index", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--initial-gaussians", type=int, default=200_000)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--timing-warmup", type=int, default=30)
    parser.add_argument("--timing-repeats", type=int, default=200)

    # These are copied from WRF-GS+'s OptimizationParams.
    parser.add_argument("--position-lr-init", type=float, default=0.00016)
    parser.add_argument("--position-lr-final", type=float, default=0.0000016)
    parser.add_argument("--position-lr-delay-mult", type=float, default=0.01)
    parser.add_argument("--position-lr-max-steps", type=int, default=30_000)
    parser.add_argument("--deform-lr-max-steps", type=int, default=600_000)
    parser.add_argument("--feature-lr", type=float, default=0.0025)
    parser.add_argument("--opacity-lr", type=float, default=0.025)
    parser.add_argument("--scaling-lr", type=float, default=0.005)
    parser.add_argument("--rotation-lr", type=float, default=0.001)
    parser.add_argument("--exposure-lr-init", type=float, default=0.01)
    parser.add_argument("--exposure-lr-final", type=float, default=0.001)
    parser.add_argument("--exposure-lr-delay-steps", type=int, default=0)
    parser.add_argument("--exposure-lr-delay-mult", type=float, default=0.0)
    parser.add_argument("--percent-dense", type=float, default=0.01)
    parser.add_argument("--lambda-dssim", type=float, default=0.2)
    parser.add_argument("--densification-interval", type=int, default=100)
    parser.add_argument("--opacity-reset-interval", type=int, default=3_000)
    parser.add_argument("--densify-from-iter", type=int, default=500)
    parser.add_argument("--densify-until-iter", type=int, default=15_000)
    parser.add_argument("--densify-grad-threshold", type=float, default=0.0002)
    parser.add_argument("--random-background", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_options(args):
    return SimpleNamespace(
        iterations=args.iterations,
        position_lr_init=args.position_lr_init,
        position_lr_final=args.position_lr_final,
        position_lr_delay_mult=args.position_lr_delay_mult,
        position_lr_max_steps=args.position_lr_max_steps,
        deform_lr_max_steps=args.deform_lr_max_steps,
        feature_lr=args.feature_lr,
        opacity_lr=args.opacity_lr,
        scaling_lr=args.scaling_lr,
        rotation_lr=args.rotation_lr,
        exposure_lr_init=args.exposure_lr_init,
        exposure_lr_final=args.exposure_lr_final,
        exposure_lr_delay_steps=args.exposure_lr_delay_steps,
        exposure_lr_delay_mult=args.exposure_lr_delay_mult,
        percent_dense=args.percent_dense,
        lambda_dssim=args.lambda_dssim,
        densification_interval=args.densification_interval,
        opacity_reset_interval=args.opacity_reset_interval,
        densify_from_iter=args.densify_from_iter,
        densify_until_iter=args.densify_until_iter,
        densify_grad_threshold=args.densify_grad_threshold,
        random_background=args.random_background,
    )


def metric_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def load_camera(data_root):
    with open(Path(data_root) / "gateway_info.yml", "r", encoding="utf-8") as stream:
        gateway = yaml.safe_load(stream)["gateway1"]
    rotation = torch.from_numpy(
        Rotation.from_quat(gateway["orientation"]).as_matrix()
    ).float()
    return generate_new_cam(rotation, gateway["position"]), gateway


def render_spectrum(gaussians, deform, camera, pipe, background, tx_position):
    tx_position = tx_position.to(device="cuda", dtype=torch.float32).reshape(1, 3)
    tx_query = tx_position.expand(gaussians.num_gaussians, -1)
    d_xy, d_rotation, d_scaling, d_signal = deform.step(
        gaussians.get_xy.detach(), tx_query
    )
    render_pkg = render(
        camera,
        gaussians,
        pipe,
        background,
        d_xy,
        d_rotation,
        d_scaling,
        d_signal,
    )
    image = render_pkg["render"]
    prediction = torch.abs(image[0] + 1j * image[1])
    return prediction, render_pkg


def checkpoint_payload(iteration, gaussians, deform, args):
    return {
        "format": "strict_wrf_2dgs_v1",
        "iteration": int(iteration),
        "gaussians": gaussians.capture(),
        "deform_state": deform.deform.state_dict(),
        "deform_optimizer": deform.optimizer.state_dict(),
        "config": vars(args),
    }


def save_checkpoint(output_dir, iteration, gaussians, deform, args):
    checkpoint_path = output_dir / f"checkpoint_{iteration:06d}.pth"
    torch.save(
        checkpoint_payload(iteration, gaussians, deform, args), checkpoint_path
    )
    torch.save(
        checkpoint_payload(iteration, gaussians, deform, args),
        output_dir / "checkpoint_latest.pth",
    )
    gaussians.save_ply(
        str(output_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply")
    )
    deform.save_weights(str(output_dir), iteration)
    return checkpoint_path


def restore_checkpoint(path, gaussians, deform, options):
    checkpoint = torch.load(path, map_location="cuda")
    if checkpoint.get("format") != "strict_wrf_2dgs_v1":
        raise ValueError(f"Unsupported checkpoint format: {checkpoint.get('format')}")
    gaussians.restore(checkpoint["gaussians"], options)
    deform.deform.load_state_dict(checkpoint["deform_state"])
    deform.optimizer.load_state_dict(checkpoint["deform_optimizer"])
    return int(checkpoint["iteration"])


def evaluate(
    test_set,
    gaussians,
    deform,
    camera,
    pipe,
    background,
    output_dir,
    iteration,
    checkpoint_path,
    eval_limit,
):
    deform.deform.eval()
    rows = []
    sample_count = len(test_set) if eval_limit <= 0 else min(eval_limit, len(test_set))
    with torch.inference_mode():
        for offset in range(sample_count):
            target, tx_position = test_set[offset]
            prediction, _ = render_spectrum(
                gaussians, deform, camera, pipe, background, tx_position
            )
            prediction_np = prediction.cpu().numpy()
            target_np = target.numpy()
            mse = float(np.mean((prediction_np - target_np) ** 2))
            l1 = float(np.mean(np.abs(prediction_np - target_np)))
            rows.append(
                {
                    "index": str(test_set.dataset_index[offset]),
                    "mse": mse,
                    "psnr_db": float(
                        sk_psnr(target_np, prediction_np, data_range=1.0)
                    ),
                    "ssim": float(sk_ssim(target_np, prediction_np, data_range=1.0)),
                    "l1": l1,
                    "rmse": float(np.sqrt(mse)),
                }
            )

    metrics_dir = output_dir / "eval"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "per_sample_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    deform_parameters = sum(parameter.numel() for parameter in deform.deform.parameters())
    summary = {
        "method": "strict WRF-2DGS",
        "checkpoint": str(checkpoint_path),
        "iteration": int(iteration),
        "num_test_samples": len(rows),
        "num_gaussians": gaussians.num_gaussians,
        "gaussian_bank_parameters": gaussians.gaussian_parameter_count,
        "deform_parameters": deform_parameters,
        "total_parameters": gaussians.gaussian_parameter_count + deform_parameters,
        "metric_definition": (
            "GSRF-style per-spectrum MSE, PSNR, skimage SSIM, L1 and RMSE "
            "with data_range=1.0, followed by distribution statistics."
        ),
        "metrics": {
            "MSE": metric_stats([row["mse"] for row in rows]),
            "PSNR_dB": metric_stats([row["psnr_db"] for row in rows]),
            "SSIM": metric_stats([row["ssim"] for row in rows]),
            "L1": metric_stats([row["l1"] for row in rows]),
            "RMSE": metric_stats([row["rmse"] for row in rows]),
        },
    }
    with open(metrics_dir / "gsrf_style_summary.json", "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    return summary


def benchmark_single_tx(
    test_set,
    gaussians,
    deform,
    camera,
    pipe,
    background,
    warmup,
    repeats,
):
    _, tx_position = test_set[0]
    deform.deform.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(warmup):
            render_spectrum(gaussians, deform, camera, pipe, background, tx_position)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            render_spectrum(gaussians, deform, camera, pipe, background, tx_position)
        end.record()
        torch.cuda.synchronize()
    milliseconds = start.elapsed_time(end) / repeats
    return {
        "scope": "Tx query + 2D CUDA rasterization + complex magnitude",
        "warmup": int(warmup),
        "repeats": int(repeats),
        "cuda_event_ms_per_tx": float(milliseconds),
        "spectra_per_second": float(1000.0 / milliseconds),
        "peak_allocated_mib": float(torch.cuda.max_memory_allocated() / (1024**2)),
    }


def write_config(output_dir, args, train_set, test_set, gateway):
    config = {
        "arguments": vars(args),
        "train_samples": len(train_set),
        "test_samples": len(test_set),
        "gateway": gateway,
        "preserved_from_wrfgsplus": [
            "raw Tx-coordinate conditioning",
            "Tx Fourier embedding (6 frequencies)",
            "Gaussian-coordinate Fourier embedding (10 frequencies)",
            "39->256->90 Tx position network",
            "8-layer width-256 query trunk with midpoint skip",
            "SH0 signal, opacity, scale and rotation",
            "L1 plus SSIM objective",
            "clone/split/prune densification",
            "front-to-back alpha compositing",
        ],
        "removed_as_3d_specific": [
            "3D Gaussian centers",
            "camera projection and spherical Jacobian",
            "3D covariance and quaternion",
            "physical depth and depth sorting",
        ],
        "cuda_2d_binning": (
            "Per-tile count/range/fill with stable Gaussian-index order; no radix sort."
        ),
    }
    with open(output_dir / "config.json", "w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)


def main():
    args = parse_args()
    torch.cuda.set_device(args.gpu)
    set_seed(args.seed)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data_root = Path(args.data_root).resolve()
    train_index = Path(args.train_index) if args.train_index else data_root / "train_index.txt"
    test_index = Path(args.test_index) if args.test_index else data_root / "test_index.txt"
    train_set = Spectrum_dataset(str(data_root), str(train_index))
    test_set = Spectrum_dataset(str(data_root), str(test_index))
    camera, gateway = load_camera(data_root)
    write_config(output_dir, args, train_set, test_set, gateway)

    options = training_options(args)
    pipe = SimpleNamespace(debug=False, antialiasing=False)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    gaussians = GaussianModel2D(sh_degree=0)
    gaussians.gaussian_init(
        args.initial_gaussians,
        world_view_transform=camera.world_view_transform,
        image_width=camera.image_width,
        image_height=camera.image_height,
    )
    gaussians.training_setup(options)
    deform = DeformModel2D(device="cuda")
    deform.train_setting(options)
    deform_parameter_count = sum(
        parameter.numel() for parameter in deform.deform.parameters()
    )
    if deform_parameter_count != 564_581:
        raise RuntimeError(
            f"Strict WRF-2DGS query network drifted: {deform_parameter_count} parameters"
        )
    if gaussians.gaussian_parameter_count != 9 * gaussians.num_gaussians:
        raise RuntimeError("Strict 2D Gaussian bank must contain 9 parameters per Gaussian")

    first_iteration = 0
    checkpoint_path = None
    if args.checkpoint:
        first_iteration = restore_checkpoint(args.checkpoint, gaussians, deform, options)
        checkpoint_path = Path(args.checkpoint).resolve()
    elif args.eval_only:
        raise ValueError("--eval-only requires --checkpoint")

    if not args.eval_only:
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(
            train_set,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )
        train_iterator = iter(train_loader)
        history_path = output_dir / "history.csv"
        history_mode = "a" if first_iteration > 0 and history_path.exists() else "w"
        write_header = history_mode == "w"
        history_stream = open(
            history_path, history_mode, newline="", encoding="utf-8"
        )
        history_writer = csv.writer(history_stream)
        if write_header:
            history_writer.writerow(
                ["iteration", "loss", "l1", "ssim", "num_gaussians", "seconds"]
            )
        started_at = time.perf_counter()
        deform.deform.train()

        for iteration in range(first_iteration + 1, args.iterations + 1):
            gaussians.update_learning_rate(iteration)
            try:
                spectrum, tx_position = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                spectrum, tx_position = next(train_iterator)

            background_iter = (
                torch.rand(3, device="cuda") if args.random_background else background
            )
            prediction, render_pkg = render_spectrum(
                gaussians,
                deform,
                camera,
                pipe,
                background_iter,
                tx_position,
            )
            target = spectrum[0].to(device="cuda", dtype=torch.float32)
            loss_l1 = l1_loss(prediction, target)
            if FUSED_SSIM_AVAILABLE:
                ssim_value = fused_ssim(
                    prediction[None, None], target[None, None]
                )
            else:
                ssim_value = torch_ssim(
                    prediction[None, None], target[None, None]
                )
            loss = (1.0 - args.lambda_dssim) * loss_l1 + args.lambda_dssim * (
                1.0 - ssim_value
            )
            loss.backward()

            with torch.no_grad():
                visibility = render_pkg["visibility_filter"]
                radii = render_pkg["radii"]
                if iteration < args.densify_until_iter:
                    gaussians.max_radii2D[visibility] = torch.maximum(
                        gaussians.max_radii2D[visibility], radii[visibility]
                    )
                    gaussians.add_densification_stats(
                        render_pkg["viewspace_points"], visibility
                    )
                    if (
                        iteration > args.densify_from_iter
                        and iteration % args.densification_interval == 0
                    ):
                        size_threshold = (
                            20 if iteration > args.opacity_reset_interval else None
                        )
                        gaussians.densify_and_prune(
                            args.densify_grad_threshold,
                            0.005,
                            2.0,
                            size_threshold,
                            radii,
                        )
                    if iteration % args.opacity_reset_interval == 0:
                        gaussians.reset_opacity()

                if iteration < args.iterations:
                    gaussians.exposure_optimizer.step()
                    gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                    gaussians.optimizer.step()
                    deform.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)
                    deform.optimizer.zero_grad(set_to_none=True)
                    gaussians.update_learning_rate(iteration)
                    deform.update_learning_rate(iteration)

            if iteration % args.log_every == 0 or iteration == 1:
                elapsed = time.perf_counter() - started_at
                history_writer.writerow(
                    [
                        iteration,
                        float(loss.item()),
                        float(loss_l1.item()),
                        float(ssim_value.item()),
                        gaussians.num_gaussians,
                        elapsed,
                    ]
                )
                history_stream.flush()
                print(
                    f"iter={iteration} loss={loss.item():.7f} "
                    f"l1={loss_l1.item():.7f} ssim={ssim_value.item():.7f} "
                    f"gaussians={gaussians.num_gaussians} elapsed={elapsed:.1f}s",
                    flush=True,
                )
            if args.save_every > 0 and iteration % args.save_every == 0:
                checkpoint_path = save_checkpoint(
                    output_dir, iteration, gaussians, deform, args
                )

        history_stream.close()
        checkpoint_path = save_checkpoint(
            output_dir, args.iterations, gaussians, deform, args
        )
        first_iteration = args.iterations

    if not args.skip_eval:
        summary = evaluate(
            test_set,
            gaussians,
            deform,
            camera,
            pipe,
            background,
            output_dir,
            first_iteration,
            checkpoint_path,
            args.eval_limit,
        )
        timing = benchmark_single_tx(
            test_set,
            gaussians,
            deform,
            camera,
            pipe,
            background,
            args.timing_warmup,
            args.timing_repeats,
        )
        summary["timing"] = timing
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
        with open(
            output_dir / "eval" / "gsrf_style_summary.json", "w", encoding="utf-8"
        ) as stream:
            json.dump(summary, stream, indent=2)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

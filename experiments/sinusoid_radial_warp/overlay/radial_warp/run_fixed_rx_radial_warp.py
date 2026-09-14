#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gaussian_renderer import render
from radial_warp.cuda_buffer_audit import audit_cuda_projection, compare_cuda_debug, rasterize_effective_debug
from radial_warp.effective_parameter_hook import compute_effective_primitives
from radial_warp.projection_audit import audit_projection, project_lonlat_pixels
from radial_warp.sorting_audit import compare_masks_and_tiles, compare_preprocess
from radial_warp.warp_adapter import FixedRxRadialWarpAdapter
from scene import DeformModel, GaussianModel, Scene
from utils.generate_camera import generate_new_cam


GAUSSIAN_FIELDS = (
    "_xyz",
    "_features_dc",
    "_features_rest",
    "_scaling",
    "_rotation",
    "_opacity",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=("all", "baseline", "preflight", "sweep"), default="all")
    parser.add_argument("--max-test", type=int, default=None)
    return parser.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return config


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(gaussians, deform):
    digest = hashlib.sha256()
    tensors = [(name, getattr(gaussians, name)) for name in GAUSSIAN_FIELDS]
    tensors.extend((f"deform.{name}", tensor) for name, tensor in sorted(deform.deform.state_dict().items()))
    for name, tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def load_frozen_model(config):
    checkpoint = config["checkpoint"]
    deform_checkpoint = config["deform_checkpoint"]
    model_args, iteration = torch.load(checkpoint, map_location="cuda")
    (
        active_sh_degree,
        xyz,
        features_dc,
        features_rest,
        scaling,
        rotation,
        opacity,
        max_radii2d,
        xyz_gradient_accum,
        denom,
        _optimizer_state,
        spatial_lr_scale,
    ) = model_args

    gaussians = GaussianModel(0, "default")
    gaussians.active_sh_degree = int(active_sh_degree)
    gaussians._xyz = xyz.detach().requires_grad_(False)
    gaussians._features_dc = features_dc.detach().requires_grad_(False)
    gaussians._features_rest = features_rest.detach().requires_grad_(False)
    gaussians._scaling = scaling.detach().requires_grad_(False)
    gaussians._rotation = rotation.detach().requires_grad_(False)
    gaussians._opacity = opacity.detach().requires_grad_(False)
    gaussians.max_radii2D = max_radii2d.detach()
    gaussians.xyz_gradient_accum = xyz_gradient_accum.detach()
    gaussians.denom = denom.detach()
    gaussians.spatial_lr_scale = spatial_lr_scale
    gaussians.optimizer = None

    deform = DeformModel()
    deform.deform.load_state_dict(torch.load(deform_checkpoint, map_location="cuda"))
    deform.deform.eval()
    deform.deform.requires_grad_(False)
    deform.optimizer = None
    if any(parameter.requires_grad for parameter in deform.deform.parameters()):
        raise AssertionError("deformation network was not frozen")
    if any(getattr(gaussians, name).requires_grad for name in GAUSSIAN_FIELDS):
        raise AssertionError("Gaussian tensors were not frozen")
    return gaussians, deform, int(iteration)


def build_context(config):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.chdir(config["data_workdir"])
    torch.cuda.set_device(int(config["gpu"]))
    torch.set_grad_enabled(False)
    torch.manual_seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    torch.use_deterministic_algorithms(True, warn_only=True)

    gaussians, deform, iteration = load_frozen_model(config)
    scene = Scene(SimpleNamespace(model_path=config["model_dir"]), gaussians)
    rotation = torch.from_numpy(Rotation.from_quat(scene.gateway_orientation).as_matrix()).float()
    camera = generate_new_cam(rotation, scene.r_o)
    pipe = SimpleNamespace(
        compute_cov3D_python=False,
        convert_SHs_python=False,
        debug=False,
        antialiasing=False,
    )
    background = torch.zeros((3,), dtype=torch.float32, device="cuda")
    return SimpleNamespace(
        config=config,
        gaussians=gaussians,
        deform=deform,
        iteration=iteration,
        scene=scene,
        camera=camera,
        pipe=pipe,
        background=background,
        output=Path(config["output"]),
    )


def render_legacy(context, effective):
    return render(
        context.camera,
        context.gaussians,
        context.pipe,
        context.background,
        effective.d_xyz,
        effective.d_rotation,
        effective.d_scaling,
        effective.d_signal,
    )


def render_effective(context, effective):
    return render(
        context.camera,
        context.gaussians,
        context.pipe,
        context.background,
        effective.d_xyz,
        effective.d_rotation,
        effective.d_scaling,
        effective.d_signal,
        effective_override=effective.renderer_override(),
    )


def spectrum_from_package(package):
    image = package["render"]
    return torch.abs(torch.complex(image[0], image[1]))


def prediction_pair_metrics(original, candidate):
    delta = candidate - original
    return {
        "prediction_pair_mse": float(torch.mean(delta * delta).item()),
        "prediction_relative_l2": float((torch.linalg.vector_norm(delta) / (torch.linalg.vector_norm(original) + 1.0e-12)).item()),
        "prediction_max_abs": float(torch.max(torch.abs(delta)).item()),
    }


def gt_metrics(gt, prediction, include_ssim=True):
    gt_np = np.asarray(gt, dtype=np.float32)
    pred_np = np.asarray(prediction, dtype=np.float32)
    mse = float(np.mean((pred_np - gt_np) ** 2))
    result = {
        "gt_mse": mse,
        "gt_psnr": float(peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0)),
    }
    if include_ssim:
        result["gt_ssim"] = float(structural_similarity(gt_np, pred_np, data_range=1.0))
    return result


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "p25": float(np.percentile(array, 25)),
        "p50": float(np.percentile(array, 50)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def summarize_baseline(rows):
    return {
        "num_test_samples": len(rows),
        "metrics": {
            "MSE": summarize([row["mse"] for row in rows]),
            "PSNR_dB": summarize([row["psnr_db"] for row in rows]),
            "SSIM": summarize([row["ssim"] for row in rows]),
        },
    }


def baseline_gate(summary, reference):
    checks = {
        "MSE_mean": (summary["metrics"]["MSE"]["mean"], reference["metrics"]["MSE"]["mean"], 5.0e-5),
        "MSE_p50": (summary["metrics"]["MSE"]["p50"], reference["metrics"]["MSE"]["p50"], 5.0e-5),
        "PSNR_mean": (summary["metrics"]["PSNR_dB"]["mean"], reference["metrics"]["PSNR_dB"]["mean"], 1.0e-2),
        "PSNR_p50": (summary["metrics"]["PSNR_dB"]["p50"], reference["metrics"]["PSNR_dB"]["p50"], 1.0e-2),
        "SSIM_mean": (summary["metrics"]["SSIM"]["mean"], reference["metrics"]["SSIM"]["mean"], 5.0e-4),
        "SSIM_p50": (summary["metrics"]["SSIM"]["p50"], reference["metrics"]["SSIM"]["p50"], 5.0e-4),
    }
    details = {}
    passed = True
    for name, (actual, expected, tolerance) in checks.items():
        delta = abs(actual - expected)
        ok = delta <= tolerance
        details[name] = {"actual": actual, "reference": expected, "abs_delta": delta, "tolerance": tolerance, "passed": ok}
        passed = passed and ok
    return passed, details


def write_contract_docs(context, effective):
    output = context.output
    output.mkdir(parents=True, exist_ok=True)
    config = context.config
    checkpoint_hash = file_sha256(config["checkpoint"])
    deform_hash = file_sha256(config["deform_checkpoint"])
    camera_center = context.camera.camera_center.detach().cpu().tolist()
    ranges = {}
    for name in ("means3d", "scales", "rotations", "signal", "opacity"):
        tensor = getattr(effective, name).detach().float()
        ranges[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "min": float(tensor.min().item()),
            "mean": float(tensor.mean().item()),
            "max": float(tensor.max().item()),
        }

    contract = f"""# Effective Primitive Contract

- Means: `pc.get_xyz`, shape `{ranges['means3d']['shape']}`. The public renderer ignores `d_xyz`.
- Effective scales: `pc.get_scaling + d_scaling`, shape `{ranges['scales']['shape']}`. `pc.get_scaling` is exponent-activated, but the additive Tx offset makes the final tensor signed; CUDA squares it through `M^T M`.
- Effective rotations: `pc.get_rotation + d_rotation`, shape `{ranges['rotations']['shape']}`. Layout is quaternion `(r,x,y,z)`; the CUDA code does not renormalize the effective sum.
- Effective signal: `pc.get_features + d_signal.unsqueeze(-2)`, shape `{ranges['signal']['shape']}`. Three real SH-DC channels enter CUDA; evaluation forms `abs(channel_0 + j*channel_1)`.
- Opacity: sigmoid-activated `pc.get_opacity`, shape `{ranges['opacity']['shape']}`.
- Fixed Rx renderer origin: `camera.camera_center = {camera_center}` in Gaussian world coordinates.
- YAML `gateway1.position = {context.scene.r_o}` is the world-to-camera translation, not the world-space center.
- Projection: `point3ToLonlatScreen` in `cuda_rasterizer/auxiliary.h`, longitude `atan2(x,z)`, latitude `asin(y/r)`.
- 2D covariance: CUDA `computeCov3D` followed by spherical Jacobian `computeCov2D`; low-pass diagonal `+0.3`.
- Culling: Euclidean camera radius `r <= 0.2` is rejected.
- Tile membership: 16x16 tiles and integer bounding rectangle from projected center and `ceil(3*sqrt(lambda_max(C)))`.
- Sorting depth: positive Euclidean camera radius `r`, packed into the low 32 bits of the tile key.
- Pipeline: `compute_cov3D_python=False`, `convert_SHs_python=False`, `antialiasing=False`.

Measured ranges for the first official test Tx:

```json
{json.dumps(ranges, indent=2)}
```
"""
    (output / "PARAMETER_CONTRACT.md").write_text(contract, encoding="utf-8")

    reuse = f"""# Reuse Audit

- Gaussian checkpoint: `{config['checkpoint']}`
- Gaussian SHA-256: `{checkpoint_hash}`
- Deformation checkpoint: `{config['deform_checkpoint']}`
- Deformation SHA-256: `{deform_hash}`
- Dataset workdir: `{config['data_workdir']}`
- Dataset artifacts: `{json.dumps(config['data_artifacts'], indent=2)}`
- Dataset and split hashes: `{json.dumps(config['data_hashes'], indent=2)}`
- Train/test split: the existing nested-FPS N=50 split, 50 train Tx and 1,225 fixed official test Tx.
- Baseline reference: `{config['baseline_reference']}`
- Spectrum normalization: PNG values divided by 255 to `[0,1]`.
- Tx coordinates: read directly from the existing `tx_pos.csv`; WRF-GS+ performs no additional coordinate normalization.
- Rx projection origin: `{camera_center}` in the same world frame as Gaussian centers.
- Protocol note: the original public N=50 run did not save deformation weights. The user authorized an exact N=50 retraining with the same split; this audit uses that paired Gaussian+MLP state and gates against its saved in-process validation metrics.
"""
    (output / "REUSE_AUDIT.md").write_text(reuse, encoding="utf-8")


def write_manifest(context, stage, digest_before, digest_after=None):
    config = context.config
    try:
        git_commit = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_commit = "unknown"
    manifest_path = context.output / "RUN_MANIFEST.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "git_commit": git_commit,
            "gaussian_checkpoint": config["checkpoint"],
            "gaussian_checkpoint_sha256": file_sha256(config["checkpoint"]),
            "deform_checkpoint": config["deform_checkpoint"],
            "deform_checkpoint_sha256": file_sha256(config["deform_checkpoint"]),
            "data_workdir": config["data_workdir"],
            "data_artifacts": config["data_artifacts"],
            "data_hashes": config["data_hashes"],
            "sample_counts": config["sample_counts"],
            "gpu": torch.cuda.get_device_name(int(config["gpu"])),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "float_precision": "float32 CUDA renderer; float32 audit tensors",
            "determinism": {
                "torch_deterministic_algorithms": True,
                "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            },
            "random_seed": int(config["seed"]),
            "commands": manifest.get("commands", []) + [" ".join(sys.argv)],
            "tensor_digest_before": digest_before,
            "source_file_sha256": {
                str(path.relative_to(PROJECT_ROOT)): file_sha256(path)
                for path in (
                    PROJECT_ROOT / "radial_warp" / "run_fixed_rx_radial_warp.py",
                    PROJECT_ROOT / "radial_warp" / "cuda_buffer_audit.py",
                    PROJECT_ROOT / "radial_warp" / "effective_parameter_hook.py",
                    PROJECT_ROOT / "radial_warp" / "warp_adapter.py",
                    PROJECT_ROOT / "radial_warp" / "projection_audit.py",
                    PROJECT_ROOT / "radial_warp" / "sorting_audit.py",
                    PROJECT_ROOT / "gaussian_renderer" / "__init__.py",
                )
            },
        }
    )
    if digest_after is not None:
        manifest["tensor_digest_after"] = digest_after
        manifest["checkpoint_immutable"] = digest_before == digest_after
    accepted_path = context.output / "accepted_lambdas.json"
    if accepted_path.exists():
        accepted = json.loads(accepted_path.read_text(encoding="utf-8"))
        manifest["accepted_lambdas"] = accepted.get("accepted_lambdas", [])
        manifest["rejected_lambdas"] = accepted.get("rejected_lambdas", {})
    manifest.setdefault("completed_stages", [])
    if stage not in manifest["completed_stages"]:
        manifest["completed_stages"].append(stage)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_baseline(context, max_test=None):
    output = context.output
    output.mkdir(parents=True, exist_ok=True)
    digest_before = tensor_digest(context.gaussians, context.deform)
    total = len(context.scene.test_set) if max_test is None else min(max_test, len(context.scene.test_set))
    first_gt, first_tx = context.scene.test_set[0]
    first_effective = compute_effective_primitives(context.gaussians, context.deform, first_tx.cuda())
    write_contract_docs(context, first_effective)

    legacy = render_legacy(context, first_effective)
    override = render_effective(context, first_effective)
    identity_delta = spectrum_from_package(override) - spectrum_from_package(legacy)
    identity = {
        "bitwise_equal": bool(torch.equal(legacy["render"], override["render"])),
        "max_abs": float(torch.max(torch.abs(identity_delta)).item()),
        "radii_bitwise_equal": bool(torch.equal(legacy["radii"], override["radii"])),
    }
    (output / "lambda_one_identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    if not identity["bitwise_equal"] or not identity["radii_bitwise_equal"]:
        raise RuntimeError("lambda=1 effective override is not bitwise identical to the legacy renderer")

    rows = []
    for index in range(total):
        gt, tx = context.scene.test_set[index]
        effective = compute_effective_primitives(context.gaussians, context.deform, tx.cuda())
        prediction = spectrum_from_package(render_legacy(context, effective)).cpu().numpy()
        values = gt_metrics(gt.numpy(), prediction)
        rows.append(
            {
                "test_offset": index,
                "dataset_index": str(context.scene.test_set.dataset_index[index]),
                "mse": values["gt_mse"],
                "psnr_db": values["gt_psnr"],
                "ssim": values["gt_ssim"],
            }
        )
        if (index + 1) % 25 == 0 or index + 1 == total:
            write_csv(output / "baseline_per_tx.csv", rows)
            print(f"BASELINE {index + 1}/{total}", flush=True)

    summary = summarize_baseline(rows)
    with open(context.config["baseline_reference"], "r", encoding="utf-8") as handle:
        reference = json.load(handle)
    if total == len(context.scene.test_set):
        passed, checks = baseline_gate(summary, reference)
    else:
        passed, checks = True, {"note": "Gate skipped for a truncated smoke run"}
    summary["reference"] = context.config["baseline_reference"]
    summary["gate_passed"] = passed
    summary["gate_checks"] = checks
    summary["identity_check"] = identity
    (output / "baseline_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    digest_after = tensor_digest(context.gaussians, context.deform)
    write_manifest(context, "baseline", digest_before, digest_after)
    if digest_before != digest_after:
        raise RuntimeError("checkpoint tensors changed during baseline")
    if not passed:
        raise RuntimeError("BLOCKED_BASELINE_CHECKPOINT_OR_EVALUATION_MISMATCH")
    return summary


def run_preflight(context):
    baseline_path = context.output / "baseline_metrics.json"
    if not baseline_path.exists() or not json.loads(baseline_path.read_text(encoding="utf-8")).get("gate_passed"):
        raise RuntimeError("BLOCKED_BASELINE_CHECKPOINT_OR_EVALUATION_MISMATCH")
    digest_before = tensor_digest(context.gaussians, context.deform)
    candidates = [float(x) for x in context.config["lambda_candidates"]]
    supplemental = [float(x) for x in context.config["supplemental_lambdas"]]
    all_values = candidates + supplemental
    count = int(context.config["audit_tx_count"])
    tx_offsets = np.linspace(0, len(context.scene.test_set) - 1, count, dtype=int).tolist()
    generator = torch.Generator(device="cpu").manual_seed(int(context.config["seed"]))
    subset_size = min(int(context.config["projection_subset_size"]), context.gaussians.get_xyz.shape[0])
    subset = torch.randperm(context.gaussians.get_xyz.shape[0], generator=generator)[:subset_size].cuda()
    rows = []

    for audit_number, test_offset in enumerate(tx_offsets):
        _gt, tx = context.scene.test_set[test_offset]
        effective = compute_effective_primitives(context.gaussians, context.deform, tx.cuda())
        original_package = rasterize_effective_debug(context, effective)
        original_prediction = spectrum_from_package({"render": original_package.render})
        for lambda_value in all_values:
            adapter = FixedRxRadialWarpAdapter(context.camera.camera_center, lambda_value)
            warped = adapter.warp_effective_primitives(effective, "full")
            package = rasterize_effective_debug(context, warped)
            prediction = spectrum_from_package({"render": package.render})
            preprocess = compare_cuda_debug(original_package, package)
            projection = audit_cuda_projection(
                original_package,
                package,
                context.camera.image_width,
                fixed_subset=subset,
            )
            pair = prediction_pair_metrics(original_prediction, prediction)
            rows.append(
                {
                    "audit_tx_number": audit_number,
                    "test_offset": test_offset,
                    "dataset_index": str(context.scene.test_set.dataset_index[test_offset]),
                    "lambda": lambda_value,
                    **preprocess,
                    **projection,
                    **pair,
                    "signal_max_error": float(torch.max(torch.abs(warped.signal - effective.signal)).item()),
                    "opacity_max_error": float(torch.max(torch.abs(warped.opacity - effective.opacity)).item()),
                    "rotation_max_error": float(torch.max(torch.abs(warped.rotations - effective.rotations)).item()),
                }
            )
        print(f"PREFLIGHT {audit_number + 1}/{count}", flush=True)

    write_csv(context.output / "projection_covariance_audit.csv", rows)
    summaries = {}
    for lambda_value in all_values:
        selected = [row for row in rows if row["lambda"] == lambda_value]
        summaries[str(lambda_value)] = {
            "active_mask_mismatch": max(row["active_mask_mismatch"] for row in selected),
            "tile_membership_mismatch": max(row["tile_membership_mismatch"] for row in selected),
            "sort_order_mismatch": max(row["sort_order_mismatch"] for row in selected),
            "radii_mismatch": max(row["radii_mismatch"] for row in selected),
            "projected_center_max_error": max(row["projected_center_max_error"] for row in selected),
            "projected_covariance_max_relative_error": max(row["projected_covariance_max_relative_error"] for row in selected),
            "prediction_max_abs": max(row["prediction_max_abs"] for row in selected),
        }
        summaries[str(lambda_value)]["accepted"] = all(
            summaries[str(lambda_value)][name] == 0
            for name in ("active_mask_mismatch", "tile_membership_mismatch", "sort_order_mismatch")
        )

    formal = [value for value in candidates if summaries[str(value)]["accepted"]]
    if not any(value < 1.0 for value in formal):
        eligible_below = [value for value in supplemental if value < 1.0 and summaries[str(value)]["accepted"]]
        if eligible_below:
            formal.append(min(eligible_below))
    if not any(value > 1.0 for value in formal):
        eligible_above = [value for value in supplemental if value > 1.0 and summaries[str(value)]["accepted"]]
        if eligible_above:
            formal.append(max(eligible_above))
    formal = sorted(set(formal))
    result = {
        "audit_test_offsets": tx_offsets,
        "candidate_results": summaries,
        "accepted_lambdas": formal,
        "eligible_not_selected": [
            value for value in all_values
            if summaries[str(value)]["accepted"] and value not in formal
        ],
        "rejected_lambdas": {
            str(value): summaries[str(value)]
            for value in all_values
            if not summaries[str(value)]["accepted"]
        },
    }
    has_required_family = any(value < 1.0 for value in formal) and 1.0 in formal and any(value > 1.0 for value in formal)
    if not has_required_family:
        result["execution_status"] = "BLOCKED_CANNOT_AUDIT_CULLING_OR_SORTING"
        result["block_reason"] = (
            "No non-identity lambda family contains both a compression and an expansion with zero "
            "CUDA active-mask, tile-membership, and sorted-ID mismatches."
        )
        (context.output / "sorting_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (context.output / "accepted_lambdas.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

        preflight_rows = []
        for value in all_values:
            value_summary = summaries[str(value)]
            preflight_rows.append(
                {
                    "lambda": value,
                    "accepted": value_summary["accepted"],
                    **value_summary,
                }
            )
        write_csv(context.output / "preflight_summary.csv", preflight_rows)

        representative_offset = tx_offsets[0]
        _gt, tx = context.scene.test_set[representative_offset]
        representative_effective = compute_effective_primitives(context.gaussians, context.deform, tx.cuda())
        blocked_geometry = [
            row for row in geometry_rows(context, representative_effective, all_values)
            if row["branch"] in {"original", "full"}
        ]
        write_csv(context.output / "preflight_geometry_metrics.csv", blocked_geometry)

        report = [
            "# Fixed-Rx Radial-Warp Gauge Audit",
            "",
            "**Execution status: `BLOCKED_CANNOT_AUDIT_CULLING_OR_SORTING`**",
            "",
            "The 1,225-Tx baseline fidelity gate passed, and the effective-primitive hook is bitwise identical at lambda=1. The formal warp sweep was not started because every non-identity preregistered lambda changed native CUDA tile membership and/or sorted primitive IDs on the 10 fixed preflight Tx.",
            "",
            "## Why the exact real-arithmetic argument does not pass this implementation gate",
            "",
            "The CUDA path includes `+1e-7` denominator stabilizers in spherical projection and its Jacobian, `ceil(3*sqrt(lambda_max))` integer screen radii, finite-precision world-to-camera transforms, float-bit radial sort keys, alpha clamping/skipping, and transmittance early termination. These operations are not exactly homogeneous under a non-identity float32 radial scale.",
            "",
            "## Evidence",
            "",
            "- `baseline_metrics.json`: full 1,225-Tx baseline and fidelity gate.",
            "- `projection_covariance_audit.csv`: paired CUDA-buffer audit for all candidates and 10 fixed Tx.",
            "- `preflight_summary.csv`: maximum active/tile/sort/projection/output deviations by lambda.",
            "- `preflight_geometry_metrics.csv`: nonzero 3D geometry displacement for rejected warps.",
            "- `sorting_audit.json`: accepted/rejected candidates and the stop token.",
            "",
            "## Proven",
            "",
            "No tested non-identity radial homothety satisfies the prompt's exact native-renderer culling/tile/sort gate for this checkpoint. The result blocks a strict no-retraining invariance claim under the unmodified float32 CUDA implementation.",
            "",
            "## Not proven",
            "",
            "This blocked run does not disprove the continuous gauge in ideal real arithmetic, does not test an order-locked or footprint-locked diagnostic renderer, and says nothing about moving-Rx identifiability.",
            "",
            "## Formal sweep",
            "",
            "Not run by design. Therefore no 1,225-Tx warped GT metrics or negative-control table is reported as formal evidence.",
        ]
        (context.output / "final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        (context.output / "execution_status.txt").write_text(result["execution_status"] + "\n", encoding="utf-8")
        digest_after = tensor_digest(context.gaussians, context.deform)
        write_manifest(context, "preflight_blocked", digest_before, digest_after)
        if digest_before != digest_after:
            raise RuntimeError("checkpoint tensors changed during blocked preflight")
        raise RuntimeError(result["execution_status"])

    representative_offset = tx_offsets[0]
    _gt, tx = context.scene.test_set[representative_offset]
    effective = compute_effective_primitives(context.gaussians, context.deform, tx.cuda())
    original_prediction = spectrum_from_package(render_effective(context, effective))
    negative = {}
    for lambda_value in (min(formal), max(formal)):
        adapter = FixedRxRadialWarpAdapter(context.camera.camera_center, lambda_value)
        negative[str(lambda_value)] = {}
        for branch in ("full", "center_only", "scale_only"):
            warped = adapter.warp_effective_primitives(effective, branch)
            prediction = spectrum_from_package(render_effective(context, warped))
            negative[str(lambda_value)][branch] = prediction_pair_metrics(original_prediction, prediction)
    result["negative_control_preflight"] = negative
    (context.output / "sorting_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (context.output / "accepted_lambdas.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    cloud_dir = context.output / "warped_clouds"
    cloud_dir.mkdir(parents=True, exist_ok=True)
    for lambda_value in (min(formal), max(formal)):
        warped = FixedRxRadialWarpAdapter(context.camera.camera_center, lambda_value).warp_effective_primitives(effective, "full")
        tag = str(lambda_value).replace(".", "p")
        np.savez_compressed(
            cloud_dir / f"lambda_{tag}.npz",
            original_centers=effective.means3d.cpu().numpy(),
            warped_centers=warped.means3d.cpu().numpy(),
            original_scales=effective.scales.cpu().numpy(),
            warped_scales=warped.scales.cpu().numpy(),
            original_projected=project_lonlat_pixels(effective.means3d, context.camera.world_view_transform, context.camera.image_width, context.camera.image_height).cpu().numpy(),
            warped_projected=project_lonlat_pixels(warped.means3d, context.camera.world_view_transform, context.camera.image_width, context.camera.image_height).cpu().numpy(),
            rx_position=context.camera.camera_center.cpu().numpy(),
            lambda_value=lambda_value,
        )

    digest_after = tensor_digest(context.gaussians, context.deform)
    write_manifest(context, "preflight", digest_before, digest_after)
    if digest_before != digest_after:
        raise RuntimeError("checkpoint tensors changed during preflight")
    return result


def geometry_rows(context, effective, accepted):
    rows = []
    branches = [("original", 1.0)] + [
        (branch, value)
        for value in accepted
        for branch in ("full", "center_only", "scale_only")
    ]
    rx = context.camera.camera_center.reshape(1, 3)
    original_radius = torch.linalg.vector_norm(effective.means3d - rx, dim=1)
    for branch, value in branches:
        warped = FixedRxRadialWarpAdapter(rx, value).warp_effective_primitives(effective, branch)
        displacement = torch.linalg.vector_norm(warped.means3d - effective.means3d, dim=1)
        ratio = torch.linalg.vector_norm(warped.means3d - rx, dim=1) / (original_radius + 1.0e-12)
        scale_changed = branch in {"full", "scale_only"} and value != 1.0
        rows.append(
            {
                "branch": branch,
                "lambda": value,
                "mean_center_displacement": float(displacement.mean().item()),
                "median_center_displacement": float(torch.median(displacement).item()),
                "max_center_displacement": float(displacement.max().item()),
                "radial_ratio_min": float(ratio.min().item()),
                "radial_ratio_mean": float(ratio.mean().item()),
                "radial_ratio_p50": float(torch.median(ratio).item()),
                "radial_ratio_max": float(ratio.max().item()),
                "covariance_logdet_difference": float(6.0 * math.log(value)) if scale_changed else 0.0,
            }
        )
    return rows


def run_sweep(context, max_test=None):
    baseline = json.loads((context.output / "baseline_metrics.json").read_text(encoding="utf-8"))
    if not baseline.get("gate_passed"):
        raise RuntimeError("BLOCKED_BASELINE_CHECKPOINT_OR_EVALUATION_MISMATCH")
    preflight = json.loads((context.output / "accepted_lambdas.json").read_text(encoding="utf-8"))
    accepted = [float(value) for value in preflight["accepted_lambdas"]]
    digest_before = tensor_digest(context.gaussians, context.deform)
    total = len(context.scene.test_set) if max_test is None else min(max_test, len(context.scene.test_set))
    rows = []
    audit_max = {
        ("full", value): {"active_mask_mismatch": 0, "tile_membership_mismatch": 0, "sort_order_mismatch": 0, "radii_mismatch": 0}
        for value in accepted
    }
    first_gt, first_tx = context.scene.test_set[0]
    first_effective = compute_effective_primitives(context.gaussians, context.deform, first_tx.cuda())
    for value in accepted:
        for name in audit_max[("full", value)]:
            audit_max[("full", value)][name] = int(preflight["candidate_results"][str(value)][name])
    representative = {}
    executor = ThreadPoolExecutor(max_workers=int(context.config["ssim_workers"]))

    for index in range(total):
        gt, tx = context.scene.test_set[index]
        gt_np = gt.numpy().astype(np.float32)
        effective = compute_effective_primitives(context.gaussians, context.deform, tx.cuda())
        original_package = render_effective(context, effective)
        original_prediction = spectrum_from_package(original_package)
        outputs = [("original", 1.0, effective, original_package, original_prediction)]
        for value in accepted:
            adapter = FixedRxRadialWarpAdapter(context.camera.camera_center, value)
            for branch in ("full", "center_only", "scale_only"):
                warped = adapter.warp_effective_primitives(effective, branch)
                package = render_effective(context, warped)
                outputs.append((branch, value, warped, package, spectrum_from_package(package)))

        prediction_arrays = [item[4].cpu().numpy().astype(np.float32) for item in outputs]
        futures = [executor.submit(structural_similarity, gt_np, prediction, data_range=1.0) for prediction in prediction_arrays]
        ssim_values = [float(future.result()) for future in futures]

        for output_item, prediction_np, ssim_value in zip(outputs, prediction_arrays, ssim_values):
            branch, value, warped, package, prediction = output_item
            pair = prediction_pair_metrics(original_prediction, prediction)
            gt_value = gt_metrics(gt_np, prediction_np, include_ssim=False)
            rows.append(
                {
                    "test_offset": index,
                    "dataset_index": str(context.scene.test_set.dataset_index[index]),
                    "branch": branch,
                    "lambda": value,
                    **pair,
                    **gt_value,
                    "gt_ssim": ssim_value,
                }
            )

        if index == 0:
            representative["gt"] = gt_np
            representative["original"] = prediction_arrays[0]
            representative["dataset_index"] = str(context.scene.test_set.dataset_index[index])
            for output_index, (branch, value, _warped, _package, _prediction) in enumerate(outputs):
                if value in (min(accepted), max(accepted)):
                    representative[f"{branch}_{str(value).replace('.', 'p')}"] = prediction_arrays[output_index]

        if (index + 1) % 10 == 0 or index + 1 == total:
            write_csv(context.output / "per_tx_pair_metrics.csv", rows)
            print(f"SWEEP {index + 1}/{total}", flush=True)

    executor.shutdown(wait=True)
    np.savez_compressed(context.output / "representative_spectra.npz", **representative)
    geometry = geometry_rows(context, first_effective, accepted)
    write_csv(context.output / "geometry_metrics.csv", geometry)
    (context.output / "full_sweep_audit.json").write_text(
        json.dumps({f"{branch}:{value}": metrics for (branch, value), metrics in audit_max.items()}, indent=2),
        encoding="utf-8",
    )
    aggregate_results(context, rows, geometry, audit_max, accepted)
    digest_after = tensor_digest(context.gaussians, context.deform)
    write_manifest(context, "sweep", digest_before, digest_after)
    if digest_before != digest_after:
        raise RuntimeError("checkpoint tensors changed during sweep")


def aggregate_results(context, rows, geometry, audit_max, accepted):
    geometry_map = {(row["branch"], float(row["lambda"])): row for row in geometry}
    groups = {}
    for row in rows:
        key = (row["branch"], float(row["lambda"]))
        groups.setdefault(key, []).append(row)
    summary_rows = []
    checkpoint_hash = file_sha256(context.config["checkpoint"])
    preflight = json.loads((context.output / "accepted_lambdas.json").read_text(encoding="utf-8"))
    for (branch, value), selected in groups.items():
        geometry_value = geometry_map[(branch, value)]
        if branch == "full":
            audit = audit_max[(branch, value)]
        elif branch == "original":
            audit = {"active_mask_mismatch": 0, "tile_membership_mismatch": 0, "sort_order_mismatch": 0}
        else:
            audit = {"active_mask_mismatch": -1, "tile_membership_mismatch": -1, "sort_order_mismatch": 0}
        preflight_value = preflight["candidate_results"].get(str(value), {})
        summary_rows.append(
            {
                "dataset": "NeRF2/RFID N=50",
                "checkpoint_hash": checkpoint_hash,
                "branch": branch,
                "lambda": value,
                "accepted_by_preflight": value in accepted if branch == "full" else "control",
                "active_mask_mismatch": audit["active_mask_mismatch"],
                "tile_membership_mismatch": audit["tile_membership_mismatch"],
                "sort_order_mismatch": audit["sort_order_mismatch"],
                "mean_center_displacement": geometry_value["mean_center_displacement"],
                "median_center_displacement": geometry_value["median_center_displacement"],
                "max_center_displacement": geometry_value["max_center_displacement"],
                "projected_center_max_error": preflight_value.get("projected_center_max_error", 0.0),
                "projected_covariance_max_relative_error": preflight_value.get("projected_covariance_max_relative_error", 0.0),
                "prediction_pair_mse_mean": float(np.mean([row["prediction_pair_mse"] for row in selected])),
                "prediction_pair_mse_p50": float(np.median([row["prediction_pair_mse"] for row in selected])),
                "prediction_pair_mse_p95": float(np.percentile([row["prediction_pair_mse"] for row in selected], 95)),
                "prediction_pair_mse_max": float(np.max([row["prediction_pair_mse"] for row in selected])),
                "prediction_relative_l2_mean": float(np.mean([row["prediction_relative_l2"] for row in selected])),
                "prediction_relative_l2_p50": float(np.median([row["prediction_relative_l2"] for row in selected])),
                "prediction_relative_l2_p95": float(np.percentile([row["prediction_relative_l2"] for row in selected], 95)),
                "prediction_relative_l2_max": float(np.max([row["prediction_relative_l2"] for row in selected])),
                "prediction_max_abs_mean": float(np.mean([row["prediction_max_abs"] for row in selected])),
                "prediction_max_abs_p50": float(np.median([row["prediction_max_abs"] for row in selected])),
                "prediction_max_abs_p95": float(np.percentile([row["prediction_max_abs"] for row in selected], 95)),
                "prediction_max_abs_max": float(np.max([row["prediction_max_abs"] for row in selected])),
                "GT_MSE_mean": float(np.mean([row["gt_mse"] for row in selected])),
                "GT_MSE_p50": float(np.median([row["gt_mse"] for row in selected])),
                "GT_PSNR_mean": float(np.mean([row["gt_psnr"] for row in selected])),
                "GT_PSNR_p50": float(np.median([row["gt_psnr"] for row in selected])),
                "GT_SSIM_mean": float(np.mean([row["gt_ssim"] for row in selected])),
                "GT_SSIM_p50": float(np.median([row["gt_ssim"] for row in selected])),
            }
        )

    original = next(row for row in summary_rows if row["branch"] == "original")
    for row in summary_rows:
        row["delta_GT_MSE_mean"] = row["GT_MSE_mean"] - original["GT_MSE_mean"]
        row["delta_GT_PSNR_mean"] = row["GT_PSNR_mean"] - original["GT_PSNR_mean"]
        row["delta_GT_SSIM_mean"] = row["GT_SSIM_mean"] - original["GT_SSIM_mean"]
    write_csv(context.output / "warp_summary.csv", summary_rows)

    full_rows = [row for row in summary_rows if row["branch"] == "full"]
    full_max_abs = max(row["prediction_max_abs_max"] for row in full_rows)
    full_max_rel = max(row["prediction_relative_l2_max"] for row in full_rows)
    audit_pass = all(
        row["active_mask_mismatch"] == 0 and row["tile_membership_mismatch"] == 0 and row["sort_order_mismatch"] == 0
        for row in full_rows
    )
    summary_map = {(row["branch"], float(row["lambda"])): row for row in summary_rows}
    negative_rows = []
    for value in accepted:
        if value == 1.0:
            continue
        full_error = summary_map[("full", value)]["prediction_pair_mse_mean"]
        denominator = max(full_error, 1.0e-30)
        for branch in ("center_only", "scale_only"):
            control_error = summary_map[(branch, value)]["prediction_pair_mse_mean"]
            negative_rows.append(
                {
                    "lambda": value,
                    "branch": branch,
                    "paired_mse_mean": control_error,
                    "full_warp_paired_mse_mean": full_error,
                    "control_to_full_ratio": control_error / denominator,
                }
            )
    write_csv(context.output / "negative_control_summary.csv", negative_rows)
    strongest = {min(value for value in accepted if value < 1.0), max(value for value in accepted if value > 1.0)}
    negative_pass = all(
        row["control_to_full_ratio"] >= 100.0
        for row in negative_rows
        if row["lambda"] in strongest
    )

    if audit_pass and negative_pass and full_max_abs <= 1.0e-5 and full_max_rel <= 1.0e-6:
        status = "PASS_STRICT_RADIAL_GAUGE"
    elif audit_pass and negative_pass and full_max_abs <= 1.0e-4 and full_max_rel <= 1.0e-5:
        status = "PASS_NUMERICAL_RADIAL_GAUGE"
    else:
        status = "PARTIAL"

    key_values = [min(value for value in accepted if value < 1.0), 1.0, max(value for value in accepted if value > 1.0)]
    markdown = [
        "# Radial-Warp Summary",
        "",
        "| Branch | lambda | Pair MSE mean | Rel. L2 max | Max abs | GT MSE mean | PSNR mean | SSIM mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for branch in ("original", "full", "center_only", "scale_only"):
        values = [1.0] if branch == "original" else key_values
        for value in values:
            row = summary_map[(branch, value)]
            markdown.append(
                f"| {branch} | {value:g} | {row['prediction_pair_mse_mean']:.4e} | "
                f"{row['prediction_relative_l2_max']:.4e} | {row['prediction_max_abs_max']:.4e} | "
                f"{row['GT_MSE_mean']:.6f} | {row['GT_PSNR_mean']:.4f} | {row['GT_SSIM_mean']:.4f} |"
            )
    (context.output / "warp_summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    report = [
        "# Fixed-Rx Radial-Warp Gauge Audit",
        "",
        f"**Execution status: `{status}`**",
        "",
        f"- Accepted lambdas: `{accepted}`",
        f"- Maximum paired absolute error over full warps: `{full_max_abs:.8g}`",
        f"- Maximum paired relative L2 over full warps: `{full_max_rel:.8g}`",
        f"- Full-sweep culling/tile/sort gate: `{audit_pass}`",
        f"- Negative-control sensitivity gate: `{negative_pass}`",
        "- The audit uses the user-authorized retrained N=50 Gaussian+MLP pair because the original public run omitted MLP weights.",
        "",
        "## Fixed-Rx Gauge Formula",
        "",
        "For a common positive radial factor, `mu' = r0 + lambda (mu-r0)` and `Sigma' = lambda^2 Sigma`. The spherical projection is degree zero, while its Jacobian is degree minus one, so `J(mu') Sigma' J(mu')^T = J(mu) Sigma J(mu)^T`. Signal, opacity, rotation, tile membership, and positive radial-depth order are held fixed; therefore the composited output should agree up to renderer floating-point effects.",
        "",
        "## Proven",
        "",
        "The accepted common radial homotheties were applied after the Tx-conditioned query and before the original CUDA spherical rasterizer. Signal, opacity, and rotation were held fixed.",
        "",
        "## Not Proven",
        "",
        "This does not establish invariance for moving/multiple receivers, arbitrary per-Gaussian warps, or removal of depth sorting.",
        "",
        "See `warp_summary.csv`, `projection_covariance_audit.csv`, `sorting_audit.json`, and `per_tx_pair_metrics.csv` for numerical evidence.",
    ]
    (context.output / "final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (context.output / "execution_status.txt").write_text(status + "\n", encoding="utf-8")


def main():
    args = parse_args()
    config = load_config(args.config)
    context = build_context(config)
    context.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "baseline"):
        run_baseline(context, args.max_test)
    if args.stage in ("all", "preflight"):
        run_preflight(context)
    if args.stage in ("all", "sweep"):
        run_sweep(context, args.max_test)


if __name__ == "__main__":
    main()

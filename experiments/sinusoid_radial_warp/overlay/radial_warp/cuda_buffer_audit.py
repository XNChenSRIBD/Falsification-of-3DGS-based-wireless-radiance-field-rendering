import math
from dataclasses import dataclass

import numpy as np
import torch
from diff_gaussian_rasterization import _C


ALIGNMENT = 128


@dataclass(frozen=True)
class CudaDebugPackage:
    render: torch.Tensor
    radii: torch.Tensor
    num_rendered: int
    depths: torch.Tensor
    means2d: torch.Tensor
    conic_opacity: torch.Tensor
    sorted_keys: np.ndarray
    sorted_ids: np.ndarray
    unsorted_keys: np.ndarray
    unsorted_ids: np.ndarray


def _aligned_offset(buffer, offset):
    address = buffer.data_ptr() + offset
    aligned = (address + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
    return aligned - buffer.data_ptr()


def _take(buffer, offset, count, dtype, item_size):
    offset = _aligned_offset(buffer, offset)
    byte_count = count * item_size
    value = buffer[offset : offset + byte_count].view(dtype)
    return value, offset + byte_count


def _parse_geometry(buffer, count):
    offset = 0
    depths, offset = _take(buffer, offset, count, torch.float32, 4)
    _clamped, offset = _take(buffer, offset, count * 3, torch.bool, 1)
    _internal_radii, offset = _take(buffer, offset, count, torch.int32, 4)
    means2d, offset = _take(buffer, offset, count * 2, torch.float32, 4)
    _cov3d, offset = _take(buffer, offset, count * 6, torch.float32, 4)
    conic_opacity, offset = _take(buffer, offset, count * 4, torch.float32, 4)
    return depths, means2d.reshape(count, 2), conic_opacity.reshape(count, 4)


def _parse_binning(buffer, count):
    offset = 0
    sorted_ids, offset = _take(buffer, offset, count, torch.int32, 4)
    unsorted_ids, offset = _take(buffer, offset, count, torch.int32, 4)
    sorted_keys, offset = _take(buffer, offset, count, torch.int64, 8)
    unsorted_keys, offset = _take(buffer, offset, count, torch.int64, 8)
    return tuple(value.detach().cpu().numpy() for value in (sorted_keys, sorted_ids, unsorted_keys, unsorted_ids))


def rasterize_effective_debug(context, effective):
    settings = context.camera
    empty = torch.Tensor([])
    args = (
        context.background,
        effective.means3d,
        empty,
        effective.opacity,
        effective.scales,
        effective.rotations,
        1.0,
        empty,
        settings.world_view_transform,
        settings.full_proj_transform,
        math.tan(settings.FoVx * 0.5),
        math.tan(settings.FoVy * 0.5),
        int(settings.image_height),
        int(settings.image_width),
        effective.signal,
        int(context.gaussians.active_sh_degree),
        settings.camera_center,
        False,
        False,
        False,
    )
    rendered_count, color, radii, geometry, binning, _image, _depth_image = _C.rasterize_gaussians(*args)
    depths, means2d, conic_opacity = _parse_geometry(geometry, effective.means3d.shape[0])
    sorted_keys, sorted_ids, unsorted_keys, unsorted_ids = _parse_binning(binning, rendered_count)
    return CudaDebugPackage(
        render=color.clamp(0, 1),
        radii=radii,
        num_rendered=int(rendered_count),
        depths=depths,
        means2d=means2d,
        conic_opacity=conic_opacity,
        sorted_keys=sorted_keys,
        sorted_ids=sorted_ids,
        unsorted_keys=unsorted_keys,
        unsorted_ids=unsorted_ids,
    )


def _sequence_mismatch(left, right):
    left_count = left.shape[0]
    right_count = right.shape[0]
    common = min(left_count, right_count)
    changed = left[:common] != right[:common]
    if changed.ndim > 1:
        changed = np.any(changed, axis=tuple(range(1, changed.ndim)))
    return int(abs(left_count - right_count) + np.count_nonzero(changed))


def compare_cuda_debug(original, warped):
    active_original = original.radii > 0
    active_warped = warped.radii > 0
    active_mismatch = int(torch.count_nonzero(active_original != active_warped).item())

    original_sorted_tiles = original.sorted_keys >> np.int64(32)
    warped_sorted_tiles = warped.sorted_keys >> np.int64(32)
    original_unsorted_tiles = original.unsorted_keys >> np.int64(32)
    warped_unsorted_tiles = warped.unsorted_keys >> np.int64(32)
    original_membership = (original_unsorted_tiles << np.int64(32)) | original.unsorted_ids.astype(np.int64)
    warped_membership = (warped_unsorted_tiles << np.int64(32)) | warped.unsorted_ids.astype(np.int64)
    tile_mismatch = int(np.setxor1d(original_membership, warped_membership, assume_unique=True).size)

    if tile_mismatch == 0:
        tile_sequence_mismatch = _sequence_mismatch(original_sorted_tiles, warped_sorted_tiles)
        id_sequence_mismatch = _sequence_mismatch(original.sorted_ids, warped.sorted_ids)
        sort_mismatch = max(tile_sequence_mismatch, id_sequence_mismatch)
    else:
        sort_mismatch = tile_mismatch
    return {
        "active_mask_mismatch": active_mismatch,
        "tile_membership_mismatch": tile_mismatch,
        "sort_order_mismatch": sort_mismatch,
        "original_active": int(active_original.sum().item()),
        "warped_active": int(active_warped.sum().item()),
        "radii_mismatch": int(torch.count_nonzero(original.radii != warped.radii).item()),
        "original_instances": original.num_rendered,
        "warped_instances": warped.num_rendered,
    }


def _covariance_from_conic(conic):
    a = conic[:, 0]
    b = conic[:, 1]
    c = conic[:, 2]
    determinant = a * c - b * b
    inverse_det = 1.0 / determinant
    row0 = torch.stack((c * inverse_det, -b * inverse_det), dim=1)
    row1 = torch.stack((-b * inverse_det, a * inverse_det), dim=1)
    return torch.stack((row0, row1), dim=1)


def audit_cuda_projection(original, warped, width, fixed_subset=None):
    active = (original.radii > 0) & (warped.radii > 0)
    if fixed_subset is not None:
        selected = torch.zeros_like(active)
        selected[fixed_subset] = True
        active &= selected
    ids = torch.nonzero(active, as_tuple=False).flatten()
    if ids.numel() == 0:
        raise RuntimeError("CUDA projection audit has no active primitives")

    center_delta = torch.abs(warped.means2d[ids] - original.means2d[ids])
    center_delta[:, 0] = torch.minimum(center_delta[:, 0], width - center_delta[:, 0])
    original_covariance = _covariance_from_conic(original.conic_opacity[ids])
    warped_covariance = _covariance_from_conic(warped.conic_opacity[ids])
    numerator = torch.linalg.matrix_norm(warped_covariance - original_covariance, ord="fro", dim=(-2, -1))
    denominator = torch.linalg.matrix_norm(original_covariance, ord="fro", dim=(-2, -1)) + 1.0e-12
    return {
        "projected_center_max_error": float(center_delta.max().item()),
        "projected_covariance_max_relative_error": float(torch.max(numerator / denominator).item()),
        "projection_active_subset": int(ids.numel()),
    }

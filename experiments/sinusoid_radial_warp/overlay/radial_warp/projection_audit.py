import math

import torch


CUDA_EPS = 1.0e-7


def camera_coordinates(means3d, viewmatrix):
    ones = torch.ones_like(means3d[:, :1])
    return torch.cat((means3d, ones), dim=1) @ viewmatrix


def project_lonlat_pixels(means3d, viewmatrix, width, height):
    camera = camera_coordinates(means3d, viewmatrix)[:, :3]
    radius = torch.sqrt(torch.sum(camera * camera, dim=1))
    lon = torch.atan2(camera[:, 0], camera[:, 2])
    lat = torch.asin(torch.clamp(camera[:, 1] / (radius + CUDA_EPS), -1.0, 1.0))
    x = ((lon / math.pi + 1.0) * width - 1.0) * 0.5
    y = ((lat * (2.0 / math.pi) + 1.0) * height - 1.0) * 0.5
    return torch.stack((x, y), dim=1)


def covariance_from_scale_rotation(scales, rotations):
    r, x, y, z = rotations.unbind(dim=1)
    row0 = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)), dim=1)
    row1 = torch.stack((2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)), dim=1)
    row2 = torch.stack((2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)), dim=1)
    rotation = torch.stack((row0, row1, row2), dim=1)
    transform = torch.diag_embed(scales) @ rotation
    return transform.transpose(1, 2) @ transform


def spherical_jacobian_world(means3d, viewmatrix, width, height):
    camera = camera_coordinates(means3d, viewmatrix)[:, :3]
    tx, ty, tz = camera.unbind(dim=1)
    xz2 = tx * tx + tz * tz
    inv_xz2 = 1.0 / (xz2 + CUDA_EPS)
    xz = torch.sqrt(xz2)
    inv_xz = 1.0 / (xz + CUDA_EPS)
    radius2 = xz2 + ty * ty
    inv_radius2 = 1.0 / (radius2 + CUDA_EPS)
    wx = width * 0.5 / math.pi
    hy = height / math.pi

    row_x = torch.stack((wx * tz * inv_xz2, torch.zeros_like(tx), -wx * tx * inv_xz2), dim=1)
    row_y = torch.stack(
        (-hy * tx * ty * inv_xz * inv_radius2, hy * xz * inv_radius2, -hy * tz * ty * inv_xz * inv_radius2),
        dim=1,
    )
    jac_camera = torch.stack((row_x, row_y), dim=1)
    world_to_camera = viewmatrix[:3, :3].transpose(0, 1)
    return jac_camera @ world_to_camera


def projected_covariance(means3d, scales, rotations, viewmatrix, width, height):
    covariance = covariance_from_scale_rotation(scales, rotations)
    jacobian = spherical_jacobian_world(means3d, viewmatrix, width, height)
    projected = jacobian @ covariance @ jacobian.transpose(1, 2)
    projected[:, 0, 0] += 0.3
    projected[:, 1, 1] += 0.3
    return projected


def audit_projection(original, warped, viewmatrix, width, height, subset=None):
    if subset is not None:
        original_means = original.means3d[subset]
        original_scales = original.scales[subset]
        original_rotations = original.rotations[subset]
        warped_means = warped.means3d[subset]
        warped_scales = warped.scales[subset]
        warped_rotations = warped.rotations[subset]
    else:
        original_means, original_scales, original_rotations = original.means3d, original.scales, original.rotations
        warped_means, warped_scales, warped_rotations = warped.means3d, warped.scales, warped.rotations

    original_pixels = project_lonlat_pixels(original_means, viewmatrix, width, height)
    warped_pixels = project_lonlat_pixels(warped_means, viewmatrix, width, height)
    original_cov = projected_covariance(original_means, original_scales, original_rotations, viewmatrix, width, height)
    warped_cov = projected_covariance(warped_means, warped_scales, warped_rotations, viewmatrix, width, height)
    center_delta = torch.abs(warped_pixels - original_pixels)
    center_delta[:, 0] = torch.minimum(center_delta[:, 0], width - center_delta[:, 0])
    center_error = torch.max(center_delta).item()
    numerator = torch.linalg.matrix_norm(warped_cov - original_cov, ord="fro", dim=(-2, -1))
    denominator = torch.linalg.matrix_norm(original_cov, ord="fro", dim=(-2, -1)) + 1.0e-12
    covariance_error = torch.max(numerator / denominator).item()
    return {
        "projected_center_max_error": center_error,
        "projected_covariance_max_relative_error": covariance_error,
    }

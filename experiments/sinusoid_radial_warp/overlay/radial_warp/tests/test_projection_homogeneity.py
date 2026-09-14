import torch

from radial_warp.projection_audit import project_lonlat_pixels, projected_covariance


def test_spherical_projection_and_covariance_are_radially_homogeneous():
    generator = torch.Generator().manual_seed(7)
    means = torch.randn(64, 3, generator=generator, dtype=torch.float64) + torch.tensor([2.0, 1.0, 4.0])
    scales = torch.rand(64, 3, generator=generator, dtype=torch.float64) + 0.1
    rotations = torch.randn(64, 4, generator=generator, dtype=torch.float64)
    rx = torch.tensor([0.3, -0.2, 0.4], dtype=torch.float64)
    view = torch.eye(4, dtype=torch.float64)
    view[3, :3] = -rx
    value = 0.8
    warped_means = rx + value * (means - rx)

    original_pixels = project_lonlat_pixels(means, view, 360, 90)
    warped_pixels = project_lonlat_pixels(warped_means, view, 360, 90)
    original_covariance = projected_covariance(means, scales, rotations, view, 360, 90)
    warped_covariance = projected_covariance(warped_means, value * scales, rotations, view, 360, 90)

    # CUDA's 1e-7 denominator stabilizer is intentionally reproduced, so this
    # is numerical rather than symbolic equality.
    torch.testing.assert_close(warped_pixels, original_pixels, rtol=0, atol=2e-6)
    torch.testing.assert_close(warped_covariance, original_covariance, rtol=2e-6, atol=2e-6)

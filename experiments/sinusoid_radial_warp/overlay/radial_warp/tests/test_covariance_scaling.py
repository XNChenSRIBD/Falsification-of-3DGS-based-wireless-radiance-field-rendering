import torch

from radial_warp.projection_audit import covariance_from_scale_rotation
from radial_warp.tests.helpers import make_effective


def test_covariance_scales_quadratically():
    effective = make_effective()
    value = 1.25
    original = covariance_from_scale_rotation(effective.scales, effective.rotations)
    warped = covariance_from_scale_rotation(value * effective.scales, effective.rotations)
    torch.testing.assert_close(warped, value**2 * original, rtol=1e-12, atol=1e-12)

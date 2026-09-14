import torch

from radial_warp.tests.helpers import make_effective
from radial_warp.warp_adapter import FixedRxRadialWarpAdapter


def test_center_formula():
    effective = make_effective()
    rx = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    value = 0.67
    warped = FixedRxRadialWarpAdapter(rx, value).warp_effective_primitives(effective)
    expected = rx[None, :] + value * (effective.means3d - rx[None, :])
    torch.testing.assert_close(warped.means3d, expected, rtol=0, atol=0)

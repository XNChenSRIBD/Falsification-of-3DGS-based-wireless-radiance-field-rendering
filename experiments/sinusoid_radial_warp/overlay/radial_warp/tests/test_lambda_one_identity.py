import torch

from radial_warp.tests.helpers import make_effective
from radial_warp.warp_adapter import FixedRxRadialWarpAdapter


def test_lambda_one_returns_bitwise_identical_effective_object():
    effective = make_effective()
    warped = FixedRxRadialWarpAdapter([10.0, -4.0, 2.0], 1.0).warp_effective_primitives(effective)
    assert warped is effective
    for name in ("means3d", "scales", "rotations", "signal", "opacity"):
        assert torch.equal(getattr(warped, name), getattr(effective, name))

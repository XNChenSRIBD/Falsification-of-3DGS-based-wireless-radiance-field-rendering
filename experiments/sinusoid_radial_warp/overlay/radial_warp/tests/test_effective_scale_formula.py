import torch

from radial_warp.tests.helpers import make_effective
from radial_warp.warp_adapter import FixedRxRadialWarpAdapter


def test_effective_scale_formula_and_held_attributes():
    effective = make_effective()
    value = 1.5
    warped = FixedRxRadialWarpAdapter(torch.zeros(3), value).warp_effective_primitives(effective)
    torch.testing.assert_close(warped.scales, value * effective.scales, rtol=0, atol=0)
    assert torch.equal(warped.rotations, effective.rotations)
    assert torch.equal(warped.signal, effective.signal)
    assert torch.equal(warped.opacity, effective.opacity)

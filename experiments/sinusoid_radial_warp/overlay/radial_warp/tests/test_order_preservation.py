import torch

from radial_warp.sorting_audit import compare_sort_order, radial_depth


def test_positive_common_radial_scale_preserves_depth_order():
    means = torch.tensor([[1.0, 0.0, 1.0], [4.0, 1.0, 2.0], [2.0, 3.0, 5.0]], dtype=torch.float64)
    rx = torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64)
    view = torch.eye(4, dtype=torch.float64)
    view[3, :3] = -rx
    warped = rx + 1.5 * (means - rx)
    assert compare_sort_order(means, warped, view) == 0
    torch.testing.assert_close(radial_depth(warped, view), 1.5 * radial_depth(means, view), rtol=1e-12, atol=1e-12)

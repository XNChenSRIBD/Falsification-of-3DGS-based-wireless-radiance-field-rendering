import torch


def gaussian_footprint(grid, center, covariance):
    delta = grid - center
    inverse = torch.linalg.inv(covariance)
    exponent = torch.einsum("...i,ij,...j->...", delta, inverse, delta)
    return torch.exp(-0.5 * exponent)


def test_unpaired_center_or_scale_change_alters_projected_footprint():
    axis = torch.linspace(-4.0, 4.0, 65, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)
    center = torch.zeros(2, dtype=torch.float64)
    covariance = torch.tensor([[1.3, 0.2], [0.2, 0.7]], dtype=torch.float64)
    value = 0.67

    original = gaussian_footprint(grid, center, covariance)
    full = gaussian_footprint(grid, center, covariance)
    center_only = gaussian_footprint(grid, center, covariance / value**2)
    scale_only = gaussian_footprint(grid, center, covariance * value**2)

    full_error = torch.mean((full - original) ** 2)
    assert full_error == 0
    assert torch.mean((center_only - original) ** 2) > 1e-4
    assert torch.mean((scale_only - original) ** 2) > 1e-4

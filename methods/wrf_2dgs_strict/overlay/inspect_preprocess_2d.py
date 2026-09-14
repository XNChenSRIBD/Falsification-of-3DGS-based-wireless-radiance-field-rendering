import math
import os
import sys

import torch


ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "submodules", "diff-gaussian-rasterization"))

from gaussian_renderer_2d import _packed_pixel_covariance  # noqa: E402
from scene.gaussian_model_2d import GaussianModel2D  # noqa: E402


def main():
    torch.manual_seed(17)
    model = GaussianModel2D(0)
    model.gaussian_init(512)
    covariance = _packed_pixel_covariance(model.get_scaling, model.get_rotation, 360, 90)
    a = covariance[:, 0] + 0.3
    b = covariance[:, 1]
    c = covariance[:, 2] + 0.3
    determinant = a * c - b.square()
    middle = 0.5 * (a + c)
    lambda1 = middle + torch.sqrt(torch.maximum(middle.square() - determinant, torch.full_like(middle, 0.1)))
    radii = torch.ceil(3.0 * torch.sqrt(torch.clamp_min(lambda1, 0.0))).to(torch.int64)
    pixel_x = ((model.get_xy[:, 0] + 1.0) * 360.0 - 1.0) * 0.5
    pixel_y = ((model.get_xy[:, 1] + 1.0) * 90.0 - 1.0) * 0.5
    tile_counts = []
    for x, y, radius in zip(pixel_x.tolist(), pixel_y.tolist(), radii.tolist()):
        min_x = min(23, max(0, int((x - radius) / 16)))
        min_y = min(6, max(0, int((y - radius) / 16)))
        max_x = min(23, max(0, int((x + radius + 15) / 16)))
        max_y = min(6, max(0, int((y + radius + 15) / 16)))
        tile_counts.append((max_x - min_x) * (max_y - min_y))
    print(f"finite_covariance={torch.isfinite(covariance).all().item()}")
    print(f"positive_determinant={(determinant > 0).all().item()}")
    print(f"radius_min_mean_max={radii.min().item()},{radii.float().mean().item():.3f},{radii.max().item()}")
    print(f"tile_count_min_mean_max={min(tile_counts)},{sum(tile_counts) / len(tile_counts):.3f},{max(tile_counts)}")
    print(f"num_rendered_expected={sum(tile_counts)}")
    print(f"grid_tiles={math.ceil(360 / 16) * math.ceil(90 / 16)}")


if __name__ == "__main__":
    main()

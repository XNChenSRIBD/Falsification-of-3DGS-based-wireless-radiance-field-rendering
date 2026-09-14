import math
import os
import sys

import torch
import yaml
from scipy.spatial.transform import Rotation


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(
    0, os.path.join(PROJECT_ROOT, "submodules", "diff-gaussian-rasterization")
)

from diff_gaussian_rasterization import (  # noqa: E402
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from gaussian_renderer_2d import _packed_pixel_covariance  # noqa: E402
from scene.gaussian_model_2d import (  # noqa: E402
    project_wrfgs_isotropic_gaussians,
)
from utils.generate_camera import generate_new_cam  # noqa: E402


def settings(camera, direct_2d):
    return GaussianRasterizationSettings(
        image_height=camera.image_height,
        image_width=camera.image_width,
        tanfovx=math.tan(camera.FoVx * 0.5),
        tanfovy=math.tan(camera.FoVy * 0.5),
        bg=torch.zeros(3, device="cuda"),
        scale_modifier=1.0,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=0,
        campos=camera.camera_center,
        prefiltered=False,
        debug=False,
        antialiasing=False,
        preprojected_2d=direct_2d,
    )


def main():
    data_root = os.environ.get(
        "RFID_DATA_ROOT", os.path.join(PROJECT_ROOT, "data_test200")
    )
    with open(os.path.join(data_root, "gateway_info.yml"), encoding="utf-8") as stream:
        gateway = yaml.safe_load(stream)["gateway1"]
    rotation = torch.from_numpy(
        Rotation.from_quat(gateway["orientation"]).as_matrix()
    ).float()
    camera = generate_new_cam(rotation, gateway["position"])
    points = torch.tensor(
        [
            [15.0, 2.0, 10.0],
            [-12.0, 5.0, 7.0],
            [5.0, -8.0, 20.0],
            [20.0, 10.0, -5.0],
            [-15.0, -3.0, -10.0],
        ],
        device="cuda",
    )
    physical_scales = torch.tensor(
        [0.8, 1.1, 1.5, 2.0, 1.3], device="cuda"
    )
    xy, normalized_scales, angles, _ = project_wrfgs_isotropic_gaussians(
        points,
        physical_scales.square(),
        camera.world_view_transform,
        camera.image_width,
        camera.image_height,
    )
    packed_covariance = _packed_pixel_covariance(
        normalized_scales,
        angles,
        camera.image_width,
        camera.image_height,
    )
    rasterizer_3d = GaussianRasterizer(raster_settings=settings(camera, False))
    rasterizer_2d = GaussianRasterizer(raster_settings=settings(camera, True))
    max_errors = []
    radius_matches = []
    for index in range(points.shape[0]):
        color = torch.tensor([[0.2, 0.6, 0.9]], device="cuda")
        opacity = torch.tensor([[0.35]], device="cuda")
        dummy = torch.zeros((1, 3), device="cuda")
        scale3d = physical_scales[index].repeat(1, 3)
        rotation3d = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda")
        image_3d, radius_3d, _ = rasterizer_3d(
            means3D=points[index : index + 1],
            means2D=dummy,
            shs=None,
            colors_precomp=color,
            opacities=opacity,
            scales=scale3d,
            rotations=rotation3d,
            cov3D_precomp=None,
        )
        direct_mean = torch.cat(
            [xy[index : index + 1], torch.zeros((1, 1), device="cuda")], dim=-1
        )
        image_2d, radius_2d, _ = rasterizer_2d(
            means3D=direct_mean,
            means2D=dummy,
            shs=None,
            colors_precomp=color,
            opacities=opacity,
            scales=None,
            rotations=None,
            cov3D_precomp=packed_covariance[index : index + 1],
        )
        max_error = (image_3d - image_2d).abs().max().item()
        max_errors.append(max_error)
        radius_match = int(radius_3d.item()) == int(radius_2d.item())
        radius_matches.append(radius_match)
        print(
            f"point={index} xy=({xy[index, 0].item():.7f},"
            f"{xy[index, 1].item():.7f}) "
            f"radius={int(radius_3d.item())}/{int(radius_2d.item())} "
            f"max_error={max_error:.9e}"
        )

    passed = max(max_errors) < 2.0e-5 and all(radius_matches)
    print(f"max_projection_render_error={max(max_errors):.9e}")
    print(f"all_radii_match={all(radius_matches)}")
    print(f"projection_parity={passed}")
    if not passed:
        raise SystemExit("one-time WRF projection parity test failed")


if __name__ == "__main__":
    main()

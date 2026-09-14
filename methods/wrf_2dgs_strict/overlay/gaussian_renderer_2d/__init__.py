import math

import torch
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

from scene.gaussian_model_2d import GaussianModel2D
from utils.sh_utils import C0


def _packed_pixel_covariance(scales, angles, image_width, image_height):
    pixel_scale = scales * scales.new_tensor(
        [image_width * 0.5, image_height * 0.5]
    )
    scale_x_sq = pixel_scale[:, 0].square()
    scale_y_sq = pixel_scale[:, 1].square()
    angle = angles.squeeze(-1)
    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)
    cos_sq = cos_angle.square()
    sin_sq = sin_angle.square()

    cov_xx = cos_sq * scale_x_sq + sin_sq * scale_y_sq
    cov_xy = cos_angle * sin_angle * (scale_x_sq - scale_y_sq)
    cov_yy = sin_sq * scale_x_sq + cos_sq * scale_y_sq
    zeros = torch.zeros_like(cov_xx)
    return torch.stack([cov_xx, cov_xy, cov_yy, zeros, zeros, zeros], dim=-1)


def render(
    viewpoint_camera,
    pc: GaussianModel2D,
    pipe,
    bg_color,
    d_xy,
    d_rotation,
    d_scaling,
    d_signal,
    scaling_modifier=1.0,
    separate_sh=False,
    override_color=None,
    use_trained_exp=False,
):
    """Render direct 2D Gaussians with WRF-GS+ query and alpha compositing."""
    del d_xy, separate_sh, use_trained_exp
    image_height = int(viewpoint_camera.image_height)
    image_width = int(viewpoint_camera.image_width)
    point_count = pc.num_gaussians

    screenspace_points = torch.zeros(
        (point_count, 3),
        dtype=pc.get_xy.dtype,
        device=pc.get_xy.device,
        requires_grad=True,
    )
    screenspace_points.retain_grad()

    # WRF-GS+ computes d_xyz but does not add it to pc.get_xyz. The strict 2D
    # counterpart therefore keeps the learned d_xy head unused as well.
    means_2d = torch.cat(
        [pc.get_xy, torch.zeros_like(pc.get_xy[:, :1])], dim=-1
    )
    scales_2d = (pc.get_scaling + d_scaling) * scaling_modifier
    angles_2d = pc.get_rotation + d_rotation
    covariance_2d = _packed_pixel_covariance(
        scales_2d, angles_2d, image_width, image_height
    )

    if override_color is None:
        sh0 = pc.get_features[:, 0, :] + d_signal
        colors = torch.clamp_min(C0 * sh0 + 0.5, 0.0)
    else:
        colors = override_color

    raster_settings = GaussianRasterizationSettings(
        image_height=image_height,
        image_width=image_width,
        tanfovx=math.tan(viewpoint_camera.FoVx * 0.5),
        tanfovy=math.tan(viewpoint_camera.FoVy * 0.5),
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=0,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing,
        preprojected_2d=True,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    rendered_image, radii, depth_image = rasterizer(
        means3D=means_2d,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=colors,
        opacities=pc.get_opacity,
        scales=None,
        rotations=None,
        cov3D_precomp=covariance_2d,
    )
    rendered_image = rendered_image.clamp(0.0, 1.0)
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": depth_image,
    }

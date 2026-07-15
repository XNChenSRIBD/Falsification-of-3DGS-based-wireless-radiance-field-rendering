import os
import math

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from torch import nn

from utils.general_utils import get_expon_lr_func, inverse_sigmoid
from utils.sh_utils import RGB2SH
from utils.system_utils import mkdir_p


def project_wrfgs_isotropic_gaussians(
    xyz,
    distance_squared,
    world_view_transform,
    image_width,
    image_height,
):
    """Apply WRF-GS+'s fixed-Rx spherical projection once at initialization."""
    matrix = world_view_transform.to(device=xyz.device, dtype=xyz.dtype).contiguous()
    flat = matrix.reshape(-1)
    x, y, z = xyz.unbind(dim=-1)
    camera_xyz = torch.stack(
        [
            flat[0] * x + flat[4] * y + flat[8] * z + flat[12],
            flat[1] * x + flat[5] * y + flat[9] * z + flat[13],
            flat[2] * x + flat[6] * y + flat[10] * z + flat[14],
        ],
        dim=-1,
    )
    tx, ty, tz = camera_xyz.unbind(dim=-1)
    txz_squared = tx.square() + tz.square()
    txz = torch.sqrt(txz_squared)
    radius_squared = txz_squared + ty.square()
    radius = torch.sqrt(radius_squared)

    longitude = torch.atan2(tx, tz)
    latitude = torch.asin(torch.clamp(ty / (radius + 1.0e-7), -1.0, 1.0))
    xy = torch.stack([longitude / math.pi, latitude * (2.0 / math.pi)], dim=-1)

    txz_squared_inv = 1.0 / (txz_squared + 1.0e-7)
    txz_inv = 1.0 / (txz + 1.0e-7)
    radius_squared_inv = 1.0 / (radius_squared + 1.0e-7)
    width_div_2pi = image_width * 0.5 / math.pi
    height_div_pi = image_height / math.pi
    dpx_dtx = width_div_2pi * tz * txz_squared_inv
    dpx_dtz = -width_div_2pi * tx * txz_squared_inv
    dpy_dtx = (
        -height_div_pi * tx * ty * txz_inv * radius_squared_inv
    )
    dpy_dty = height_div_pi * txz * radius_squared_inv
    dpy_dtz = (
        -height_div_pi * tz * ty * txz_inv * radius_squared_inv
    )

    covariance_xx = distance_squared * (
        dpx_dtx.square() + dpx_dtz.square()
    )
    covariance_xy = distance_squared * (
        dpx_dtx * dpy_dtx + dpx_dtz * dpy_dtz
    )
    covariance_yy = distance_squared * (
        dpy_dtx.square() + dpy_dty.square() + dpy_dtz.square()
    )
    covariance = torch.stack(
        [
            torch.stack([covariance_xx, covariance_xy], dim=-1),
            torch.stack([covariance_xy, covariance_yy], dim=-1),
        ],
        dim=-2,
    )
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    eigenvalues = torch.clamp_min(eigenvalues, 1.0e-12)
    major_vector = eigenvectors[:, :, 1]
    angles = torch.atan2(major_vector[:, 1], major_vector[:, 0]).unsqueeze(-1)
    pixel_scales = torch.sqrt(eigenvalues[:, [1, 0]])
    normalized_scales = pixel_scales / pixel_scales.new_tensor(
        [image_width * 0.5, image_height * 0.5]
    )
    return xy, normalized_scales, angles, camera_xyz


class GaussianModel2D:
    """Direct angular-canvas counterpart of WRF-GS+'s GaussianModel."""

    def __init__(self, sh_degree=0, optimizer_type="default"):
        if sh_degree != 0:
            raise ValueError("Strict WRF-2DGS currently mirrors WRF-GS+'s SH degree 0 setup")
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self.optimizer_type = optimizer_type
        self._xy = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xy_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 5
        self.pretrained_exposures = None

    @property
    def get_xy(self):
        return self._xy

    @property
    def get_xyz(self):
        zeros = torch.zeros_like(self._xy[:, :1])
        return torch.cat([self._xy, zeros], dim=-1)

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return self._rotation

    @property
    def get_features(self):
        return torch.cat([self._features_dc, self._features_rest], dim=1)

    @property
    def get_features_dc(self):
        return self._features_dc

    @property
    def get_features_rest(self):
        return self._features_rest

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    @property
    def num_gaussians(self):
        return int(self._xy.shape[0])

    @property
    def gaussian_parameter_count(self):
        return sum(
            tensor.numel()
            for tensor in (
                self._xy,
                self._features_dc,
                self._features_rest,
                self._opacity,
                self._scaling,
                self._rotation,
            )
        )

    def oneupSHdegree(self):
        return None

    def gaussian_init(
        self,
        num_gaussians=200_000,
        world_view_transform=None,
        image_width=360,
        image_height=90,
    ):
        device = torch.device("cuda")
        source_xyz = torch.randn((num_gaussians, 3), device=device) * 20.0
        if world_view_transform is None:
            world_view_transform = torch.eye(4, device=device)
        source_dist2 = torch.clamp_min(distCUDA2(source_xyz), 1.0e-7)
        xy, projected_scales, rotations, _ = project_wrfgs_isotropic_gaussians(
            source_xyz,
            source_dist2,
            world_view_transform,
            image_width,
            image_height,
        )
        colors = RGB2SH(torch.rand((num_gaussians, 3), device=device))
        features = torch.zeros(
            (num_gaussians, 3, (self.max_sh_degree + 1) ** 2), device=device
        )
        features[:, :3, 0] = colors

        scales = torch.log(projected_scales)
        opacities = inverse_sigmoid(
            torch.full((num_gaussians, 1), 0.1, device=device)
        )

        self._xy = nn.Parameter(xy.requires_grad_(True))
        self._features_dc = nn.Parameter(
            features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rotations.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros(num_gaussians, device=device)

        exposure = torch.eye(3, 4, device=device)[None]
        self._exposure = nn.Parameter(exposure.requires_grad_(True))
        print(
            "Number of 2D Gaussians at initialisation: "
            f"{num_gaussians} (one-time WRF spherical projection)"
        )

    def capture(self):
        return (
            self.active_sh_degree,
            self._xy,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xy_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )

    def restore(self, model_args, training_args):
        (
            self.active_sh_degree,
            self._xy,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            xy_gradient_accum,
            denom,
            optimizer_state,
            self.spatial_lr_scale,
        ) = model_args
        self.training_setup(training_args)
        self.xy_gradient_accum = xy_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(optimizer_state)

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        device = self._xy.device
        self.xy_gradient_accum = torch.zeros((self.num_gaussians, 1), device=device)
        self.denom = torch.zeros((self.num_gaussians, 1), device=device)
        groups = [
            {
                "params": [self._xy],
                "lr": training_args.position_lr_init * self.spatial_lr_scale,
                "name": "xy",
            },
            {"params": [self._features_dc], "lr": training_args.feature_lr, "name": "f_dc"},
            {
                "params": [self._features_rest],
                "lr": training_args.feature_lr / 20.0,
                "name": "f_rest",
            },
            {"params": [self._opacity], "lr": training_args.opacity_lr, "name": "opacity"},
            {"params": [self._scaling], "lr": training_args.scaling_lr, "name": "scaling"},
            {"params": [self._rotation], "lr": training_args.rotation_lr, "name": "rotation"},
        ]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
        self.exposure_optimizer = torch.optim.Adam([self._exposure])
        self.xy_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )
        self.exposure_scheduler_args = get_expon_lr_func(
            training_args.exposure_lr_init,
            training_args.exposure_lr_final,
            lr_delay_steps=training_args.exposure_lr_delay_steps,
            lr_delay_mult=training_args.exposure_lr_delay_mult,
            max_steps=training_args.iterations,
        )

    def update_learning_rate(self, iteration):
        for group in self.exposure_optimizer.param_groups:
            group["lr"] = self.exposure_scheduler_args(iteration)
        for group in self.optimizer.param_groups:
            if group["name"] == "xy":
                learning_rate = self.xy_scheduler_args(iteration)
                group["lr"] = learning_rate
                return learning_rate
        return None

    def reset_opacity(self):
        new_opacity = inverse_sigmoid(
            torch.minimum(self.get_opacity, torch.full_like(self.get_opacity, 0.01))
        )
        self._opacity = self.replace_tensor_to_optimizer(new_opacity, "opacity")["opacity"]

    def replace_tensor_to_optimizer(self, tensor, name):
        output = {}
        for group in self.optimizer.param_groups:
            if group["name"] != name:
                continue
            old_parameter = group["params"][0]
            stored_state = self.optimizer.state.get(old_parameter)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
                del self.optimizer.state[old_parameter]
            group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
            if stored_state is not None:
                self.optimizer.state[group["params"][0]] = stored_state
            output[name] = group["params"][0]
        return output

    def _prune_optimizer(self, keep_mask):
        output = {}
        for group in self.optimizer.param_groups:
            old_parameter = group["params"][0]
            stored_state = self.optimizer.state.get(old_parameter)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][keep_mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][keep_mask]
                del self.optimizer.state[old_parameter]
            group["params"][0] = nn.Parameter(old_parameter[keep_mask].requires_grad_(True))
            if stored_state is not None:
                self.optimizer.state[group["params"][0]] = stored_state
            output[group["name"]] = group["params"][0]
        return output

    def prune_points(self, prune_mask):
        keep_mask = ~prune_mask
        tensors = self._prune_optimizer(keep_mask)
        self._xy = tensors["xy"]
        self._features_dc = tensors["f_dc"]
        self._features_rest = tensors["f_rest"]
        self._opacity = tensors["opacity"]
        self._scaling = tensors["scaling"]
        self._rotation = tensors["rotation"]
        self.xy_gradient_accum = self.xy_gradient_accum[keep_mask]
        self.denom = self.denom[keep_mask]
        self.max_radii2D = self.max_radii2D[keep_mask]
        self.tmp_radii = self.tmp_radii[keep_mask]

    def cat_tensors_to_optimizer(self, tensors):
        output = {}
        for group in self.optimizer.param_groups:
            extension = tensors[group["name"]]
            old_parameter = group["params"][0]
            stored_state = self.optimizer.state.get(old_parameter)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat(
                    [stored_state["exp_avg"], torch.zeros_like(extension)], dim=0
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    [stored_state["exp_avg_sq"], torch.zeros_like(extension)], dim=0
                )
                del self.optimizer.state[old_parameter]
            group["params"][0] = nn.Parameter(
                torch.cat([old_parameter, extension], dim=0).requires_grad_(True)
            )
            if stored_state is not None:
                self.optimizer.state[group["params"][0]] = stored_state
            output[group["name"]] = group["params"][0]
        return output

    def densification_postfix(
        self,
        new_xy,
        new_features_dc,
        new_features_rest,
        new_opacity,
        new_scaling,
        new_rotation,
        new_tmp_radii,
    ):
        tensors = self.cat_tensors_to_optimizer(
            {
                "xy": new_xy,
                "f_dc": new_features_dc,
                "f_rest": new_features_rest,
                "opacity": new_opacity,
                "scaling": new_scaling,
                "rotation": new_rotation,
            }
        )
        self._xy = tensors["xy"]
        self._features_dc = tensors["f_dc"]
        self._features_rest = tensors["f_rest"]
        self._opacity = tensors["opacity"]
        self._scaling = tensors["scaling"]
        self._rotation = tensors["rotation"]
        self.tmp_radii = torch.cat([self.tmp_radii, new_tmp_radii])
        device = self._xy.device
        self.xy_gradient_accum = torch.zeros((self.num_gaussians, 1), device=device)
        self.denom = torch.zeros((self.num_gaussians, 1), device=device)
        self.max_radii2D = torch.zeros(self.num_gaussians, device=device)

    def densify_and_split(self, grads, threshold, scene_extent, copies=2):
        initial_count = self.num_gaussians
        padded_grad = torch.zeros(initial_count, device=self._xy.device)
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected = padded_grad >= threshold
        selected &= self.get_scaling.max(dim=1).values > self.percent_dense * scene_extent

        stds = self.get_scaling[selected].repeat(copies, 1)
        samples = torch.normal(torch.zeros_like(stds), stds)
        angles = self._rotation[selected].repeat(copies, 1).squeeze(-1)
        cos_angle = torch.cos(angles)
        sin_angle = torch.sin(angles)
        rotated_samples = torch.stack(
            [
                cos_angle * samples[:, 0] - sin_angle * samples[:, 1],
                sin_angle * samples[:, 0] + cos_angle * samples[:, 1],
            ],
            dim=-1,
        )
        new_xy = rotated_samples + self._xy[selected].repeat(copies, 1)
        new_scaling = torch.log(
            self.get_scaling[selected].repeat(copies, 1) / (0.8 * copies)
        )
        new_rotation = self._rotation[selected].repeat(copies, 1)
        new_features_dc = self._features_dc[selected].repeat(copies, 1, 1)
        new_features_rest = self._features_rest[selected].repeat(copies, 1, 1)
        new_opacity = self._opacity[selected].repeat(copies, 1)
        new_tmp_radii = self.tmp_radii[selected].repeat(copies)

        self.densification_postfix(
            new_xy,
            new_features_dc,
            new_features_rest,
            new_opacity,
            new_scaling,
            new_rotation,
            new_tmp_radii,
        )
        prune_filter = torch.cat(
            [
                selected,
                torch.zeros(
                    copies * int(selected.sum().item()),
                    device=self._xy.device,
                    dtype=torch.bool,
                ),
            ]
        )
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, threshold, scene_extent):
        selected = torch.norm(grads, dim=-1) >= threshold
        selected &= self.get_scaling.max(dim=1).values <= self.percent_dense * scene_extent
        self.densification_postfix(
            self._xy[selected],
            self._features_dc[selected],
            self._features_rest[selected],
            self._opacity[selected],
            self._scaling[selected],
            self._rotation[selected],
            self.tmp_radii[selected],
        )

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
        grads = self.xy_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.tmp_radii = radii
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze(-1)
        if max_screen_size:
            too_large_screen = self.max_radii2D > max_screen_size
            too_large_canvas = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask |= too_large_screen | too_large_canvas
        self.prune_points(prune_mask)
        self.tmp_radii = None
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_points, update_filter):
        gradients = viewspace_points.grad[update_filter, :2]
        self.xy_gradient_accum[update_filter] += torch.norm(
            gradients, dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1

    def construct_list_of_attributes(self):
        attributes = ["x", "y", "z", "nx", "ny", "nz"]
        for index in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            attributes.append(f"f_dc_{index}")
        for index in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            attributes.append(f"f_rest_{index}")
        attributes.append("opacity")
        attributes.extend(["scale_0", "scale_1", "rot_0"])
        return attributes

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))
        xy = self._xy.detach().cpu().numpy()
        xyz = np.concatenate([xy, np.zeros((xy.shape[0], 1), dtype=xy.dtype)], axis=1)
        normals = np.zeros_like(xyz)
        features_dc = (
            self._features_dc.detach()
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        features_rest = (
            self._features_rest.detach()
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        attributes = np.concatenate(
            [
                xyz,
                normals,
                features_dc,
                features_rest,
                self._opacity.detach().cpu().numpy(),
                self._scaling.detach().cpu().numpy(),
                self._rotation.detach().cpu().numpy(),
            ],
            axis=1,
        )
        dtype = [(name, "f4") for name in self.construct_list_of_attributes()]
        elements = np.empty(xyz.shape[0], dtype=dtype)
        elements[:] = list(map(tuple, attributes))
        PlyData([PlyElement.describe(elements, "vertex")]).write(path)

    def load_ply(self, path):
        ply = PlyData.read(path)
        vertex = ply.elements[0]
        xy = np.stack([np.asarray(vertex["x"]), np.asarray(vertex["y"])], axis=1)
        opacity = np.asarray(vertex["opacity"])[..., None]
        features_dc = np.stack(
            [np.asarray(vertex[f"f_dc_{index}"]) for index in range(3)], axis=1
        )[:, None, :]
        scale = np.stack(
            [np.asarray(vertex["scale_0"]), np.asarray(vertex["scale_1"])], axis=1
        )
        rotation = np.asarray(vertex["rot_0"])[..., None]
        device = torch.device("cuda")
        self._xy = nn.Parameter(torch.tensor(xy, device=device).requires_grad_(True))
        self._features_dc = nn.Parameter(
            torch.tensor(features_dc, device=device).requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            torch.empty((xy.shape[0], 0, 3), device=device).requires_grad_(True)
        )
        self._opacity = nn.Parameter(torch.tensor(opacity, device=device).requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scale, device=device).requires_grad_(True))
        self._rotation = nn.Parameter(
            torch.tensor(rotation, device=device).requires_grad_(True)
        )
        self.max_radii2D = torch.zeros(self.num_gaussians, device=device)

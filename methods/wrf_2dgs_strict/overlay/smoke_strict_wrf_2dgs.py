import os
import sys
from types import SimpleNamespace

import torch


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(
    0, os.path.join(PROJECT_ROOT, "submodules", "diff-gaussian-rasterization")
)

from gaussian_renderer_2d import _packed_pixel_covariance, render  # noqa: E402
from scene.deform_model_2d import DeformModel2D  # noqa: E402
from scene.gaussian_model_2d import GaussianModel2D  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402
from smoke_direct_2d_cuda import make_rasterizer  # noqa: E402


def finite_nonzero(parameter):
    gradient = parameter.grad
    return (
        gradient is not None
        and torch.isfinite(gradient).all().item()
        and gradient.abs().sum().item() > 0.0
    )


def main():
    torch.manual_seed(17)
    device = "cuda"
    training_args = SimpleNamespace(
        iterations=100,
        position_lr_init=0.00016,
        position_lr_final=0.0000016,
        position_lr_delay_mult=0.01,
        position_lr_max_steps=30_000,
        deform_lr_max_steps=600_000,
        feature_lr=0.0025,
        opacity_lr=0.025,
        scaling_lr=0.005,
        rotation_lr=0.001,
        exposure_lr_init=0.01,
        exposure_lr_final=0.001,
        exposure_lr_delay_steps=0,
        exposure_lr_delay_mult=0.0,
        percent_dense=0.01,
    )
    gaussians = GaussianModel2D(sh_degree=0)
    gaussians.gaussian_init(num_gaussians=512)
    gaussians.training_setup(training_args)
    deform = DeformModel2D(device=device)
    deform.train_setting(training_args)

    camera = SimpleNamespace(
        image_height=90,
        image_width=360,
        FoVx=1.0,
        FoVy=1.0,
        world_view_transform=torch.eye(4, device=device),
        full_proj_transform=torch.eye(4, device=device),
        camera_center=torch.zeros(3, device=device),
    )
    pipe = SimpleNamespace(debug=False, antialiasing=False)
    tx_position = torch.tensor([[0.12, -0.33, 0.47]], device=device)
    tx_query = tx_position.expand(gaussians.num_gaussians, -1)
    d_xy, d_rotation, d_scaling, d_signal = deform.step(
        gaussians.get_xy.detach(), tx_query
    )
    debug_colors = torch.clamp_min(
        0.28209479177387814 * (gaussians.get_features[:, 0, :] + d_signal) + 0.5,
        0.0,
    )
    rendered = render(
        camera,
        gaussians,
        pipe,
        torch.zeros(3, device=device),
        d_xy,
        d_rotation,
        d_scaling,
        d_signal,
    )
    base_rendered = render(
        camera,
        gaussians,
        pipe,
        torch.zeros(3, device=device),
        torch.zeros_like(d_xy),
        torch.zeros_like(d_rotation),
        torch.zeros_like(d_scaling),
        torch.zeros_like(d_signal),
    )
    override_rendered = render(
        camera,
        gaussians,
        pipe,
        torch.zeros(3, device=device),
        torch.zeros_like(d_xy),
        torch.zeros_like(d_rotation),
        torch.zeros_like(d_scaling),
        torch.zeros_like(d_signal),
        override_color=torch.ones((gaussians.num_gaussians, 3), device=device),
    )
    complex_spectrum = rendered["render"][0] + 1j * rendered["render"][1]
    prediction = torch.abs(complex_spectrum)
    target = torch.rand_like(prediction)
    loss_l1 = l1_loss(prediction, target)
    loss_ssim = ssim(prediction[None, None], target[None, None])
    loss = 0.8 * loss_l1 + 0.2 * (1.0 - loss_ssim)
    loss.backward()

    deform_parameter_count = sum(
        parameter.numel() for parameter in deform.deform.parameters()
    )
    checks = {
        "deform_param_count_564581": deform_parameter_count == 564_581,
        "bank_9_params_per_gaussian": gaussians.gaussian_parameter_count
        == 9 * gaussians.num_gaussians,
        "render_shape": tuple(rendered["render"].shape) == (3, 90, 360),
        "render_finite": torch.isfinite(rendered["render"]).all().item(),
        "xy_grad": finite_nonzero(gaussians._xy),
        "feature_grad": finite_nonzero(gaussians._features_dc),
        "opacity_grad": finite_nonzero(gaussians._opacity),
        "scale_grad": finite_nonzero(gaussians._scaling),
        "rotation_grad": finite_nonzero(gaussians._rotation),
        "signal_head_grad": finite_nonzero(deform.deform.gaussian_signal.weight),
        "scale_head_grad": finite_nonzero(deform.deform.gaussian_scaling.weight),
        "rotation_head_grad": finite_nonzero(deform.deform.gaussian_rotation.weight),
        "warp_head_unused": deform.deform.gaussian_warp.weight.grad is None,
        "densification_grad": rendered["viewspace_points"].grad is not None,
    }

    before_step = gaussians._features_dc.detach().clone()
    gaussians.optimizer.step()
    deform.optimizer.step()
    checks["optimizer_updates_bank"] = not torch.equal(
        before_step, gaussians._features_dc.detach()
    )

    # Exercise WRF-GS+'s clone/split/prune path with both small and large 2D
    # Gaussians, including migration of Adam state to the resized tensors.
    gaussians.optimizer.zero_grad(set_to_none=True)
    deform.optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        gaussians._scaling[:8].fill_(torch.log(torch.tensor(0.005, device=device)))
        gaussians._scaling[8:16].fill_(torch.log(torch.tensor(0.05, device=device)))
        gaussians.xy_gradient_accum.zero_()
        gaussians.denom.fill_(1.0)
        gaussians.xy_gradient_accum[:16].fill_(1.0)
    count_before_densify = gaussians.num_gaussians
    gaussians.densify_and_prune(
        max_grad=0.5,
        min_opacity=0.001,
        extent=2.0,
        max_screen_size=None,
        radii=rendered["radii"].detach(),
    )
    count_after_densify = gaussians.num_gaussians
    optimizer_state_shapes_ok = True
    for group in gaussians.optimizer.param_groups:
        parameter = group["params"][0]
        state = gaussians.optimizer.state.get(parameter)
        if state is not None:
            optimizer_state_shapes_ok &= state["exp_avg"].shape == parameter.shape
            optimizer_state_shapes_ok &= state["exp_avg_sq"].shape == parameter.shape

    tx_query_after = tx_position.expand(gaussians.num_gaussians, -1)
    d_xy_after, d_rotation_after, d_scaling_after, d_signal_after = deform.step(
        gaussians.get_xy.detach(), tx_query_after
    )
    rendered_after = render(
        camera,
        gaussians,
        pipe,
        torch.zeros(3, device=device),
        d_xy_after,
        d_rotation_after,
        d_scaling_after,
        d_signal_after,
    )
    prediction_after = torch.abs(
        rendered_after["render"][0] + 1j * rendered_after["render"][1]
    )
    loss_after = 0.8 * l1_loss(prediction_after, target) + 0.2 * (
        1.0 - ssim(prediction_after[None, None], target[None, None])
    )
    loss_after.backward()
    checks["densification_count"] = count_after_densify == count_before_densify + 16
    checks["densification_optimizer_state"] = optimizer_state_shapes_ok
    checks["post_densification_render"] = (
        torch.isfinite(rendered_after["render"]).all().item()
        and finite_nonzero(gaussians._xy)
        and finite_nonzero(gaussians._features_dc)
        and finite_nonzero(gaussians._opacity)
        and finite_nonzero(gaussians._scaling)
        and finite_nonzero(gaussians._rotation)
    )

    print(f"loss={loss.item():.9f}")
    print(f"l1={loss_l1.item():.9f} ssim={loss_ssim.item():.9f}")
    print(f"deform_parameters={deform_parameter_count}")
    print(f"gaussian_parameters={gaussians.gaussian_parameter_count}")
    print(
        f"densification_count={count_before_densify}->{count_after_densify} "
        f"post_loss={loss_after.item():.9f}"
    )
    print(f"visible_gaussians={int(rendered['visibility_filter'].sum().item())}")
    print(
        "render_stats min={:.7f} mean={:.7f} max={:.7f}".format(
            rendered["render"].min().item(),
            rendered["render"].mean().item(),
            rendered["render"].max().item(),
        )
    )
    print(
        "base_render_stats min={:.7f} mean={:.7f} max={:.7f}".format(
            base_rendered["render"].min().item(),
            base_rendered["render"].mean().item(),
            base_rendered["render"].max().item(),
        )
    )
    print(
        "override_render_stats min={:.7f} mean={:.7f} max={:.7f}".format(
            override_rendered["render"].min().item(),
            override_rendered["render"].mean().item(),
            override_rendered["render"].max().item(),
        )
    )
    print(
        "color_stats min={:.7f} mean={:.7f} max={:.7f}".format(
            debug_colors.min().item(),
            debug_colors.mean().item(),
            debug_colors.max().item(),
        )
    )
    print(
        "opacity_stats min={:.7f} mean={:.7f} max={:.7f}".format(
            gaussians.get_opacity.min().item(),
            gaussians.get_opacity.mean().item(),
            gaussians.get_opacity.max().item(),
        )
    )
    combined_scale = gaussians.get_scaling + d_scaling_after
    base_scale = gaussians.get_scaling
    base_covariance = _packed_pixel_covariance(
        base_scale, gaussians.get_rotation, camera.image_width, camera.image_height
    )
    direct_rasterizer = make_rasterizer()
    direct_means = torch.cat(
        [gaussians.get_xy.detach(), torch.zeros_like(gaussians.get_xy[:, :1])], dim=-1
    )
    direct_dummy = torch.zeros_like(direct_means)
    direct_colors = torch.ones((gaussians.num_gaussians, 3), device=device)
    direct_opacity = torch.full((gaussians.num_gaussians, 1), 0.1, device=device)
    direct_variable_image = direct_rasterizer(
        means3D=direct_means,
        means2D=direct_dummy,
        shs=None,
        colors_precomp=direct_colors,
        opacities=direct_opacity,
        scales=None,
        rotations=None,
        cov3D_precomp=base_covariance.detach(),
    )[0]
    direct_constant_cov = torch.zeros_like(base_covariance)
    direct_constant_cov[:, 0] = 36.0
    direct_constant_cov[:, 2] = 9.0
    direct_constant_image = direct_rasterizer(
        means3D=direct_means,
        means2D=direct_dummy,
        shs=None,
        colors_precomp=direct_colors,
        opacities=direct_opacity,
        scales=None,
        rotations=None,
        cov3D_precomp=direct_constant_cov,
    )[0]
    print(
        "base_scale_stats min={:.7f} mean={:.7f} max={:.7f}".format(
            base_scale.min().item(),
            base_scale.mean().item(),
            base_scale.max().item(),
        )
    )
    print(
        "base_cov_stats xx=({:.4f},{:.4f},{:.4f}) yy=({:.4f},{:.4f},{:.4f})".format(
            base_covariance[:, 0].min().item(),
            base_covariance[:, 0].mean().item(),
            base_covariance[:, 0].max().item(),
            base_covariance[:, 2].min().item(),
            base_covariance[:, 2].mean().item(),
            base_covariance[:, 2].max().item(),
        )
    )
    print(
        "direct_variable_max={:.7f} direct_constant_max={:.7f}".format(
            direct_variable_image.max().item(), direct_constant_image.max().item()
        )
    )
    print(
        "scale_stats min={:.7f} mean={:.7f} max={:.7f}".format(
            combined_scale.min().item(),
            combined_scale.mean().item(),
            combined_scale.max().item(),
        )
    )
    for label, parameter in (
        ("xy", gaussians._xy),
        ("feature", gaussians._features_dc),
        ("opacity", gaussians._opacity),
        ("scale", gaussians._scaling),
        ("rotation", gaussians._rotation),
        ("signal_head", deform.deform.gaussian_signal.weight),
        ("scale_head", deform.deform.gaussian_scaling.weight),
        ("rotation_head", deform.deform.gaussian_rotation.weight),
    ):
        grad_sum = None if parameter.grad is None else parameter.grad.abs().sum().item()
        print(f"grad_sum_{label}={grad_sum}")
    for name, passed in checks.items():
        print(f"{name}={passed}")
    if not all(checks.values()):
        raise SystemExit("strict WRF-2DGS model smoke test failed")


if __name__ == "__main__":
    main()

import os
import sys

import torch


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RASTERIZER_ROOT = os.path.join(
    PROJECT_ROOT, "submodules", "diff-gaussian-rasterization"
)
sys.path.insert(0, RASTERIZER_ROOT)

from diff_gaussian_rasterization import (  # noqa: E402
    GaussianRasterizationSettings,
    GaussianRasterizer,
)


def make_rasterizer():
    device = "cuda"
    identity = torch.eye(4, dtype=torch.float32, device=device)
    settings = GaussianRasterizationSettings(
        image_height=90,
        image_width=360,
        tanfovx=1.0,
        tanfovy=1.0,
        bg=torch.zeros(3, dtype=torch.float32, device=device),
        scale_modifier=1.0,
        viewmatrix=identity,
        projmatrix=identity,
        sh_degree=0,
        campos=torch.zeros(3, dtype=torch.float32, device=device),
        prefiltered=False,
        debug=False,
        antialiasing=False,
        preprojected_2d=True,
    )
    return GaussianRasterizer(settings)


def render_loss(means, covariance, colors, opacity, target):
    rasterizer = make_rasterizer()
    dummy_means = torch.zeros_like(means, requires_grad=True)
    image, radii, _ = rasterizer(
        means3D=means,
        means2D=dummy_means,
        shs=None,
        colors_precomp=colors,
        opacities=opacity,
        scales=None,
        rotations=None,
        cov3D_precomp=covariance,
    )
    return (image - target).square().sum(), image, radii, dummy_means


def finite_difference(tensor, flat_index, epsilon, closure):
    with torch.no_grad():
        original = tensor.flatten()[flat_index].item()
        tensor.flatten()[flat_index] = original + epsilon
        positive = closure().item()
        tensor.flatten()[flat_index] = original - epsilon
        negative = closure().item()
        tensor.flatten()[flat_index] = original
    return (positive - negative) / (2.0 * epsilon)


def main():
    torch.manual_seed(7)
    device = "cuda"
    means = torch.tensor(
        [[-0.35, -0.30, 0.0], [0.10, 0.20, 0.0], [0.45, -0.05, 0.0]],
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    covariance = torch.tensor(
        [
            [36.0, 2.0, 9.0, 0.0, 0.0, 0.0],
            [25.0, -1.5, 16.0, 0.0, 0.0, 0.0],
            [16.0, 0.5, 25.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    colors = torch.tensor(
        [[0.9, 0.2, 0.1], [0.1, 0.8, 0.3], [0.2, 0.3, 0.9]],
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    opacity = torch.full(
        (3, 1), 0.65, dtype=torch.float32, device=device, requires_grad=True
    )
    target = torch.rand((3, 90, 360), dtype=torch.float32, device=device) * 0.2

    loss, image, radii, dummy_means = render_loss(
        means, covariance, colors, opacity, target
    )
    loss.backward()
    analytical_mean = means.grad.flatten()[0].item()
    analytical_cov = covariance.grad.flatten()[0].item()

    means_for_fd = means.detach().clone()
    covariance_for_fd = covariance.detach().clone()
    colors_for_fd = colors.detach()
    opacity_for_fd = opacity.detach()

    def mean_closure():
        return render_loss(
            means_for_fd,
            covariance_for_fd,
            colors_for_fd,
            opacity_for_fd,
            target,
        )[0]

    mean_fd_values = {
        epsilon: finite_difference(means_for_fd, 0, epsilon, mean_closure)
        for epsilon in (1.0e-2, 5.0e-3, 2.0e-3, 1.0e-3)
    }
    cov_fd_values = {
        epsilon: finite_difference(covariance_for_fd, 0, epsilon, mean_closure)
        for epsilon in (1.0, 0.5, 0.2, 0.1, 0.05)
    }
    numerical_mean = mean_fd_values[5.0e-3]
    numerical_cov = cov_fd_values[0.05]

    _, image_repeat, _, _ = render_loss(
        means.detach(), covariance.detach(), colors.detach(), opacity.detach(), target
    )
    mean_relative_error = abs(analytical_mean - numerical_mean) / max(
        abs(numerical_mean), 1.0e-7
    )
    cov_relative_error = abs(analytical_cov - numerical_cov) / max(
        abs(numerical_cov), 1.0e-7
    )

    checks = {
        "image_finite": torch.isfinite(image).all().item(),
        "all_visible": (radii > 0).all().item(),
        "mean_grad_finite": torch.isfinite(means.grad).all().item(),
        "cov_grad_finite": torch.isfinite(covariance.grad).all().item(),
        "color_grad_nonzero": colors.grad.abs().sum().item() > 0.0,
        "opacity_grad_nonzero": opacity.grad.abs().sum().item() > 0.0,
        "dummy_grad_nonzero": dummy_means.grad.abs().sum().item() > 0.0,
        "z_grad_zero": means.grad[:, 2].abs().max().item() == 0.0,
        "cov_tail_grad_zero": covariance.grad[:, 3:].abs().max().item() == 0.0,
        "deterministic": torch.equal(image, image_repeat),
        "mean_fd": mean_relative_error < 0.08,
        "cov_fd": cov_relative_error < 0.08,
    }

    dense_count = 512
    dense_means = torch.cat(
        [
            torch.rand((dense_count, 2), device=device) * 2.0 - 1.0,
            torch.zeros((dense_count, 1), device=device),
        ],
        dim=-1,
    )
    dense_covariance = torch.zeros((dense_count, 6), device=device)
    dense_covariance[:, 0] = 36.0
    dense_covariance[:, 2] = 9.0
    dense_colors = torch.rand((dense_count, 3), device=device)
    dense_opacity = torch.full((dense_count, 1), 0.1, device=device)
    _, dense_image, dense_radii, _ = render_loss(
        dense_means, dense_covariance, dense_colors, dense_opacity, target
    )
    checks["dense_512_nonzero"] = dense_image.abs().max().item() > 0.0
    checks["dense_512_visible"] = (dense_radii > 0).all().item()
    print(f"loss={loss.item():.9f}")
    print(f"radii={radii.tolist()}")
    print(
        "mean_grad analytical={:.9e} numerical={:.9e} relerr={:.5f}".format(
            analytical_mean, numerical_mean, mean_relative_error
        )
    )
    print(
        "cov_grad analytical={:.9e} numerical={:.9e} relerr={:.5f}".format(
            analytical_cov, numerical_cov, cov_relative_error
        )
    )
    print(f"mean_fd_sweep={mean_fd_values}")
    print(f"cov_fd_sweep={cov_fd_values}")
    print(
        "dense_512_stats min={:.7f} mean={:.7f} max={:.7f}".format(
            dense_image.min().item(), dense_image.mean().item(), dense_image.max().item()
        )
    )
    for name, passed in checks.items():
        print(f"{name}={passed}")
    if not all(checks.values()):
        raise SystemExit("direct 2D CUDA smoke test failed")


if __name__ == "__main__":
    main()

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EffectivePrimitives:
    means3d: torch.Tensor
    scales: torch.Tensor
    rotations: torch.Tensor
    signal: torch.Tensor
    opacity: torch.Tensor
    d_xyz: torch.Tensor
    d_rotation: torch.Tensor
    d_scaling: torch.Tensor
    d_signal: torch.Tensor

    def renderer_override(self):
        return {
            "means3D": self.means3d,
            "scales": self.scales,
            "rotations": self.rotations,
            "shs": self.signal,
            "opacity": self.opacity,
        }


def compute_effective_primitives(gaussians, deform, tx_position):
    """Compute the tensors consumed by the CUDA renderer exactly once."""
    means = gaussians.get_xyz.detach()
    tx = tx_position.reshape(1, 3).to(device=means.device, dtype=means.dtype)
    time_input = tx.expand(means.shape[0], -1)
    with torch.no_grad():
        d_xyz, d_rotation, d_scaling, d_signal = deform.step(means, time_input)
        scales = gaussians.get_scaling.detach() + d_scaling
        rotations = gaussians.get_rotation.detach() + d_rotation
        signal = gaussians.get_features.detach() + d_signal.unsqueeze(-2)
        opacity = gaussians.get_opacity.detach()

    result = EffectivePrimitives(
        means3d=means,
        scales=scales,
        rotations=rotations,
        signal=signal,
        opacity=opacity,
        d_xyz=d_xyz,
        d_rotation=d_rotation,
        d_scaling=d_scaling,
        d_signal=d_signal,
    )
    _validate_contract(result)
    return result


def _validate_contract(effective):
    n = effective.means3d.shape[0]
    expected = {
        "means3d": (n, 3),
        "scales": (n, 3),
        "rotations": (n, 4),
        "signal": (n, 1, 3),
        "opacity": (n, 1),
    }
    for name, shape in expected.items():
        tensor = getattr(effective, name)
        if tuple(tensor.shape) != shape:
            raise AssertionError(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
        if not torch.isfinite(tensor).all():
            raise AssertionError(f"{name} contains non-finite values")
        if tensor.requires_grad:
            raise AssertionError(f"{name} unexpectedly requires gradients")


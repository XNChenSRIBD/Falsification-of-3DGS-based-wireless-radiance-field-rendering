import torch

from radial_warp.effective_parameter_hook import EffectivePrimitives


def make_effective(dtype=torch.float64):
    means = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 0.5, 4.0]], dtype=dtype)
    scales = torch.tensor([[0.3, 0.7, 1.1], [1.0, 0.4, 0.2]], dtype=dtype)
    rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.8, 0.2, 0.1, 0.3]], dtype=dtype)
    signal = torch.tensor([[[0.2, 0.4, 0.0]], [[0.1, -0.3, 0.0]]], dtype=dtype)
    opacity = torch.tensor([[0.7], [0.4]], dtype=dtype)
    zeros3 = torch.zeros_like(means)
    zeros4 = torch.zeros_like(rotations)
    return EffectivePrimitives(
        means3d=means,
        scales=scales,
        rotations=rotations,
        signal=signal,
        opacity=opacity,
        d_xyz=zeros3,
        d_rotation=zeros4,
        d_scaling=zeros3,
        d_signal=zeros3,
    )

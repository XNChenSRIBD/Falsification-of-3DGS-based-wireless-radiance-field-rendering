from dataclasses import replace
import math

import torch


class FixedRxRadialWarpAdapter:
    VALID_BRANCHES = {"original", "full", "center_only", "scale_only"}

    def __init__(self, rx_position, lambda_value):
        if lambda_value <= 0:
            raise ValueError("lambda_value must be positive")
        self.rx_position = torch.as_tensor(rx_position)
        self.lambda_value = float(lambda_value)

    def warp_effective_primitives(self, effective, branch="full"):
        if branch not in self.VALID_BRANCHES:
            raise ValueError(f"Unknown branch: {branch}")
        if branch == "original" or self.lambda_value == 1.0:
            return effective

        rx = self.rx_position.to(
            device=effective.means3d.device, dtype=effective.means3d.dtype
        ).reshape(1, 3)
        means = effective.means3d
        scales = effective.scales
        if branch in {"full", "center_only"}:
            means = rx + self.lambda_value * (means - rx)
        if branch in {"full", "scale_only"}:
            scales = self.lambda_value * scales

        warped = replace(effective, means3d=means, scales=scales)
        if not torch.equal(warped.rotations, effective.rotations):
            raise AssertionError("rotation changed during radial warp")
        if not torch.equal(warped.signal, effective.signal):
            raise AssertionError("signal changed during radial warp")
        if not torch.equal(warped.opacity, effective.opacity):
            raise AssertionError("opacity changed during radial warp")
        return warped


class MonotonicSinusoidalRadialWarpAdapter:
    def __init__(self, rx_position, amplitude, radial_extent):
        if abs(amplitude) >= 1.0 / math.pi:
            raise ValueError("abs(amplitude) must be smaller than 1/pi")
        if radial_extent <= 0:
            raise ValueError("radial_extent must be positive")
        self.rx_position = torch.as_tensor(rx_position)
        self.amplitude = float(amplitude)
        self.radial_extent = float(radial_extent)

    def warp_effective_primitives(self, effective):
        rx = self.rx_position.to(
            device=effective.means3d.device, dtype=effective.means3d.dtype
        ).reshape(1, 3)
        displacement = effective.means3d - rx
        distance = torch.linalg.vector_norm(displacement, dim=1, keepdim=True)
        extent = torch.as_tensor(
            self.radial_extent, device=distance.device, dtype=distance.dtype
        )
        warped_distance = distance + self.amplitude * extent * torch.sin(
            math.pi * distance / extent
        )
        limiting_ratio = 1.0 + self.amplitude * math.pi
        ratio = torch.where(
            distance > 1.0e-12,
            warped_distance / distance,
            torch.full_like(distance, limiting_ratio),
        )
        warped = replace(
            effective,
            means3d=rx + ratio * displacement,
            scales=ratio * effective.scales,
        )
        if not torch.equal(warped.rotations, effective.rotations):
            raise AssertionError("rotation changed during sinusoidal radial warp")
        if not torch.equal(warped.signal, effective.signal):
            raise AssertionError("signal changed during sinusoidal radial warp")
        if not torch.equal(warped.opacity, effective.opacity):
            raise AssertionError("opacity changed during sinusoidal radial warp")
        return warped

# Effective Primitive Contract

- Means: `pc.get_xyz`, shape `[42417, 3]`. The public renderer ignores `d_xyz`.
- Effective scales: `pc.get_scaling + d_scaling`, shape `[42417, 3]`. `pc.get_scaling` is exponent-activated, but the additive Tx offset makes the final tensor signed; CUDA squares it through `M^T M`.
- Effective rotations: `pc.get_rotation + d_rotation`, shape `[42417, 4]`. Layout is quaternion `(r,x,y,z)`; the CUDA code does not renormalize the effective sum.
- Effective signal: `pc.get_features + d_signal.unsqueeze(-2)`, shape `[42417, 1, 3]`. Three real SH-DC channels enter CUDA; evaluation forms `abs(channel_0 + j*channel_1)`.
- Opacity: sigmoid-activated `pc.get_opacity`, shape `[42417, 1]`.
- Fixed Rx renderer origin: `camera.camera_center = [-0.26165691018104553, 4.9931488037109375, -0.25999999046325684]` in Gaussian world coordinates.
- YAML `gateway1.position = [5.0, 0.26, 0]` is the world-to-camera translation, not the world-space center.
- Projection: `point3ToLonlatScreen` in `cuda_rasterizer/auxiliary.h`, longitude `atan2(x,z)`, latitude `asin(y/r)`.
- 2D covariance: CUDA `computeCov3D` followed by spherical Jacobian `computeCov2D`; low-pass diagonal `+0.3`.
- Culling: Euclidean camera radius `r <= 0.2` is rejected.
- Tile membership: 16x16 tiles and integer bounding rectangle from projected center and `ceil(3*sqrt(lambda_max(C)))`.
- Sorting depth: positive Euclidean camera radius `r`, packed into the low 32 bits of the tile key.
- Pipeline: `compute_cov3D_python=False`, `convert_SHs_python=False`, `antialiasing=False`.

Measured ranges for the first official test Tx:

```json
{
  "means3d": {
    "shape": [
      42417,
      3
    ],
    "dtype": "torch.float32",
    "min": -23.48137664794922,
    "mean": 1.4278358221054077,
    "max": 11.591544151306152
  },
  "scales": {
    "shape": [
      42417,
      3
    ],
    "dtype": "torch.float32",
    "min": -0.3358818590641022,
    "mean": 0.2860307991504669,
    "max": 7.611983299255371
  },
  "rotations": {
    "shape": [
      42417,
      4
    ],
    "dtype": "torch.float32",
    "min": -1.8818786144256592,
    "mean": 0.13554739952087402,
    "max": 4.431679725646973
  },
  "signal": {
    "shape": [
      42417,
      1,
      3
    ],
    "dtype": "torch.float32",
    "min": -4.078143119812012,
    "mean": -0.5872191190719604,
    "max": 3.2233903408050537
  },
  "opacity": {
    "shape": [
      42417,
      1
    ],
    "dtype": "torch.float32",
    "min": 0.0017806233372539282,
    "mean": 0.08096195012331009,
    "max": 0.999968409538269
  }
}
```

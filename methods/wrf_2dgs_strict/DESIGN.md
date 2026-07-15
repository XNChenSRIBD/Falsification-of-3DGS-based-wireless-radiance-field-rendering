# Strict WRF-2DGS

This branch is a dimensional conversion of WRF-GS+, not a new conditional
2D-Gaussian architecture. The only intended change is to place the Gaussian
field directly on the fixed receiver's angular canvas.

## Mechanical mapping

| WRF-GS+ | Strict WRF-2DGS |
|---|---|
| 3D center `(x,y,z)` | angular-canvas center `(x,y)` |
| 3D scale `(sx,sy,sz)` | 2D scale `(sx,sy)` |
| quaternion `(qw,qx,qy,qz)` | in-plane angle `theta` |
| camera projection and spherical Jacobian | removed |
| projected 2D covariance | covariance built directly from 2D scale and angle |
| camera-space depth | removed |
| tile/depth radix sort | removed from the direct 2D path |
| CUDA alpha compositing | retained |
| CUDA backward rasterization | retained and specialized for direct 2D inputs |

Each 2D Gaussian has nine learned bank parameters: two center coordinates,
three SH0 signal coefficients, one opacity, two scales, and one angle.

## Query network retained from WRF-GS+

- Raw Tx coordinates are queried without added normalization.
- Tx Fourier embedding uses six frequency bands.
- Gaussian-coordinate Fourier embedding uses ten frequency bands.
- The Tx position network is `39 -> 256 -> 90`.
- The query trunk has depth eight, width 256, and the same midpoint skip.
- Output heads are the dimensional counterparts of WRF-GS+: warp 2, rotation
  1, scale 2, signal 3, and phase 3.
- As in the public WRF-GS+ renderer, the predicted geometric warp is computed
  but not added to the Gaussian center. The head is retained and remains
  intentionally unused.
- The phase branch is retained exactly. Because WRF-GS+ immediately takes the
  magnitude of `signal * exp(j*phase)`, phase does not alter the returned
  signal correction.

The query network has exactly 564,581 learned parameters. Training aborts if
this count changes.

## Rasterization order

Depth order has no physical meaning after Gaussians are defined directly on a
single fixed angular canvas. The direct 2D CUDA path therefore does not call
CUB radix sort. It performs three deterministic operations:

1. count Gaussian overlaps for each image tile;
2. prefix the tile counts into ranges;
3. fill each tile's point list in stable Gaussian-index order.

The original 3D path and its tile/depth radix sort remain available and are
unchanged. Only the direct 2D branch uses the no-sort binning path.

## Training retained from WRF-GS+

- loss: `0.8 * L1 + 0.2 * (1 - SSIM)`;
- Adam groups and learning-rate schedules;
- WRF-GS+ random 3D initialization followed by one fixed-Rx spherical
  projection of centers and isotropic covariances into the 2D bank;
- clone, split, opacity reset, and prune densification;
- densification from iteration 500 to 15,000 at interval 100;
- densification threshold 0.0002 and scene extent 2;
- fixed receiver and moving raw Tx inputs;
- one randomly shuffled Tx spectrum per optimization step.

The comparison protocol uses 30,000 iterations, matching the existing GSRF
and WRF-GS+ NeRF2/RFID runs. WRF-GS+'s public default of 200,000 initial
Gaussians is preserved unless explicitly changed by a capacity experiment.

## Verification

The checked CUDA path passes:

- deterministic forward rendering;
- finite-difference checks for center and covariance gradients;
- nonzero gradients for center, SH0 signal, opacity, scale, and angle;
- nonzero gradients for signal, scale, and rotation query heads;
- clone/split/prune resizing with Adam-state migration;
- rendering and backward propagation after densification;
- checkpoint save, restore, evaluation, and full query-plus-render timing;
- a 200,000-Gaussian training forward/backward smoke test on an RTX A5000.

import torch

from radial_warp.projection_audit import camera_coordinates, project_lonlat_pixels


BLOCK_X = 16
BLOCK_Y = 16


def tile_rectangles(means3d, radii, viewmatrix, width, height):
    pixels = project_lonlat_pixels(means3d, viewmatrix, width, height)
    radii_f = radii.to(dtype=pixels.dtype)
    grid_x = (width + BLOCK_X - 1) // BLOCK_X
    grid_y = (height + BLOCK_Y - 1) // BLOCK_Y

    min_x = torch.trunc((pixels[:, 0] - radii_f) / BLOCK_X).to(torch.int64).clamp(0, grid_x)
    min_y = torch.trunc((pixels[:, 1] - radii_f) / BLOCK_Y).to(torch.int64).clamp(0, grid_y)
    max_x = torch.trunc((pixels[:, 0] + radii_f + BLOCK_X - 1) / BLOCK_X).to(torch.int64).clamp(0, grid_x)
    max_y = torch.trunc((pixels[:, 1] + radii_f + BLOCK_Y - 1) / BLOCK_Y).to(torch.int64).clamp(0, grid_y)
    return torch.stack((min_x, min_y, max_x, max_y), dim=1)


def radial_depth(means3d, viewmatrix):
    camera = camera_coordinates(means3d, viewmatrix)[:, :3]
    return torch.sqrt(torch.sum(camera * camera, dim=1))


def compare_masks_and_tiles(original_means, original_radii, warped_means, warped_radii, viewmatrix, width, height):
    active_original = original_radii > 0
    active_warped = warped_radii > 0
    active_mismatch = torch.count_nonzero(active_original != active_warped).item()

    original_rect = tile_rectangles(original_means, original_radii, viewmatrix, width, height)
    warped_rect = tile_rectangles(warped_means, warped_radii, viewmatrix, width, height)
    rect_changed = torch.any(original_rect != warped_rect, dim=1)
    jointly_active = active_original & active_warped
    tile_mismatch = torch.count_nonzero((rect_changed & jointly_active) | (active_original != active_warped)).item()

    return {
        "active_mask_mismatch": int(active_mismatch),
        "tile_membership_mismatch": int(tile_mismatch),
        "original_active": int(active_original.sum().item()),
        "warped_active": int(active_warped.sum().item()),
        "radii_mismatch": int(torch.count_nonzero(original_radii != warped_radii).item()),
    }


def compare_sort_order(original_means, warped_means, viewmatrix):
    """Compare the global radial ordering used inside every tile.

    Centers are Tx-independent in the public WRF-GS+ renderer, so this expensive
    ordering check is needed once per radial factor rather than once per Tx.
    """

    original_depth = radial_depth(original_means, viewmatrix)
    warped_depth = radial_depth(warped_means, viewmatrix)
    original_order = torch.argsort(original_depth, stable=True)
    warped_order = torch.argsort(warped_depth, stable=True)
    return int(torch.count_nonzero(original_order != warped_order).item())


def compare_tile_sort_order(
    original_means,
    original_radii,
    warped_means,
    warped_radii,
    viewmatrix,
    width,
    height,
):
    """Reproduce the renderer's per-tile radial ordering with primitive IDs."""
    active_original = original_radii > 0
    active_warped = warped_radii > 0
    original_rect = tile_rectangles(original_means, original_radii, viewmatrix, width, height)
    warped_rect = tile_rectangles(warped_means, warped_radii, viewmatrix, width, height)
    original_depth = radial_depth(original_means, viewmatrix)
    warped_depth = radial_depth(warped_means, viewmatrix)
    grid_x = (width + BLOCK_X - 1) // BLOCK_X
    grid_y = (height + BLOCK_Y - 1) // BLOCK_Y
    mismatch = 0

    for tile_y in range(grid_y):
        for tile_x in range(grid_x):
            original_members = active_original & (
                (original_rect[:, 0] <= tile_x)
                & (tile_x < original_rect[:, 2])
                & (original_rect[:, 1] <= tile_y)
                & (tile_y < original_rect[:, 3])
            )
            warped_members = active_warped & (
                (warped_rect[:, 0] <= tile_x)
                & (tile_x < warped_rect[:, 2])
                & (warped_rect[:, 1] <= tile_y)
                & (tile_y < warped_rect[:, 3])
            )
            original_ids = torch.nonzero(original_members, as_tuple=False).flatten()
            warped_ids = torch.nonzero(warped_members, as_tuple=False).flatten()
            original_sequence = original_ids[torch.argsort(original_depth[original_ids], stable=True)]
            warped_sequence = warped_ids[torch.argsort(warped_depth[warped_ids], stable=True)]
            common = min(original_sequence.numel(), warped_sequence.numel())
            mismatch += abs(original_sequence.numel() - warped_sequence.numel())
            if common:
                mismatch += torch.count_nonzero(original_sequence[:common] != warped_sequence[:common]).item()
    return int(mismatch)


def compare_preprocess(original_means, original_radii, warped_means, warped_radii, viewmatrix, width, height):
    result = compare_masks_and_tiles(
        original_means,
        original_radii,
        warped_means,
        warped_radii,
        viewmatrix,
        width,
        height,
    )
    result["sort_order_mismatch"] = compare_tile_sort_order(
        original_means,
        original_radii,
        warped_means,
        warped_radii,
        viewmatrix,
        width,
        height,
    )
    return result

"""Cross-platform pure-NumPy fallbacks for ForestParams C++ extensions.

These functions mirror the exact mathematical definitions of the Linux pybind11
modules in ``mcp_llm_web/backend/tools/lib/`` (``canopy_gaps``, ``top_rugosity``,
``rumple_index``, ``gini_voxel_module``, ``lai_calculator``, ``filling_grid``)
so that all ForestParams MCP tools run natively on Windows without C++ builds.
"""

from __future__ import annotations

import math
import numpy as np


def _unique_rows_first_index(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique rows of an int64 2D array and their first-occurrence indices."""
    uniq, idx = np.unique(keys, axis=0, return_index=True)
    return uniq, idx


def fraction_canopy_gaps(
    x_array: np.ndarray,
    y_array: np.ndarray,
    treeid_array: np.ndarray,
    thin_size: float = 0.05,
    cell_size: float = 0.2,
) -> float:
    if thin_size <= 0.0:
        thin_size = 0.05
    if cell_size <= 0.0:
        cell_size = 0.2

    x = np.asarray(x_array, dtype=np.float64)
    y = np.asarray(y_array, dtype=np.float64)
    tid = np.asarray(treeid_array)
    if x.size == 0:
        return float("nan")

    mask = tid != 0
    if not np.any(mask):
        return float("nan")

    xm = x[mask]
    ym = y[mask]

    # Step 1: 2D thinning
    thin_keys = np.column_stack((np.floor(xm / thin_size), np.floor(ym / thin_size))).astype(np.int64)
    _, keep_idx = _unique_rows_first_index(thin_keys)
    xk = xm[keep_idx]
    yk = ym[keep_idx]

    eps = 1e-6
    min_x = float(np.min(xk)) - eps
    max_x = float(np.max(xk)) + eps
    min_y = float(np.min(yk)) - eps
    max_y = float(np.max(yk)) + eps
    width = max_x - min_x
    height = max_y - min_y

    if width < cell_size * 0.1 or height < cell_size * 0.1:
        return 0.0

    nx = max(1, int(math.ceil(width / cell_size)))
    ny = max(1, int(math.ceil(height / cell_size)))
    if nx > 1_000_000 or ny > 1_000_000:
        return float("nan")

    gx = np.floor((xk - min_x) / cell_size).astype(np.int64)
    gy = np.floor((yk - min_y) / cell_size).astype(np.int64)
    valid = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    if not np.any(valid):
        return 1.0

    cell_ids = gx[valid] * ny + gy[valid]
    occupied_cells = int(np.unique(cell_ids).size)
    total_cells = nx * ny
    occupied_cells = min(occupied_cells, total_cells)
    gap_fraction = 1.0 - occupied_cells / float(total_cells)
    return float(np.clip(gap_fraction, 0.0, 1.0))


def compute_top_rugosity(
    x_array: np.ndarray,
    y_array: np.ndarray,
    z_array: np.ndarray,
    treeid_array: np.ndarray,
    cell_size: float = 1.0,
) -> tuple[float]:
    if cell_size <= 0.0:
        cell_size = 1.0
    x = np.asarray(x_array, dtype=np.float64)
    y = np.asarray(y_array, dtype=np.float64)
    z = np.asarray(z_array, dtype=np.float64)
    tid = np.asarray(treeid_array)
    if x.size == 0:
        return (float("nan"),)

    mask = tid != 0
    if not np.any(mask):
        return (float("nan"),)

    cx = np.floor(x[mask] / cell_size).astype(np.int64)
    cy = np.floor(y[mask] / cell_size).astype(np.int64)
    zm = z[mask]

    # Shift to non-negative indices and sort by (cx, cy, z)
    cx -= cx.min()
    cy -= cy.min()
    stride = int(cy.max()) + 1
    cell_key = cx * stride + cy
    order = np.lexsort((zm, cell_key))
    sorted_keys = cell_key[order]
    sorted_z = zm[order]

    _, start_idx, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    p95_offsets = (0.95 * (counts - 1)).astype(np.int64)
    quantiles = sorted_z[start_idx + p95_offsets]
    if quantiles.size == 0:
        return (float("nan"),)

    return (float(np.std(quantiles, ddof=0)),)


def compute_rumple_index(
    x_array: np.ndarray,
    y_array: np.ndarray,
    z_array: np.ndarray,
    treeid_array: np.ndarray,
    surface_grid_size: float = 1.0,
) -> tuple[float, float, float]:
    if surface_grid_size <= 0.0:
        surface_grid_size = 1.0
    x = np.asarray(x_array, dtype=np.float64)
    y = np.asarray(y_array, dtype=np.float64)
    z = np.asarray(z_array, dtype=np.float64)
    tid = np.asarray(treeid_array)
    if x.size == 0:
        return (float("nan"), float("nan"), float("nan"))

    mask = tid != 0
    if not np.any(mask):
        return (float("nan"), float("nan"), float("nan"))

    cx = np.floor(x[mask] / surface_grid_size).astype(np.int64)
    cy = np.floor(y[mask] / surface_grid_size).astype(np.int64)
    zm = z[mask]

    cx -= cx.min()
    cy -= cy.min()
    nx = int(cx.max()) + 1
    ny = int(cy.max()) + 1
    if nx < 2 or ny < 2:
        return (float("nan"), float("nan"), float("nan"))

    grid = np.full((nx, ny), -np.inf, dtype=np.float64)
    np.maximum.at(grid, (cx, cy), zm)

    h00 = grid[:-1, :-1]
    h10 = grid[1:, :-1]
    h01 = grid[:-1, 1:]
    h11 = grid[1:, 1:]
    valid = np.isfinite(h00) & np.isfinite(h10) & np.isfinite(h01) & np.isfinite(h11)
    valid_cells = int(np.count_nonzero(valid))
    if valid_cells == 0:
        return (float("nan"), float("nan"), float("nan"))

    s = float(surface_grid_size)
    dz_ab = h10[valid] - h00[valid]
    dz_ac = h01[valid] - h00[valid]
    # Triangle 1: AB=(s, 0, dz_ab), AC=(0, s, dz_ac) -> cross = (-s*dz_ab, -s*dz_ac, s^2)
    area1 = 0.5 * s * np.sqrt(dz_ab * dz_ab + dz_ac * dz_ac + s * s)

    dz_bd = h11[valid] - h10[valid]
    dz_bc = h01[valid] - h10[valid]
    # Triangle 2: BD=(0, s, dz_bd), BC=(-s, s, dz_bc) -> cross = (s*(dz_bc-dz_bd), -s*dz_bd, s^2)
    nx2 = s * (dz_bc - dz_bd)
    ny2 = -s * dz_bd
    nz2 = s * s
    area2 = 0.5 * np.sqrt(nx2 * nx2 + ny2 * ny2 + nz2 * nz2)

    total_surface_area = float(np.sum(area1 + area2))
    projection_area = float(valid_cells * s * s)
    rumple = total_surface_area / projection_area
    return (rumple, total_surface_area, projection_area)


def gini_voxelized(
    x_array: np.ndarray,
    y_array: np.ndarray,
    z_array: np.ndarray,
    treeid_array: np.ndarray,
    voxel_size: float = 0.05,
) -> float:
    if voxel_size <= 0.0:
        voxel_size = 0.05
    x = np.asarray(x_array, dtype=np.float64)
    y = np.asarray(y_array, dtype=np.float64)
    z = np.asarray(z_array, dtype=np.float64)
    tid = np.asarray(treeid_array)
    if x.size == 0:
        return float("nan")

    mask = tid != 0
    if not np.any(mask):
        return float("nan")

    vx = np.floor(x[mask] / voxel_size).astype(np.int64)
    vy = np.floor(y[mask] / voxel_size).astype(np.int64)
    vz = np.floor(z[mask] / voxel_size).astype(np.int64)
    zm = z[mask]

    keys = np.column_stack((vx, vy, vz))
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=zm)
    vals = np.sort(sums / counts.astype(np.float64))
    n = vals.size
    if n == 0:
        return float("nan")
    total = float(np.sum(vals))
    if total == 0.0:
        return 0.0

    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * vals)) / (n * total) - (n + 1.0) / n)
    if -1e-14 < gini < 0.0:
        gini = 0.0
    return gini


def compute_lai_profile(
    x_array: np.ndarray,
    y_array: np.ndarray,
    z_array: np.ndarray,
    treeid_array: np.ndarray,
    voxel_size: float = 0.05,
    z_layer_height: float = 1.0,
    k_coefficient: float = 0.5,
    min_z: float = 0.0,
    max_z: float = 100.0,
) -> list[float]:
    if voxel_size <= 0.0:
        voxel_size = 0.05
    x = np.asarray(x_array, dtype=np.float64)
    y = np.asarray(y_array, dtype=np.float64)
    z = np.asarray(z_array, dtype=np.float64)
    tid = np.asarray(treeid_array)
    if x.size == 0:
        return []

    mask = (tid > 0) & (z >= min_z) & (z <= max_z)
    if not np.any(mask):
        return [0.0] * max(1, int(math.ceil(max_z / z_layer_height)))

    xm = x[mask]
    ym = y[mask]
    zm = z[mask]
    vx = np.floor(xm / voxel_size).astype(np.int64)
    vy = np.floor(ym / voxel_size).astype(np.int64)
    vz = np.floor(zm / voxel_size).astype(np.int64)

    uniq_voxels = np.unique(np.column_stack((vx, vy, vz)), axis=0)
    vz_min = max(0, int(uniq_voxels[:, 2].min()) - 1)
    vz_max = int(uniq_voxels[:, 2].max()) + 1

    z_actual_min = float(np.min(zm))
    z_actual_max = float(np.max(zm))
    n_layers = max(1, int(math.ceil((z_actual_max - z_actual_min) / z_layer_height)))

    # Group occupied voxels by (vx, vy) column
    col_keys = uniq_voxels[:, :2]
    _, col_inv = np.unique(col_keys, axis=0, return_inverse=True)
    n_cols = int(col_inv.max()) + 1
    occ_vz = uniq_voxels[:, 2]

    lai_profile = np.zeros(n_layers, dtype=np.float64)
    for layer in range(n_layers):
        layer_z_min = z_actual_min + layer * z_layer_height
        layer_z_max = layer_z_min + z_layer_height
        layer_vz_min = max(vz_min, int(math.floor(layer_z_min / voxel_size)))
        layer_vz_max = min(vz_max, int(math.ceil(layer_z_max / voxel_size)))
        total_slices = layer_vz_max - layer_vz_min
        if total_slices <= 0:
            continue

        in_layer = (occ_vz >= layer_vz_min) & (occ_vz < layer_vz_max)
        if not np.any(in_layer):
            continue
        col_occ = np.bincount(col_inv[in_layer], minlength=n_cols)
        gap_frac = 1.0 - col_occ.astype(np.float64) / float(total_slices)
        valid_cols = (gap_frac > 0.01) & (gap_frac < 0.99)
        if np.any(valid_cols):
            lai_vals = -np.log(gap_frac[valid_cols]) / (k_coefficient * z_layer_height)
            lai_profile[layer] = float(np.mean(lai_vals))

    return lai_profile.tolist()


def compute_filling_image(
    xyz: np.ndarray,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    min_z: float,
    max_z: float,
    voxel_size: float = 0.1,
    agg_xy: float = 0.5,
) -> np.ndarray:
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise RuntimeError("xyz 必须是 shape=(N,3) 的二维 float64 数组。")
    if voxel_size <= 0.0:
        raise RuntimeError("voxel_size 必须 > 0。")
    if agg_xy <= 0.0:
        raise RuntimeError("agg_xy 必须 > 0。")
    if len(pts) == 0:
        raise RuntimeError("xyz 为空，没有点。")

    nx = max(1, int(math.ceil((max_x - min_x) / voxel_size)))
    ny = max(1, int(math.ceil((max_y - min_y) / voxel_size)))
    nz = max(1, int(math.ceil((max_z - min_z) / voxel_size)))

    step_ratio = agg_xy / voxel_size
    if abs(step_ratio - round(step_ratio)) > 1e-9:
        raise RuntimeError("agg_xy / voxel_size 必须是整数，否则无法整齐划分。")
    step_xy = max(1, int(round(step_ratio)))

    ix = np.clip(np.floor((pts[:, 0] - min_x) / voxel_size).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((pts[:, 1] - min_y) / voxel_size).astype(np.int64), 0, ny - 1)
    iz = np.clip(np.floor((pts[:, 2] - min_z) / voxel_size).astype(np.int64), 0, nz - 1)

    uniq_vox = np.unique(np.column_stack((ix, iy, iz)), axis=0)
    agg_nx = (nx + step_xy - 1) // step_xy
    agg_ny = (ny + step_xy - 1) // step_xy

    bx = uniq_vox[:, 0] // step_xy
    by = uniq_vox[:, 1] // step_xy
    occ_counts = np.zeros((agg_ny, agg_nx), dtype=np.int64)
    np.add.at(occ_counts, (by, bx), 1)

    x_blocks = np.minimum(np.arange(1, agg_nx + 1) * step_xy, nx) - np.arange(agg_nx) * step_xy
    y_blocks = np.minimum(np.arange(1, agg_ny + 1) * step_xy, ny) - np.arange(agg_ny) * step_xy
    total_counts = np.outer(y_blocks, x_blocks).astype(np.float64) * float(nz)

    filling = np.zeros((agg_ny, agg_nx), dtype=np.float64)
    valid = total_counts > 0
    filling[valid] = occ_counts[valid].astype(np.float64) / total_counts[valid]
    return filling

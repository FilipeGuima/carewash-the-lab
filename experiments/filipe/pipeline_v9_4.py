"""pipeline_v9_4.py -- Smooth depth-map side/front/rear walls.

V9.4 key changes vs V9.3:
  - Side walls: ONLY from mirror X position to rear (excludes hood/fenders).
  - Side walls go FULL HEIGHT (z_floor to z_top) - no separate footprint wall.
  - Mirror position used as anchor - mirrors are on doors, not hood.
  - Builds Y depth-map for sides, X depth-map for front/rear from scan data.
  - Uses EDT to fill sparse cells, then heavy 2D Gaussian smoothing.
  - Mirror columns use body_wall_y (door panel, not mirror protrusion).
  - Floor cap generated separately (no perimeter walls needed).
  - Dense uniform point grids for consistent Poisson reconstruction.

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v9_4.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import open3d as o3d
from scipy.interpolate import interp1d
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.spatial import ConvexHull

# ── Path setup ─────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

os.chdir(_HERE)

# ── Import shared functions from V9.2 ─────────────────────────────────────
from pipeline_v9_2 import (
    _percentile_feature_zones,
    _adaptive_thin_cloud,
    _detect_roof_gap,
    _generate_roof_patch,
    _generate_curved_bumper_patch,
    _detect_wheel_arch_z_pcd,
    _remove_side_points_below_curtain,
    _smooth_preserve_features,
    _remove_mirror_floaters,
    _count_boundary_edges,
    _save_diagnostic,
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
CONFIG = dict(
    # Input
    PCD_DIR="pcd-raw",
    PICK=0,

    # Roof gap detection
    ROOF_Z_FRACTION=0.12,
    ROOF_COVERAGE_THRESHOLD=0.40,
    ROOF_GRID_RES=0.05,

    # Roof patch
    ROOF_SPIKE_TRIM_PCT=99.0,
    ROOF_FILL_PCT=97.0,
    ROOF_PATCH_GRID_RES=0.02,

    # Adaptive cloud thinning
    BODY_VOXEL=0.030,
    FEATURE_VOXEL=0.005,
    BUMPER_VOXEL=0.015,
    TRANSITION_VOXEL=0.015,
    TRANSITION_WIDTH=0.15,

    # Bumper depth-map patch
    BUMPER_PATCH_GRID_RES=0.015,
    BUMPER_DEPTH_INSET=0.005,

    # Mirror detection
    MIRROR_STRIP_WIDTH=0.20,          # 20cm strip at each Y extreme
    MIRROR_X_BIN_SIZE=0.03,           # 3cm bins along car length
    MIRROR_PROTRUSION_THRESH=0.10,    # 10cm to count as mirror
    MIRROR_FRONT_X_PCT=45.0,          # only search mirrors in front 45% of X

    # Smooth wall generation (sides, front, rear)
    GAP_FILL_Z_RES=0.03,              # 3cm Z resolution for walls (faster)
    GAP_FILL_X_RES=0.03,              # 3cm X resolution for side walls (faster)
    WALL_SMOOTH_SIGMA=5.0,            # Gaussian smooth (grid cells)
    WALL_OFFSET=0.015,                # 15mm outward nudge (was 3mm)
    WALL_THICKNESS=0.03,              # 3cm wall thickness (generates inner+outer surfaces)

    # Front/rear wall
    FRONT_REAR_STRIP_WIDTH=0.15,      # 15cm strip at front/rear
    FRONT_REAR_Y_BIN_SIZE=0.03,       # 3cm Y resolution for front/rear (faster)

    # Meshing
    POISSON_DEPTH=8,
    POISSON_SCALE=1.3,
    POISSON_DENSITY_Q=0.001,
    NORMAL_RADIUS=0.05,
    NORMAL_MAX_NN=30,

    # Heavy smooth + feature preservation
    SMOOTH_ITERS=15,
    SMOOTH_LAMBDA=0.5,
    SMOOTH_MU=-0.53,
    DISPLACEMENT_THRESHOLD=0.008,
    FEATURE_BLEND_WIDTH=0.004,

    # Dynamic feature zones
    MIRROR_Y_PCT_LO=12.0,
    MIRROR_Y_PCT_HI=88.0,
    MIRROR_FLOATER_MAX_DIST=0.15,
    FRONT_REAR_X_PCT=8.0,

    # Z-Curtain (PCD-space)
    Z_FLOOR=0.0,
    CURTAIN_Z_PERCENTILE=10,
    WALL_SPACING=0.02,
    WALL_CONTOUR_RES=0.02,
    WALL_HULL_ALPHA=0.3,
    WALL_HULL_INSET=0.03,
    ARCH_MARGIN=0.10,
    CURTAIN_Z_MIN=0.70,               # minimum curtain Z fallback

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v9.4",
)


# ── V9.4: Mirror detection with body wall extraction ───────────────────────

def _detect_mirrors_and_body_wall(
    pts: np.ndarray,
    zones: dict,
    curtain_z: float,
    strip_width: float = 0.20,
    x_bin_size: float = 0.03,
    protrusion_thresh: float = 0.10,
    mirror_front_x_pct: float = 45.0,
) -> dict:
    """Detect mirror protrusions and find the body wall Y at each X bin.

    Returns dict with 'left'/'right' sub-dicts containing:
      - body_wall_y: Y coordinate of door panel at each X bin
      - mirror_mask: which X bins have mirrors protruding
      - x_centers, x_edges: X grid coordinates
    """
    results = {}

    x_all_lo = np.percentile(pts[:, 0], 2)
    x_all_hi = np.percentile(pts[:, 0], 98)
    mirror_x_cutoff = x_all_lo + (x_all_hi - x_all_lo) * (mirror_front_x_pct / 100.0)
    print(f"    Mirror X cutoff: {mirror_x_cutoff:.3f}m  "
          f"(front {mirror_front_x_pct:.0f}% of [{x_all_lo:.3f}, {x_all_hi:.3f}])")

    for side, is_left in [("left", True), ("right", False)]:
        y_boundary = zones["mirror_y_lo"] if is_left else zones["mirror_y_hi"]

        if is_left:
            strip_mask = (
                (pts[:, 1] >= y_boundary - strip_width)
                & (pts[:, 1] <= y_boundary + strip_width * 0.5)
            )
        else:
            strip_mask = (
                (pts[:, 1] >= y_boundary - strip_width * 0.5)
                & (pts[:, 1] <= y_boundary + strip_width)
            )

        above_mask = pts[:, 2] >= curtain_z
        side_pts = pts[strip_mask & above_mask]

        if len(side_pts) < 50:
            results[side] = None
            print(f"    Mirror detect {side}: too few points ({len(side_pts)})")
            continue

        x_lo = np.percentile(side_pts[:, 0], 2)
        x_hi = np.percentile(side_pts[:, 0], 98)
        n_bins = max(5, int((x_hi - x_lo) / x_bin_size))
        x_edges = np.linspace(x_lo, x_hi, n_bins + 1)
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2

        body_wall_y = np.full(n_bins, np.nan)
        protrusion = np.full(n_bins, 0.0)

        for i in range(n_bins):
            bin_mask = (side_pts[:, 0] >= x_edges[i]) & (side_pts[:, 0] < x_edges[i + 1])
            bin_pts = side_pts[bin_mask]
            if len(bin_pts) < 3:
                continue
            y_vals = bin_pts[:, 1]
            if is_left:
                body_wall_y[i] = np.percentile(y_vals, 80)
                extreme_y = np.percentile(y_vals, 5)
                protrusion[i] = body_wall_y[i] - extreme_y
            else:
                body_wall_y[i] = np.percentile(y_vals, 20)
                extreme_y = np.percentile(y_vals, 95)
                protrusion[i] = extreme_y - body_wall_y[i]

        # Only front portion can have mirrors
        front_mask = x_centers < mirror_x_cutoff
        mirror_mask = (protrusion > protrusion_thresh) & front_mask

        # Interpolate body_wall_y for mirror bins from non-mirror neighbors
        non_mirror_valid = ~mirror_mask & ~np.isnan(body_wall_y)
        if non_mirror_valid.sum() >= 2 and mirror_mask.sum() > 0:
            f = interp1d(
                x_centers[non_mirror_valid], body_wall_y[non_mirror_valid],
                kind="linear", bounds_error=False,
                fill_value=(body_wall_y[non_mirror_valid][0],
                            body_wall_y[non_mirror_valid][-1]),
            )
            body_wall_y[mirror_mask] = f(x_centers[mirror_mask])

        # Fill remaining NaN bins
        valid = ~np.isnan(body_wall_y)
        if valid.sum() >= 2:
            nans = np.isnan(body_wall_y)
            if nans.any():
                f = interp1d(
                    x_centers[valid], body_wall_y[valid],
                    kind="linear", bounds_error=False,
                    fill_value=(body_wall_y[valid][0], body_wall_y[valid][-1]),
                )
                body_wall_y[nans] = f(x_centers[nans])

        n_m = int(mirror_mask.sum())
        print(f"    Mirror detect {side}: {n_m} mirror bins / {n_bins} total")
        if n_m > 0:
            mi = np.where(mirror_mask)[0]
            print(f"      Mirror X range: [{x_centers[mi[0]]:.3f}, {x_centers[mi[-1]]:.3f}]  "
                  f"max protrusion: {protrusion[mirror_mask].max()*100:.1f}cm")

        results[side] = dict(
            body_wall_y=body_wall_y,
            mirror_mask=mirror_mask,
            x_centers=x_centers,
            x_edges=x_edges,
            protrusion=protrusion,
            y_boundary=y_boundary,
        )

    return results


# ── V9.4: Corner-based gap detection ───────────────────────────────────────

def _find_gaps_along_axis(
    pts: np.ndarray,
    axis_vals: np.ndarray,
    axis_edges: np.ndarray,
    z_floor: float,
    z_top: float,
    z_res: float,
    min_gap_size: float,
) -> list[tuple[int, float, float]]:
    """Find gaps in point coverage along a primary axis at each Z level.

    Returns list of (axis_bin_idx, z_lo, z_hi) where gaps exist.
    """
    n_axis = len(axis_edges) - 1
    z_edges = np.arange(z_floor, z_top + z_res, z_res)
    n_z = len(z_edges) - 1

    # Build occupancy grid
    ai = np.clip(np.searchsorted(axis_edges, axis_vals, side="right") - 1, 0, n_axis - 1)
    zi = np.clip(np.searchsorted(z_edges, pts[:, 2], side="right") - 1, 0, n_z - 1)

    occupied = np.zeros((n_axis, n_z), dtype=bool)
    for i in range(len(pts)):
        occupied[ai[i], zi[i]] = True

    # Find gaps: cells that are empty but have neighbors above/below that are occupied
    gaps = []
    for a in range(n_axis):
        in_gap = False
        gap_z_start = None
        for z in range(n_z):
            if not occupied[a, z]:
                # Check if there's coverage above and below this region
                has_above = occupied[a, z+1:].any() if z < n_z - 1 else False
                has_below = occupied[a, :z].any() if z > 0 else False
                if has_above or has_below:
                    if not in_gap:
                        in_gap = True
                        gap_z_start = z_edges[z]
            else:
                if in_gap:
                    gap_z_end = z_edges[z]
                    if gap_z_end - gap_z_start >= min_gap_size:
                        gaps.append((a, gap_z_start, gap_z_end))
                    in_gap = False
        if in_gap:
            gap_z_end = z_edges[-1]
            if gap_z_end - gap_z_start >= min_gap_size:
                gaps.append((a, gap_z_start, gap_z_end))

    return gaps


def _generate_smooth_side_walls(
    pts: np.ndarray,
    mirror_info: dict,
    zones: dict,
    curtain_z: float,
    z_floor: float = 0.0,
    z_res: float = 0.015,
    x_res: float = 0.015,
    smooth_sigma: float = 8.0,
    wall_offset: float = 0.003,
    wall_thickness: float = 0.0,
) -> o3d.geometry.PointCloud:
    """Generate smooth side wall surfaces from scan data.

    Creates a complete, smooth Y depth-map for each side:
    1. Use mirror position to determine X range (mirrors are on doors, not hood/fenders)
    2. Generate wall from mirror X position to rear of car only
    3. Wall covers FULL HEIGHT (z_floor to z_top) - no separate footprint wall needed
    4. Sample actual Y values from scan at each (X, Z) cell
    5. Fill empty cells using EDT from neighbors
    6. Apply heavy 2D Gaussian smoothing for a smooth surface
    7. Blank out mirror columns and fill from body wall Y

    This ensures walls only cover door panels (where mirrors attach),
    not the hood/fender area in front.
    """
    z_top = zones.get("roof_fill_z", 1.8)
    all_pts_list = []
    all_nrm_list = []

    # Get rear X boundary
    x_rear = float(np.percentile(pts[:, 0], 97))

    for side, is_left in [("left", True), ("right", False)]:
        info = mirror_info.get(side)
        y_boundary = zones["mirror_y_lo"] if is_left else zones["mirror_y_hi"]

        # REQUIRE mirror detection - wall only makes sense where mirrors are
        if info is None or not info["mirror_mask"].any():
            print(f"    Side wall {side}: no mirror detected, skipping")
            continue

        mirror_mask = info["mirror_mask"]
        mi = np.where(mirror_mask)[0]
        x_centers = info["x_centers"]
        mirror_x_lo = x_centers[mi[0]]
        mirror_x_hi = x_centers[mi[-1]]

        body_wall_y_interp = interp1d(
            x_centers, info["body_wall_y"],
            kind="linear", bounds_error=False,
            fill_value=(info["body_wall_y"][0], info["body_wall_y"][-1]),
        )

        # X range: from mirror position to rear (doors are behind mirrors, not in front)
        # Add small margin before mirror for smooth transition
        x_lo = mirror_x_lo - 0.15  # 15cm before mirror start
        x_hi = x_rear

        print(f"    Side wall {side}: mirror at X=[{mirror_x_lo:.2f},{mirror_x_hi:.2f}], "
              f"wall X=[{x_lo:.2f},{x_hi:.2f}], Z=[{z_floor:.2f},{z_top:.2f}]")

        # Sample side points (strip near boundary) - use curtain_z for sampling but wall goes full height
        strip_width = 0.20
        if is_left:
            strip_mask = (pts[:, 1] >= y_boundary - strip_width * 0.3) & (pts[:, 1] <= y_boundary + strip_width)
        else:
            strip_mask = (pts[:, 1] >= y_boundary - strip_width) & (pts[:, 1] <= y_boundary + strip_width * 0.3)

        # Sample from curtain_z up (above wheels) to get good Y values
        z_mask = (pts[:, 2] >= curtain_z) & (pts[:, 2] <= z_top)
        x_mask = (pts[:, 0] >= x_lo) & (pts[:, 0] <= x_hi)
        side_pts = pts[strip_mask & z_mask & x_mask]

        if len(side_pts) < 100:
            print(f"    Side wall {side}: too few points ({len(side_pts)})")
            continue

        # Calculate Z_top per X column from scan data (adaptive height)
        n_x = max(10, int((x_hi - x_lo) / x_res))
        x_edges = np.linspace(x_lo, x_hi, n_x + 1)
        z_top_per_x = np.full(n_x, np.nan)  # start with NaN, fill later

        for ix in range(n_x):
            col_mask = (side_pts[:, 0] >= x_edges[ix]) & (side_pts[:, 0] < x_edges[ix + 1])
            col_pts = side_pts[col_mask]
            if len(col_pts) >= 3:
                z_top_per_x[ix] = np.percentile(col_pts[:, 2], 95)

        # For columns with no data, search up to 2 bins left/right for valid height
        search_range = 2
        for ix in range(n_x):
            if np.isnan(z_top_per_x[ix]):
                # Search left and right up to search_range bins
                for offset in range(1, search_range + 1):
                    left_ix = ix - offset
                    right_ix = ix + offset
                    candidates = []
                    if left_ix >= 0 and not np.isnan(z_top_per_x[left_ix]):
                        candidates.append(z_top_per_x[left_ix])
                    if right_ix < n_x and not np.isnan(z_top_per_x[right_ix]):
                        candidates.append(z_top_per_x[right_ix])
                    if candidates:
                        z_top_per_x[ix] = np.mean(candidates)
                        break

        # Fill any remaining NaN by finding nearest valid column (fallback for larger gaps)
        valid_cols = ~np.isnan(z_top_per_x)
        if valid_cols.sum() >= 2:
            valid_idx = np.where(valid_cols)[0]
            for ix in range(n_x):
                if np.isnan(z_top_per_x[ix]):
                    dists = np.abs(valid_idx - ix)
                    nearest = valid_idx[np.argmin(dists)]
                    z_top_per_x[ix] = z_top_per_x[nearest]
        elif valid_cols.sum() == 1:
            # Only one valid column - use it for all
            z_top_per_x[:] = z_top_per_x[valid_cols][0]
        else:
            # No valid columns - use default roof height
            z_top_per_x[:] = z_top

        # Smooth z_top_per_x to prevent sudden drops + add margin
        z_top_per_x = gaussian_filter1d(z_top_per_x, sigma=3)
        z_top_per_x += 0.05  # 5cm margin above detected top

        # Build XZ grid with per-column height
        n_z = max(10, int((z_top - z_floor) / z_res))

        # Map sampled points to grid
        xi = np.clip(((side_pts[:, 0] - x_lo) / (x_hi - x_lo) * n_x).astype(int), 0, n_x - 1)
        zi = np.clip(((side_pts[:, 2] - z_floor) / (z_top - z_floor) * n_z).astype(int), 0, n_z - 1)

        # Collect Y values per cell
        cell_ys = defaultdict(list)
        for i in range(len(side_pts)):
            cell_ys[(xi[i], zi[i])].append(side_pts[i, 1])

        # Build depth map - use inner percentile (body wall, not mirror tips)
        depth_map = np.full((n_x, n_z), np.nan)
        for (cx, cz), ys in cell_ys.items():
            ys_arr = np.array(ys)
            if len(ys_arr) >= 2:
                if is_left:
                    depth_map[cx, cz] = np.percentile(ys_arr, 85)  # inner side
                else:
                    depth_map[cx, cz] = np.percentile(ys_arr, 15)  # inner side

        valid = ~np.isnan(depth_map)
        n_valid = int(valid.sum())

        if n_valid < 10:
            print(f"    Side wall {side}: too few valid cells ({n_valid})")
            continue

        # Blank out mirror columns - will be filled from body_wall_y
        if mirror_x_lo is not None:
            for ix in range(n_x):
                px = x_lo + (ix + 0.5) * (x_hi - x_lo) / n_x
                if mirror_x_lo <= px <= mirror_x_hi:
                    depth_map[ix, :] = np.nan

        # Fill empty cells using EDT
        valid = ~np.isnan(depth_map)
        if valid.sum() < 5:
            print(f"    Side wall {side}: too few valid after mirror blank")
            continue

        _, nearest_idx = distance_transform_edt(~valid, return_indices=True)
        depth_filled = np.where(valid, depth_map, depth_map[nearest_idx[0], nearest_idx[1]])

        # For mirror columns, use body_wall_y instead
        if mirror_x_lo is not None and body_wall_y_interp is not None:
            for ix in range(n_x):
                px = x_lo + (ix + 0.5) * (x_hi - x_lo) / n_x
                if mirror_x_lo <= px <= mirror_x_hi:
                    depth_filled[ix, :] = body_wall_y_interp(px)

        # Heavy 2D Gaussian smoothing for smooth surface
        depth_smoothed = gaussian_filter(depth_filled, sigma=smooth_sigma)

        # Apply outward offset
        if is_left:
            depth_smoothed -= wall_offset
        else:
            depth_smoothed += wall_offset

        # Generate points with per-column height limit
        xs = np.linspace(x_lo, x_hi, n_x)
        zs = np.linspace(z_floor, z_top, n_z)

        patch_pts = []
        patch_nrm = []

        # Outer surface (facing outward from car)
        for ix in range(n_x):
            col_z_top = z_top_per_x[ix]
            for iz in range(n_z):
                z_val = zs[iz]
                if z_val <= col_z_top:
                    patch_pts.append([xs[ix], depth_smoothed[ix, iz], z_val])
                    patch_nrm.append([0.0, -1.0 if is_left else 1.0, 0.0])

        # Inner surface (facing inward toward car) - only if thickness > 0
        if wall_thickness > 0:
            for ix in range(n_x):
                col_z_top = z_top_per_x[ix]
                for iz in range(n_z):
                    z_val = zs[iz]
                    if z_val <= col_z_top:
                        # Inner surface is offset inward by thickness
                        if is_left:
                            inner_y = depth_smoothed[ix, iz] + wall_thickness
                        else:
                            inner_y = depth_smoothed[ix, iz] - wall_thickness
                        patch_pts.append([xs[ix], inner_y, z_val])
                        patch_nrm.append([0.0, 1.0 if is_left else -1.0, 0.0])  # opposite normal

        if len(patch_pts) > 0:
            all_pts_list.append(np.array(patch_pts))
            all_nrm_list.append(np.array(patch_nrm))

        y_range = depth_smoothed.max() - depth_smoothed.min()
        z_range = z_top_per_x.max() - z_top_per_x.min()
        print(f"    Side wall {side}: {len(patch_pts):,} pts  "
              f"X=[{x_lo:.2f},{x_hi:.2f}]  Z_top=[{z_top_per_x.min():.2f},{z_top_per_x.max():.2f}]")

    if not all_pts_list:
        return o3d.geometry.PointCloud()

    combined_pts = np.vstack(all_pts_list)
    combined_nrm = np.vstack(all_nrm_list)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(combined_pts)
    pcd.normals = o3d.utility.Vector3dVector(combined_nrm)
    print(f"    Total side wall points: {len(combined_pts):,}")
    return pcd


def _generate_floor_only(
    pts: np.ndarray,
    zones: dict,
    curtain_z: float,
    z_floor: float = 0.0,
    contour_res: float = 0.02,
    hull_alpha: float = 0.3,
    hull_inset: float = 0.03,
) -> o3d.geometry.PointCloud:
    """Generate floor cap only (no perimeter walls).

    The perimeter walls are handled by smooth side/front/rear wall functions.
    This only creates the floor cap inside the footprint.
    """
    from shapely.geometry import MultiPoint
    from shapely import concave_hull
    from matplotlib.path import Path

    # Body points above curtain_z (for footprint)
    body_mask = (
        (pts[:, 1] > zones["mirror_y_lo"]) &
        (pts[:, 1] < zones["mirror_y_hi"]) &
        (pts[:, 2] >= curtain_z)
    )
    body_above = pts[body_mask, :2]

    if len(body_above) < 10:
        print("    WARNING: too few body points for floor footprint")
        body_above = pts[:, :2]

    # Compute footprint contour
    mp = MultiPoint(body_above)
    try:
        footprint = concave_hull(mp, ratio=hull_alpha)
    except Exception:
        footprint = mp.convex_hull

    if hull_inset > 0:
        shrunk = footprint.buffer(-hull_inset)
        if not shrunk.is_empty and shrunk.area > 0:
            footprint = shrunk

    # Floor cap: grid inside footprint at z_floor
    coords = np.array(footprint.exterior.coords)
    poly_path = Path(coords)
    x_lo, y_lo = coords[:, 0].min(), coords[:, 1].min()
    x_hi, y_hi = coords[:, 0].max(), coords[:, 1].max()

    xs = np.arange(x_lo, x_hi, contour_res)
    ys = np.arange(y_lo, y_hi, contour_res)
    xg, yg = np.meshgrid(xs, ys)
    grid_2d = np.column_stack([xg.ravel(), yg.ravel()])
    inside = poly_path.contains_points(grid_2d)
    grid_2d = grid_2d[inside]

    floor_pts = np.column_stack([grid_2d, np.full(len(grid_2d), z_floor)])
    floor_normals = np.zeros_like(floor_pts)
    floor_normals[:, 2] = -1.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(floor_pts)
    pcd.normals = o3d.utility.Vector3dVector(floor_normals)

    print(f"    Floor cap: {len(floor_pts):,} pts")
    return pcd


def _generate_smooth_front_rear_walls(
    pts: np.ndarray,
    zones: dict,
    curtain_z: float,
    z_floor: float = 0.0,
    z_res: float = 0.015,
    y_res: float = 0.015,
    smooth_sigma: float = 8.0,
    wall_offset: float = 0.003,
) -> o3d.geometry.PointCloud:
    """Generate smooth front and rear wall surfaces from scan data.

    Same approach as side walls but for X-direction surfaces.
    Full height from z_floor to z_top.
    """
    z_top = zones.get("roof_fill_z", 1.8)
    all_pts_list = []
    all_nrm_list = []

    for face, is_front in [("front", True), ("rear", False)]:
        x_boundary = zones["front_x"] if is_front else zones["rear_x"]

        # Sample front/rear points (above curtain_z for good data)
        strip_width = 0.15
        if is_front:
            strip_mask = (pts[:, 0] <= x_boundary + strip_width)
        else:
            strip_mask = (pts[:, 0] >= x_boundary - strip_width)

        z_mask = (pts[:, 2] >= curtain_z) & (pts[:, 2] <= z_top)
        region_pts = pts[strip_mask & z_mask]

        if len(region_pts) < 100:
            print(f"    Front/rear wall {face}: too few points ({len(region_pts)})")
            continue

        # Y range
        y_lo = np.percentile(region_pts[:, 1], 5)
        y_hi = np.percentile(region_pts[:, 1], 95)
        n_y = max(10, int((y_hi - y_lo) / y_res))
        n_z = max(10, int((z_top - z_floor) / z_res))

        # Calculate Z_top per Y column from scan data (adaptive height)
        y_edges = np.linspace(y_lo, y_hi, n_y + 1)
        z_top_per_y = np.full(n_y, np.nan)  # start with NaN

        for iy in range(n_y):
            col_mask = (region_pts[:, 1] >= y_edges[iy]) & (region_pts[:, 1] < y_edges[iy + 1])
            col_pts = region_pts[col_mask]
            if len(col_pts) >= 3:
                z_top_per_y[iy] = np.percentile(col_pts[:, 2], 95)

        # For columns with no data, search up to 2 bins left/right for valid height
        search_range = 2
        for iy in range(n_y):
            if np.isnan(z_top_per_y[iy]):
                for offset in range(1, search_range + 1):
                    left_iy = iy - offset
                    right_iy = iy + offset
                    candidates = []
                    if left_iy >= 0 and not np.isnan(z_top_per_y[left_iy]):
                        candidates.append(z_top_per_y[left_iy])
                    if right_iy < n_y and not np.isnan(z_top_per_y[right_iy]):
                        candidates.append(z_top_per_y[right_iy])
                    if candidates:
                        z_top_per_y[iy] = np.mean(candidates)
                        break

        # Fill remaining NaN by finding nearest valid column
        valid_cols = ~np.isnan(z_top_per_y)
        if valid_cols.sum() >= 2:
            valid_idx = np.where(valid_cols)[0]
            for iy in range(n_y):
                if np.isnan(z_top_per_y[iy]):
                    dists = np.abs(valid_idx - iy)
                    nearest = valid_idx[np.argmin(dists)]
                    z_top_per_y[iy] = z_top_per_y[nearest]
        elif valid_cols.sum() == 1:
            z_top_per_y[:] = z_top_per_y[valid_cols][0]
        else:
            z_top_per_y[:] = z_top

        # Smooth z_top_per_y to prevent sudden drops + add margin
        z_top_per_y = gaussian_filter1d(z_top_per_y, sigma=3)
        z_top_per_y += 0.05  # 5cm margin above detected top

        yi = np.clip(((region_pts[:, 1] - y_lo) / (y_hi - y_lo) * n_y).astype(int), 0, n_y - 1)
        zi = np.clip(((region_pts[:, 2] - z_floor) / (z_top - z_floor) * n_z).astype(int), 0, n_z - 1)

        # Collect X values per cell
        cell_xs = defaultdict(list)
        for i in range(len(region_pts)):
            cell_xs[(yi[i], zi[i])].append(region_pts[i, 0])

        # Build depth map - use inner percentile
        depth_map = np.full((n_y, n_z), np.nan)
        for (cy, cz), xs in cell_xs.items():
            xs_arr = np.array(xs)
            if len(xs_arr) >= 2:
                if is_front:
                    depth_map[cy, cz] = np.percentile(xs_arr, 15)
                else:
                    depth_map[cy, cz] = np.percentile(xs_arr, 85)

        valid = ~np.isnan(depth_map)
        n_valid = int(valid.sum())

        if n_valid < 10:
            print(f"    Front/rear wall {face}: too few valid cells ({n_valid})")
            continue

        # Fill empty cells using EDT
        _, nearest_idx = distance_transform_edt(~valid, return_indices=True)
        depth_filled = np.where(valid, depth_map, depth_map[nearest_idx[0], nearest_idx[1]])

        # Heavy 2D Gaussian smoothing
        depth_smoothed = gaussian_filter(depth_filled, sigma=smooth_sigma)

        # Apply outward offset
        if is_front:
            depth_smoothed += wall_offset
        else:
            depth_smoothed -= wall_offset

        # Generate points with per-Y-column height limit
        ys = np.linspace(y_lo, y_hi, n_y)
        zs = np.linspace(z_floor, z_top, n_z)

        patch_pts = []
        patch_nrm = []
        for iy in range(n_y):
            col_z_top = z_top_per_y[iy]
            for iz in range(n_z):
                z_val = zs[iz]
                if z_val <= col_z_top:  # Only generate up to this column's height
                    patch_pts.append([depth_smoothed[iy, iz], ys[iy], z_val])
                    patch_nrm.append([-1.0 if is_front else 1.0, 0.0, 0.0])

        if len(patch_pts) > 0:
            all_pts_list.append(np.array(patch_pts))
            all_nrm_list.append(np.array(patch_nrm))

        x_range = depth_smoothed.max() - depth_smoothed.min()
        print(f"    Front/rear wall {face}: {len(patch_pts):,} pts  "
              f"Z_top=[{z_top_per_y.min():.2f},{z_top_per_y.max():.2f}]")

    if not all_pts_list:
        return o3d.geometry.PointCloud()

    combined_pts = np.vstack(all_pts_list)
    combined_nrm = np.vstack(all_nrm_list)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(combined_pts)
    pcd.normals = o3d.utility.Vector3dVector(combined_nrm)
    print(f"    Total front/rear wall points: {len(combined_pts):,}")
    return pcd


# ── Main pipeline ───────────────────────────────────────────────────────────

def run_pipeline(cfg: dict) -> None:
    from experiments.filipe.src import CleaningPipeline, PipelineParams
    from experiments.filipe.src import MeshingPipeline, MeshingParams
    from experiments.filipe.src import MeshRepairer

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    pcd_files = sorted([f for f in os.listdir(cfg["PCD_DIR"]) if f.endswith(".pcd")])
    pcd_path = os.path.join(cfg["PCD_DIR"], pcd_files[cfg["PICK"]])
    car_name = pcd_files[cfg["PICK"]].replace(".pcd", "")

    print(f"Processing: {car_name}")

    # ── STEP 0: Load & Clean ────────────────────────────────────────
    raw = o3d.io.read_point_cloud(pcd_path)

    optimized_params = dict(
        voxel_size=0.004931, ransac_dist=0.036260, stat_nb=15,
        stat_std=3.302141, rad_nb=6, rad_r=0.049533, dbscan_eps=0.082469,
        dbscan_min=31, recovery_radius=0.001007, normal_z_thresh=0.766057,
        normal_filter_z_max=0.347346, floor_band_bin_size=0.5,
        floor_band_width=0.08, floor_band_search_max=0.561989,
        z_min=-0.05, z_max=2.0, max_planes=5, min_plane_pts=5000,
    )
    pipeline = CleaningPipeline()
    result = pipeline.run(raw, PipelineParams(**optimized_params))
    cleaned = result.cleaned_cloud
    pts_clean = np.asarray(cleaned.points)

    # Feature zones
    zones = _percentile_feature_zones(
        pts_clean,
        mirror_lo=cfg["MIRROR_Y_PCT_LO"],
        mirror_hi=cfg["MIRROR_Y_PCT_HI"],
        front_rear_pct=cfg["FRONT_REAR_X_PCT"],
    )

    # Adaptive thinning
    thinned = _adaptive_thin_cloud(
        cleaned, zones,
        body_voxel=cfg["BODY_VOXEL"],
        feature_voxel=cfg["FEATURE_VOXEL"],
        bumper_voxel=cfg["BUMPER_VOXEL"],
        transition_voxel=cfg["TRANSITION_VOXEL"],
        transition_width=cfg["TRANSITION_WIDTH"],
    )

    # Spike trim + roof patch
    pts_thinned = np.asarray(thinned.points)
    spike_z = zones["roof_spike_z"]
    spike_mask = pts_thinned[:, 2] <= spike_z
    if (~spike_mask).sum() > 0:
        trimmed_pcd = o3d.geometry.PointCloud()
        trimmed_pcd.points = o3d.utility.Vector3dVector(pts_thinned[spike_mask])
    else:
        trimmed_pcd = thinned

    pts_trimmed = np.asarray(trimmed_pcd.points)
    has_gap, _ = _detect_roof_gap(
        pts_trimmed,
        z_fraction=cfg["ROOF_Z_FRACTION"],
        coverage_threshold=cfg["ROOF_COVERAGE_THRESHOLD"],
        grid_res=cfg["ROOF_GRID_RES"],
    )

    meshing_cloud = trimmed_pcd
    if has_gap:
        roof_patch = _generate_roof_patch(pts_trimmed, zones["roof_fill_z"], spike_z, cfg["ROOF_PATCH_GRID_RES"])
        meshing_cloud = meshing_cloud + roof_patch

    # Bumper patches
    bumper_patch = _generate_curved_bumper_patch(
        pts=np.asarray(cleaned.points),
        front_x=zones["front_x"], rear_x=zones["rear_x"],
        grid_res=cfg["BUMPER_PATCH_GRID_RES"], depth_inset=cfg["BUMPER_DEPTH_INSET"],
    )
    if len(bumper_patch.points) > 0:
        meshing_cloud = meshing_cloud + bumper_patch

    # Curtain Z
    curtain_z = _detect_wheel_arch_z_pcd(
        pts_clean, zones,
        z_floor=cfg["Z_FLOOR"],
        percentile=cfg["CURTAIN_Z_PERCENTILE"],
        arch_margin=cfg["ARCH_MARGIN"],
    )
    curtain_z = max(curtain_z, cfg["CURTAIN_Z_MIN"])

    # Mirror detection
    mirror_info = _detect_mirrors_and_body_wall(
        pts_clean, zones, curtain_z,
        strip_width=cfg["MIRROR_STRIP_WIDTH"],
        x_bin_size=cfg["MIRROR_X_BIN_SIZE"],
        protrusion_thresh=cfg["MIRROR_PROTRUSION_THRESH"],
        mirror_front_x_pct=cfg["MIRROR_FRONT_X_PCT"],
    )

    # Remove side points below curtain
    meshing_cloud = _remove_side_points_below_curtain(meshing_cloud, zones, curtain_z)

    # Side walls
    side_wall_pcd = _generate_smooth_side_walls(
        pts=pts_clean,
        mirror_info=mirror_info,
        zones=zones,
        curtain_z=curtain_z,
        z_floor=cfg["Z_FLOOR"],
        z_res=cfg["GAP_FILL_Z_RES"],
        x_res=cfg["GAP_FILL_X_RES"],
        smooth_sigma=cfg["WALL_SMOOTH_SIGMA"],
        wall_offset=cfg["WALL_OFFSET"],
        wall_thickness=cfg.get("WALL_THICKNESS", 0.0),
    )
    if len(side_wall_pcd.points) > 0:
        meshing_cloud = meshing_cloud + side_wall_pcd

    # Front/rear walls
    front_rear_wall_pcd = _generate_smooth_front_rear_walls(
        pts=pts_clean,
        zones=zones,
        curtain_z=curtain_z,
        z_floor=cfg["Z_FLOOR"],
        z_res=cfg["GAP_FILL_Z_RES"],
        y_res=cfg["FRONT_REAR_Y_BIN_SIZE"],
        smooth_sigma=cfg["WALL_SMOOTH_SIGMA"],
        wall_offset=cfg["WALL_OFFSET"],
    )
    if len(front_rear_wall_pcd.points) > 0:
        meshing_cloud = meshing_cloud + front_rear_wall_pcd

    # Floor cap
    floor_pcd = _generate_floor_only(
        pts=np.asarray(meshing_cloud.points),
        zones=zones,
        curtain_z=curtain_z,
        z_floor=cfg["Z_FLOOR"],
        contour_res=cfg["WALL_CONTOUR_RES"],
        hull_alpha=cfg["WALL_HULL_ALPHA"],
        hull_inset=cfg["WALL_HULL_INSET"],
    )
    meshing_cloud = meshing_cloud + floor_pcd

    # Poisson reconstruction
    mesh_params = MeshingParams(
        poisson_depth=cfg["POISSON_DEPTH"],
        poisson_scale=cfg["POISSON_SCALE"],
        density_quantile=cfg["POISSON_DENSITY_Q"],
        normal_radius=cfg["NORMAL_RADIUS"],
        normal_max_nn=cfg["NORMAL_MAX_NN"],
        bbox_crop_margin=0.02,
        fill_holes=True,
    )
    mesh_pipeline = MeshingPipeline()
    mesh_result = mesh_pipeline.run(meshing_cloud, mesh_params)
    base_mesh = mesh_result.mesh

    # Smooth + feature preservation
    smoothed = _smooth_preserve_features(
        base_mesh, zones,
        smooth_iters=cfg["SMOOTH_ITERS"],
        smooth_lambda=cfg["SMOOTH_LAMBDA"],
        smooth_mu=cfg["SMOOTH_MU"],
        disp_threshold=cfg["DISPLACEMENT_THRESHOLD"],
        blend_width=cfg["FEATURE_BLEND_WIDTH"],
    )

    # Mirror floater removal
    smoothed = _remove_mirror_floaters(
        smoothed, cleaned, zones, max_dist=cfg["MIRROR_FLOATER_MAX_DIST"],
    )

    # Spike removal
    smoothed.compute_triangle_normals()
    tv = np.asarray(smoothed.vertices)
    ti = np.asarray(smoothed.triangles)
    t0, t1, t2 = tv[ti[:, 0]], tv[ti[:, 1]], tv[ti[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(t1 - t0, t2 - t0), axis=1)
    spike = areas > np.percentile(areas, 99.5)
    if spike.sum() > 0:
        smoothed.remove_triangles_by_mask(spike)
        smoothed.remove_unreferenced_vertices()
        smoothed.compute_vertex_normals()

    # Mesh repair
    mesh_final = MeshRepairer.repair(smoothed, fill_holes=True, fix_normals=True, verbose=False)

    # Export STL
    stl_name = f"{car_name}_{cfg['VERSION']}_{ts}.stl"
    stl_path = os.path.join(cfg["OUT_DIR_MESHES"], stl_name)
    os.makedirs(cfg["OUT_DIR_MESHES"], exist_ok=True)
    o3d.io.write_triangle_mesh(stl_path, mesh_final, write_ascii=False)

    print(f"Done: {stl_path}")
    return mesh_final


if __name__ == "__main__":
    run_pipeline(CONFIG)

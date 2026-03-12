"""pipeline_v9_2.py — PCD-first pipeline: walls, trim, patching all in point cloud space.

V9.2 key changes vs V9.1:
  - ALL geometry operations (walls, floor cap, side trim, patches) happen in PCD
    space BEFORE Poisson. Poisson meshes everything in one pass — walls naturally
    connect to the car body, no stitching needed.
  - No more FootprintWallExtruder, WallStitcher, or post-mesh trimming.
  - Curtain Z computed from PCD perimeter (not mesh).
  - Feature-preserving heavy smooth still happens post-mesh.

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v9_2.py
"""

from __future__ import annotations

import copy
import os
import sys
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree, ConvexHull

# ── Path setup ─────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

os.chdir(_HERE)

# ── CONFIG ──────────────────────────────────────────────────────────────────
CONFIG = dict(
    # Input
    PCD_DIR="pcd-raw",
    PICK=10,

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

    # Meshing
    POISSON_DEPTH=9,
    POISSON_SCALE=1.3,
    POISSON_DENSITY_Q=0.001,
    NORMAL_RADIUS=0.05,
    NORMAL_MAX_NN=60,

    # Heavy smooth + feature preservation
    SMOOTH_ITERS=50,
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
    WALL_SPACING=0.02,           # vertical spacing between wall points
    WALL_CONTOUR_RES=0.02,      # horizontal spacing along footprint contour
    WALL_HULL_ALPHA=0.3,        # concave hull tightness
    WALL_HULL_INSET=0.03,       # inset from hull (m) — less than V9.1's 0.05
    ARCH_MARGIN=0.10,           # margin above detected wheel arch lip (covers arch curve sides)

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v9.2",
)


# ── Helper functions (reused from V9.1) ────────────────────────────────────

def _percentile_feature_zones(
    pts: np.ndarray,
    mirror_lo: float,
    mirror_hi: float,
    front_rear_pct: float,
) -> dict:
    y_lo = float(np.percentile(pts[:, 1], mirror_lo))
    y_hi = float(np.percentile(pts[:, 1], mirror_hi))
    x_front = float(np.percentile(pts[:, 0], front_rear_pct))
    x_rear  = float(np.percentile(pts[:, 0], 100.0 - front_rear_pct))
    z_roof = float(np.percentile(pts[:, 2], CONFIG["ROOF_FILL_PCT"]))
    z_top_spike = float(np.percentile(pts[:, 2], CONFIG["ROOF_SPIKE_TRIM_PCT"]))
    return dict(
        mirror_y_lo=y_lo, mirror_y_hi=y_hi,
        front_x=x_front, rear_x=x_rear,
        roof_fill_z=z_roof, roof_spike_z=z_top_spike,
    )


def _adaptive_thin_cloud(
    cleaned: o3d.geometry.PointCloud,
    zones: dict,
    body_voxel: float,
    feature_voxel: float,
    bumper_voxel: float,
    transition_voxel: float,
    transition_width: float,
) -> o3d.geometry.PointCloud:
    pts = np.asarray(cleaned.points)
    y_lo, y_hi = zones["mirror_y_lo"], zones["mirror_y_hi"]

    inside_mirror = (pts[:, 1] <= y_lo) | (pts[:, 1] >= y_hi)
    front_rear = (
        ((pts[:, 0] <= zones["front_x"]) | (pts[:, 0] >= zones["rear_x"]))
        & ~inside_mirror
    )
    dist_lo = pts[:, 1] - y_lo
    dist_hi = y_hi - pts[:, 1]
    near_lo = (~inside_mirror) & (~front_rear) & (dist_lo >= 0) & (dist_lo < transition_width)
    near_hi = (~inside_mirror) & (~front_rear) & (dist_hi >= 0) & (dist_hi < transition_width)
    transition_mask = near_lo | near_hi
    body_mask = ~inside_mirror & ~front_rear & ~transition_mask

    def _thin(mask, voxel):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts[mask])
        return pcd.voxel_down_sample(voxel) if voxel > 0 else pcd

    feat_pcd   = _thin(inside_mirror, feature_voxel)
    bumper_pcd = _thin(front_rear, bumper_voxel)
    trans_pcd  = _thin(transition_mask, transition_voxel)
    body_pcd   = _thin(body_mask, body_voxel)

    combined = feat_pcd + bumper_pcd + trans_pcd + body_pcd
    print(f"    Adaptive thin: {len(cleaned.points):,} -> {len(combined.points):,} pts")
    print(f"      mirror={len(feat_pcd.points):,}@{feature_voxel*100:.1f}cm  "
          f"bumper={len(bumper_pcd.points):,}@{bumper_voxel*100:.1f}cm  "
          f"transition={len(trans_pcd.points):,}@{transition_voxel*100:.1f}cm  "
          f"body={len(body_pcd.points):,}@{body_voxel*100:.0f}cm")
    return combined


def _detect_roof_gap(pts, z_fraction, coverage_threshold, grid_res):
    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    z_cutoff = z_max - (z_max - z_min) * z_fraction
    roof_pts = pts[pts[:, 2] > z_cutoff]
    if len(roof_pts) == 0:
        return True, 0.0
    x_lo, x_hi = np.percentile(pts[:, 0], [5, 95])
    y_lo, y_hi = np.percentile(pts[:, 1], [5, 95])
    x_bins = max(1, int(np.ceil((x_hi - x_lo) / grid_res)))
    y_bins = max(1, int(np.ceil((y_hi - y_lo) / grid_res)))
    total = x_bins * y_bins
    xi = np.clip(((roof_pts[:, 0] - x_lo) / grid_res).astype(int), 0, x_bins - 1)
    yi = np.clip(((roof_pts[:, 1] - y_lo) / grid_res).astype(int), 0, y_bins - 1)
    occupied = len(set(zip(xi, yi)))
    return occupied / total < coverage_threshold, occupied / total


def _generate_roof_patch(pts, fill_z, spike_z, grid_res=0.02, z_band_frac=0.10):
    from shapely.geometry import MultiPoint
    from matplotlib.path import Path

    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    z_band_lo = z_max - (z_max - z_min) * z_band_frac
    band_pts = pts[(pts[:, 2] > z_band_lo) & (pts[:, 2] <= spike_z)]
    if len(band_pts) < 10:
        band_pts = pts

    try:
        hull = ConvexHull(band_pts[:, :2])
        hull_pts_2d = band_pts[hull.vertices, :2]
    except Exception:
        hull_pts_2d = band_pts[:, :2]

    mp = MultiPoint(hull_pts_2d)
    footprint = mp.convex_hull.buffer(-0.05)
    if footprint.is_empty or footprint.area <= 0:
        footprint = mp.convex_hull

    coords = np.array(footprint.exterior.coords)
    poly_path = Path(coords)
    x_lo, y_lo = coords[:, 0].min(), coords[:, 1].min()
    x_hi, y_hi = coords[:, 0].max(), coords[:, 1].max()

    xs = np.arange(x_lo, x_hi, grid_res)
    ys = np.arange(y_lo, y_hi, grid_res)
    xg, yg = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([xg.ravel(), yg.ravel()])
    grid_pts = grid_pts[poly_path.contains_points(grid_pts)]

    patch_xyz = np.column_stack([grid_pts, np.full(len(grid_pts), fill_z)])
    patch_normals = np.zeros_like(patch_xyz)
    patch_normals[:, 2] = 1.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(patch_xyz)
    pcd.normals = o3d.utility.Vector3dVector(patch_normals)
    return pcd


def _generate_curved_bumper_patch(pts, front_x, rear_x, grid_res=0.015, depth_inset=0.005):
    from scipy.ndimage import distance_transform_edt
    combined = o3d.geometry.PointCloud()

    for label, is_front in [("front", True), ("rear", False)]:
        zone_pts = pts[pts[:, 0] <= front_x] if is_front else pts[pts[:, 0] >= rear_x]
        if len(zone_pts) < 20:
            print(f"    Curved bumper patch {label}: too few pts, skipping.")
            continue

        y_lo, y_hi = np.percentile(zone_pts[:, 1], [3, 97])
        z_lo, z_hi = np.percentile(zone_pts[:, 2], [3, 90])
        y_bins = max(2, int(np.ceil((y_hi - y_lo) / grid_res)))
        z_bins = max(2, int(np.ceil((z_hi - z_lo) / grid_res)))

        depth_map = np.full((y_bins, z_bins), np.inf if is_front else -np.inf)
        yi_idx = np.clip(((zone_pts[:, 1] - y_lo) / grid_res).astype(int), 0, y_bins - 1)
        zi_idx = np.clip(((zone_pts[:, 2] - z_lo) / grid_res).astype(int), 0, z_bins - 1)

        for i in range(len(zone_pts)):
            y, z, x = yi_idx[i], zi_idx[i], zone_pts[i, 0]
            if is_front:
                depth_map[y, z] = min(depth_map[y, z], x)
            else:
                depth_map[y, z] = max(depth_map[y, z], x)

        empty_mask = np.isinf(depth_map)
        depth_map[empty_mask] = np.nan
        valid_mask = ~np.isnan(depth_map)
        if valid_mask.sum() < 4:
            continue

        _, nearest_idx = distance_transform_edt(~valid_mask, return_indices=True)
        depth_filled = depth_map[nearest_idx[0], nearest_idx[1]]
        depth_filled = depth_filled + depth_inset if is_front else depth_filled - depth_inset

        ys_c = y_lo + (np.arange(y_bins) + 0.5) * grid_res
        zs_c = z_lo + (np.arange(z_bins) + 0.5) * grid_res
        yg, zg = np.meshgrid(ys_c, zs_c, indexing="ij")

        patch_xyz = np.column_stack([depth_filled.ravel(), yg.ravel(), zg.ravel()])
        patch_normals = np.zeros_like(patch_xyz)
        patch_normals[:, 0] = -1.0 if is_front else 1.0

        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(patch_xyz)
        p.normals = o3d.utility.Vector3dVector(patch_normals)
        combined = combined + p
        print(f"    Curved bumper patch {label}: {len(patch_xyz):,} pts  "
              f"Y=[{y_lo:.2f},{y_hi:.2f}]  Z=[{z_lo:.2f},{z_hi:.2f}]")

    return combined


# ── V9.2: PCD-space wall generation ────────────────────────────────────────

def _detect_wheel_arch_z_pcd(
    pts: np.ndarray,
    zones: dict,
    z_floor: float,
    percentile: float = 10.0,
    hull_margin: float = 0.15,
    bin_height: float = 0.03,
    x_bin_size: float = 0.05,
    gap_threshold: float = 0.08,
    min_z: float = 0.25,
    arch_margin: float = 0.05,
) -> float:
    """Compute curtain Z from PCD points (not mesh vertices).

    Uses the same wheel arch X-gap detection as V9.1 but operates on the
    cleaned point cloud directly. Falls back to percentile if no arch found.
    """
    # Body-only points (exclude mirrors)
    body_mask = (
        (pts[:, 1] > zones["mirror_y_lo"]) &
        (pts[:, 1] < zones["mirror_y_hi"])
    )
    body_pts = pts[body_mask]

    # 2D convex hull → perimeter points
    body_xy = body_pts[:, :2]
    try:
        hull_2d = ConvexHull(body_xy)
        hull_pts = body_xy[hull_2d.vertices]
    except Exception:
        hull_pts = body_xy

    hull_tree = cKDTree(hull_pts)
    dists, _ = hull_tree.query(body_xy, k=1)
    near_mask = dists <= hull_margin
    perimeter_pts = body_pts[near_mask]

    if len(perimeter_pts) == 0:
        perimeter_pts = body_pts

    # X-gap wheel arch detection (same algorithm as V9.1)
    x_vals = perimeter_pts[:, 0]
    z_vals = perimeter_pts[:, 2]

    x_lo, x_hi = np.percentile(x_vals, [2, 98])
    x_range = x_hi - x_lo
    arch_z = None

    if x_range >= 0.5:
        n_x_bins = max(10, int(x_range / x_bin_size))
        z_top = np.percentile(z_vals, 95)
        z_bot = max(z_floor + 0.05, np.percentile(z_vals, 2))
        z_edges = np.arange(z_top, z_bot - bin_height, -bin_height)
        max_arch_z = np.percentile(z_vals, 50)

        had_good = False
        if len(z_edges) >= 4:
            for i in range(len(z_edges) - 1):
                z_hi_band = z_edges[i]
                z_lo_band = z_edges[i + 1]
                z_mid = (z_hi_band + z_lo_band) / 2
                if z_mid < min_z:
                    break

                band = (z_vals >= z_lo_band) & (z_vals < z_hi_band)
                band_x = x_vals[band]

                if len(band_x) < 3:
                    if had_good and z_mid < max_arch_z:
                        arch_z = float(z_hi_band)
                        print(f"    Wheel arch: sparse band at Z~{z_mid:.3f}m")
                        break
                    continue

                hist, _ = np.histogram(band_x, bins=n_x_bins, range=(x_lo, x_hi))
                occupied = hist > 0
                first_occ = np.argmax(occupied)
                last_occ = n_x_bins - 1 - np.argmax(occupied[::-1])
                if first_occ >= last_occ:
                    continue

                max_gap = 0
                current_gap = 0
                for j in range(first_occ, last_occ + 1):
                    if not occupied[j]:
                        current_gap += 1
                        max_gap = max(max_gap, current_gap)
                    else:
                        current_gap = 0

                gap_ratio = max_gap / n_x_bins
                if gap_ratio <= gap_threshold:
                    had_good = True
                elif had_good and z_mid < max_arch_z:
                    arch_z = float(z_hi_band)
                    gap_m = max_gap * x_bin_size
                    print(f"    Wheel arch: X-gap {gap_ratio:.1%} ({gap_m:.2f}m) at Z~{z_mid:.3f}m")
                    break

    if arch_z is not None:
        curtain_z = arch_z + arch_margin
        print(f"    Arch lip Z={arch_z:.3f}m + {arch_margin:.2f}m = curtain Z={curtain_z:.3f}m")
    else:
        curtain_z = float(np.percentile(perimeter_pts[:, 2], percentile))
        print(f"    No arch detected — using p{percentile:.0f} = {curtain_z:.3f}m")

    curtain_z = max(curtain_z, z_floor + 0.15)
    print(f"    Curtain Z: {curtain_z:.3f}m  ({len(perimeter_pts):,} perimeter pts)")
    return curtain_z


def _remove_side_points_below_curtain(
    pcd: o3d.geometry.PointCloud,
    zones: dict,
    curtain_z: float,
) -> o3d.geometry.PointCloud:
    """Remove PCD points below curtain_z in the side zone only.

    Keeps front/rear zones intact (bull bars, tow bars, bumpers).
    """
    pts = np.asarray(pcd.points)
    has_normals = pcd.has_normals()
    normals = np.asarray(pcd.normals) if has_normals else None

    side_below = (
        (pts[:, 2] < curtain_z) &
        (pts[:, 0] > zones["front_x"]) &
        (pts[:, 0] < zones["rear_x"])
    )
    keep = ~side_below
    n_removed = int(side_below.sum())

    result = o3d.geometry.PointCloud()
    result.points = o3d.utility.Vector3dVector(pts[keep])
    if has_normals:
        result.normals = o3d.utility.Vector3dVector(normals[keep])

    print(f"    Removed {n_removed:,} side-zone points below Z={curtain_z:.3f}m")
    print(f"    Kept {int(keep.sum()):,} points (front/rear zones preserved)")
    return result


def _generate_wall_and_floor_points(
    pts: np.ndarray,
    zones: dict,
    curtain_z: float,
    z_floor: float = 0.0,
    wall_spacing: float = 0.02,
    contour_res: float = 0.02,
    hull_alpha: float = 0.3,
    hull_inset: float = 0.03,
) -> o3d.geometry.PointCloud:
    """Generate synthetic wall + floor points in PCD space.

    1. Compute XY footprint from body points above curtain_z
    2. Resample contour uniformly
    3. For each contour point, generate column of points from curtain_z to z_floor
    4. Normals point outward (away from centroid)
    5. Floor cap: grid inside footprint at z_floor with -Z normals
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
        print("    WARNING: too few body points above curtain Z for footprint")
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

    contour = np.array(footprint.exterior.coords)[:-1]  # remove closing dup
    print(f"    Footprint: {len(contour)} raw contour points")

    # Resample contour uniformly
    resampled = []
    for i in range(len(contour)):
        p0 = contour[i]
        p1 = contour[(i + 1) % len(contour)]
        seg_len = np.linalg.norm(p1 - p0)
        n_pts = max(1, int(np.ceil(seg_len / contour_res)))
        for j in range(n_pts):
            t = j / n_pts
            resampled.append(p0 + t * (p1 - p0))
    contour = np.array(resampled)
    n_contour = len(contour)
    print(f"    Resampled contour: {n_contour} points (res={contour_res}m)")

    # Centroid for outward normal computation
    centroid_xy = contour.mean(axis=0)

    # ── Wall points: columns from curtain_z to z_floor ──
    z_levels = np.arange(z_floor, curtain_z + wall_spacing, wall_spacing)
    n_levels = len(z_levels)

    wall_pts = []
    wall_normals = []
    for i in range(n_contour):
        cx, cy = contour[i]
        # Outward normal: direction from centroid to contour point
        outward = np.array([cx - centroid_xy[0], cy - centroid_xy[1]])
        norm = np.linalg.norm(outward)
        if norm > 1e-8:
            outward /= norm
        else:
            outward = np.array([1.0, 0.0])

        for z in z_levels:
            wall_pts.append([cx, cy, z])
            wall_normals.append([outward[0], outward[1], 0.0])

    wall_pts = np.array(wall_pts)
    wall_normals = np.array(wall_normals)
    print(f"    Wall points: {len(wall_pts):,} ({n_contour} columns x {n_levels} levels)")

    # ── Floor cap: grid inside footprint at z_floor ──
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
    print(f"    Floor cap points: {len(floor_pts):,}")

    # Combine
    all_pts = np.vstack([wall_pts, floor_pts])
    all_normals = np.vstack([wall_normals, floor_normals])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts)
    pcd.normals = o3d.utility.Vector3dVector(all_normals)

    print(f"    Total synthetic wall+floor: {len(all_pts):,} pts")
    return pcd


# ── Post-mesh helpers ──────────────────────────────────────────────────────

def _smooth_preserve_features(
    mesh: o3d.geometry.TriangleMesh,
    zones: dict,
    smooth_iters: int = 50,
    smooth_lambda: float = 0.5,
    smooth_mu: float = -0.53,
    disp_threshold: float = 0.008,
    blend_width: float = 0.004,
) -> o3d.geometry.TriangleMesh:
    """Heavy Taubin smooth on body, preserve features via displacement detection."""
    original_verts = np.array(mesh.vertices)

    smoothed = mesh.filter_smooth_taubin(
        number_of_iterations=smooth_iters,
        lambda_filter=smooth_lambda,
        mu=smooth_mu,
    )
    smoothed_verts = np.asarray(smoothed.vertices)

    displacement = np.linalg.norm(original_verts - smoothed_verts, axis=1)

    disp_feature = displacement > disp_threshold
    mirror_mask = (
        (original_verts[:, 1] <= zones["mirror_y_lo"]) |
        (original_verts[:, 1] >= zones["mirror_y_hi"])
    )
    z_median = np.median(original_verts[:, 2])
    front_rear_feature = (
        ((original_verts[:, 0] <= zones["front_x"]) |
         (original_verts[:, 0] >= zones["rear_x"])) &
        (original_verts[:, 2] < z_median)
    )
    feature_mask = disp_feature | mirror_mask | front_rear_feature

    n_feature = int(feature_mask.sum())
    n_body = len(feature_mask) - n_feature
    print(f"    Feature detection: {n_feature:,} feature, {n_body:,} body")
    print(f"      disp>{disp_threshold:.3f}: {int(disp_feature.sum()):,}  "
          f"mirror: {int(mirror_mask.sum()):,}  "
          f"front_rear: {int(front_rear_feature.sum()):,}")

    feature_idx = np.where(feature_mask)[0]
    body_idx = np.where(~feature_mask)[0]
    weights = np.zeros(len(original_verts))
    weights[feature_mask] = 1.0

    if len(feature_idx) > 0 and len(body_idx) > 0 and blend_width > 0:
        feat_tree = cKDTree(original_verts[feature_idx, :3])
        body_dists, _ = feat_tree.query(original_verts[body_idx], k=1)
        blend = np.clip(1.0 - body_dists / blend_width, 0.0, 1.0)
        weights[body_idx] = blend

    w = weights[:, np.newaxis]
    result_verts = w * original_verts + (1.0 - w) * smoothed_verts
    smoothed.vertices = o3d.utility.Vector3dVector(result_verts)
    smoothed.compute_vertex_normals()

    avg_body = displacement[~feature_mask].mean() if n_body > 0 else 0
    avg_feat = displacement[feature_mask].mean() if n_feature > 0 else 0
    print(f"    Avg displacement: body={avg_body*1000:.1f}mm  feature={avg_feat*1000:.1f}mm")
    return smoothed


def _remove_mirror_floaters(mesh, cleaned_pcd, zones, max_dist=0.15):
    pts = np.asarray(cleaned_pcd.points)
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)

    mirror_v_mask = (
        (verts[:, 1] <= zones["mirror_y_lo"]) |
        (verts[:, 1] >= zones["mirror_y_hi"])
    )
    mirror_idx = np.where(mirror_v_mask)[0]
    if len(mirror_idx) == 0:
        return mesh

    tree = cKDTree(pts)
    dists, _ = tree.query(verts[mirror_idx], k=1)
    floater = np.zeros(len(verts), dtype=bool)
    floater[mirror_idx[dists > max_dist]] = True

    if floater.sum() == 0:
        print(f"    Floater removal: all within {max_dist*100:.0f}cm.")
        return mesh

    bad_tri = floater[tris].any(axis=1)
    mesh.remove_triangles_by_mask(bad_tri)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print(f"    Floater removal: {int(floater.sum()):,} verts / {int(bad_tri.sum()):,} tris removed")
    return mesh


def _count_boundary_edges(mesh):
    tris = np.asarray(mesh.triangles)
    ec = defaultdict(int)
    for tri in tris:
        for i in range(3):
            va, vb = int(tri[i]), int(tri[(i + 1) % 3])
            ec[(min(va, vb), max(va, vb))] += 1
    return sum(1 for c in ec.values() if c == 1)


def _save_diagnostic(stages, title, save_path):
    n = len(stages)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for row, (label, geom) in enumerate(stages):
        pts = np.asarray(geom.points) if isinstance(geom, o3d.geometry.PointCloud) else np.asarray(geom.vertices)
        if len(pts) == 0:
            continue
        z = pts[:, 2]
        z_norm = (z - z.min()) / max(z.max() - z.min(), 1e-6)
        c = plt.cm.viridis(z_norm)

        axes[row][0].scatter(pts[::4, 0], pts[::4, 1], c=c[::4], s=0.3, linewidths=0)
        axes[row][0].set_title(f"{label} — Top (X vs Y)", fontsize=9)
        axes[row][0].set_aspect("equal"); axes[row][0].axis("off")

        axes[row][1].scatter(pts[::4, 1], pts[::4, 2], c=c[::4], s=0.3, linewidths=0)
        axes[row][1].set_title(f"{label} — Side (Y vs Z)", fontsize=9)
        axes[row][1].set_aspect("equal"); axes[row][1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved diagnostic: {save_path}")


# ── Main pipeline ───────────────────────────────────────────────────────────

def run_pipeline(cfg: dict) -> None:
    from experiments.filipe.src import CleaningPipeline, PipelineParams
    from experiments.filipe.src import MeshingPipeline, MeshingParams
    from experiments.filipe.src import MeshRepairer

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    pcd_files = sorted([f for f in os.listdir(cfg["PCD_DIR"]) if f.endswith(".pcd")])
    pcd_path = os.path.join(cfg["PCD_DIR"], pcd_files[cfg["PICK"]])
    car_name = pcd_files[cfg["PICK"]].replace(".pcd", "")

    print("=" * 65)
    print(f"Pipeline {cfg['VERSION'].upper()}  —  {car_name}")
    print("=" * 65)

    # ── STEP 0: Load & Clean ────────────────────────────────────────
    print("\n[0] Loading & cleaning...")
    raw = o3d.io.read_point_cloud(pcd_path)
    print(f"    Raw: {len(raw.points):,} pts")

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
    print(f"    Cleaned: {len(cleaned.points):,} pts")

    pts_clean = np.asarray(cleaned.points)

    # ── STEP 1: Feature zone detection ──────────────────────────────
    print("\n[1] Computing dynamic feature zones...")
    zones = _percentile_feature_zones(
        pts_clean,
        mirror_lo=cfg["MIRROR_Y_PCT_LO"],
        mirror_hi=cfg["MIRROR_Y_PCT_HI"],
        front_rear_pct=cfg["FRONT_REAR_X_PCT"],
    )
    print(f"    Mirror Y: [{zones['mirror_y_lo']:.3f}, {zones['mirror_y_hi']:.3f}]")
    print(f"    Front X: <{zones['front_x']:.3f}  |  Rear X: >{zones['rear_x']:.3f}")
    print(f"    Roof fill Z: {zones['roof_fill_z']:.3f}  |  Spike trim Z: {zones['roof_spike_z']:.3f}")

    # ── STEP 1b: Adaptive cloud thinning ────────────────────────────
    print("\n[1b] Adaptive cloud thinning...")
    thinned = _adaptive_thin_cloud(
        cleaned, zones,
        body_voxel=cfg["BODY_VOXEL"],
        feature_voxel=cfg["FEATURE_VOXEL"],
        bumper_voxel=cfg["BUMPER_VOXEL"],
        transition_voxel=cfg["TRANSITION_VOXEL"],
        transition_width=cfg["TRANSITION_WIDTH"],
    )

    # ── STEP 2: Spike trim + roof gap detection & patch ─────────────
    print("\n[2] Roof gap detection & patching...")
    pts_thinned = np.asarray(thinned.points)
    spike_z = zones["roof_spike_z"]
    spike_mask = pts_thinned[:, 2] <= spike_z
    n_spikes = int((~spike_mask).sum())
    if n_spikes > 0:
        trimmed_pcd = o3d.geometry.PointCloud()
        trimmed_pcd.points = o3d.utility.Vector3dVector(pts_thinned[spike_mask])
        print(f"    Trimmed {n_spikes:,} spike points above Z={spike_z:.3f}m")
    else:
        trimmed_pcd = thinned

    pts_trimmed = np.asarray(trimmed_pcd.points)
    has_gap, coverage = _detect_roof_gap(
        pts_trimmed,
        z_fraction=cfg["ROOF_Z_FRACTION"],
        coverage_threshold=cfg["ROOF_COVERAGE_THRESHOLD"],
        grid_res=cfg["ROOF_GRID_RES"],
    )
    print(f"    Coverage: {coverage:.3f}  |  Gap: {has_gap}")

    meshing_cloud = trimmed_pcd
    if has_gap:
        fill_z = zones["roof_fill_z"]
        roof_patch = _generate_roof_patch(pts_trimmed, fill_z, spike_z, cfg["ROOF_PATCH_GRID_RES"])
        n_before = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + roof_patch
        print(f"    Roof patch: {n_before:,} + {len(roof_patch.points):,} = {len(meshing_cloud.points):,}")

    # ── STEP 2b: Bumper patches ─────────────────────────────────────
    print("\n[2b] Bumper patches...")
    bumper_patch = _generate_curved_bumper_patch(
        pts=np.asarray(cleaned.points),
        front_x=zones["front_x"], rear_x=zones["rear_x"],
        grid_res=cfg["BUMPER_PATCH_GRID_RES"], depth_inset=cfg["BUMPER_DEPTH_INSET"],
    )
    if len(bumper_patch.points) > 0:
        n_before = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + bumper_patch
        print(f"    Merged: {n_before:,} + {len(bumper_patch.points):,} = {len(meshing_cloud.points):,}")

    # ── STEP 3: Compute curtain Z from full cleaned PCD (dense) ────
    print("\n[3] Computing curtain Z from full cleaned PCD...")
    curtain_z = _detect_wheel_arch_z_pcd(
        pts_clean, zones,  # full cleaned cloud, not thinned
        z_floor=cfg["Z_FLOOR"],
        percentile=cfg["CURTAIN_Z_PERCENTILE"],
        arch_margin=cfg["ARCH_MARGIN"],
    )

    # ── STEP 3b: Remove side-zone points below curtain Z ───────────
    print("\n[3b] Removing side-zone points below curtain Z...")
    meshing_cloud = _remove_side_points_below_curtain(meshing_cloud, zones, curtain_z)

    # ── STEP 3c: Generate wall + floor points ───────────────────────
    print("\n[3c] Generating wall + floor points in PCD space...")
    wall_floor_pcd = _generate_wall_and_floor_points(
        pts=np.asarray(meshing_cloud.points),
        zones=zones,
        curtain_z=curtain_z,
        z_floor=cfg["Z_FLOOR"],
        wall_spacing=cfg["WALL_SPACING"],
        contour_res=cfg["WALL_CONTOUR_RES"],
        hull_alpha=cfg["WALL_HULL_ALPHA"],
        hull_inset=cfg["WALL_HULL_INSET"],
    )
    n_before = len(meshing_cloud.points)
    meshing_cloud = meshing_cloud + wall_floor_pcd
    print(f"    Final cloud: {n_before:,} + {len(wall_floor_pcd.points):,} "
          f"= {len(meshing_cloud.points):,} pts")

    # ── STEP 4: Poisson reconstruction (everything in one pass) ─────
    print("\n[4] Poisson reconstruction (car + walls + floor in one pass)...")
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
    print(f"    Mesh: {len(base_mesh.vertices):,} V, {len(base_mesh.triangles):,} T")

    # ── STEP 5: Heavy smooth + feature preservation ─────────────────
    print(f"\n[5] Heavy smooth ({cfg['SMOOTH_ITERS']} iters) + feature preservation...")
    smoothed = _smooth_preserve_features(
        base_mesh, zones,
        smooth_iters=cfg["SMOOTH_ITERS"],
        smooth_lambda=cfg["SMOOTH_LAMBDA"],
        smooth_mu=cfg["SMOOTH_MU"],
        disp_threshold=cfg["DISPLACEMENT_THRESHOLD"],
        blend_width=cfg["FEATURE_BLEND_WIDTH"],
    )

    # ── STEP 6: Mirror floater removal ──────────────────────────────
    print(f"\n[6] Mirror floater removal ({cfg['MIRROR_FLOATER_MAX_DIST']*100:.0f}cm)...")
    smoothed = _remove_mirror_floaters(
        smoothed, cleaned, zones, max_dist=cfg["MIRROR_FLOATER_MAX_DIST"],
    )

    # ── STEP 7: Spike removal ──────────────────────────────────────
    print("\n[7] Spike removal...")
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
    print(f"    Removed {spike.sum():,} spikes -> {len(smoothed.vertices):,} V, {len(smoothed.triangles):,} T")

    # ── STEP 8: Mesh repair ────────────────────────────────────────
    print("\n[8] Mesh repair...")
    mesh_final = MeshRepairer.repair(smoothed, fill_holes=True, fix_normals=True, verbose=True)

    # ── STEP 9: Export STL ─────────────────────────────────────────
    stl_name = f"{car_name}_{cfg['VERSION']}_{ts}.stl"
    stl_path = os.path.join(cfg["OUT_DIR_MESHES"], stl_name)
    os.makedirs(cfg["OUT_DIR_MESHES"], exist_ok=True)
    o3d.io.write_triangle_mesh(stl_path, mesh_final, write_ascii=False)
    print(f"\n    Saved STL: {stl_path}")

    n_boundary = _count_boundary_edges(mesh_final)

    print()
    print("=" * 65)
    print(f"FINAL  {len(mesh_final.vertices):,} V  {len(mesh_final.triangles):,} T  "
          f"boundary_edges={n_boundary}")
    print(f"Curtain Z: {curtain_z:.3f}m  "
          f"wall_spacing={cfg['WALL_SPACING']*100:.0f}cm  "
          f"hull_inset={cfg['WALL_HULL_INSET']*100:.0f}cm")
    print(f"Smooth: {cfg['SMOOTH_ITERS']} iters  "
          f"disp_thresh={cfg['DISPLACEMENT_THRESHOLD']:.3f}  "
          f"floater={cfg['MIRROR_FLOATER_MAX_DIST']*100:.0f}cm")
    print(f"Roof gap: {has_gap}  coverage={coverage:.3f}")
    print("=" * 65)

    # ── STEP 10: Multi-view render ─────────────────────────────────
    os.makedirs(cfg["OUT_DIR_TUNING"], exist_ok=True)
    print("\n[10] Multi-view render (8 angles)...")
    from PIL import Image, ImageDraw, ImageFont

    render_mesh = copy.deepcopy(mesh_final)
    render_mesh.compute_vertex_normals()
    if not render_mesh.has_vertex_colors():
        render_mesh.paint_uniform_color([0.7, 0.7, 0.7])

    verts_r = np.asarray(render_mesh.vertices)
    center_r = verts_r.mean(axis=0)

    views = [
        ("Front",       [0, 1, -0.3],    [0, 0, 1]),
        ("Back",        [0, -1, -0.3],   [0, 0, 1]),
        ("Right",       [1, 0, -0.3],    [0, 0, 1]),
        ("Left",        [-1, 0, -0.3],   [0, 0, 1]),
        ("Top",         [0, 0.01, 1],    [0, -1, 0]),
        ("Front-Right", [0.7, 0.7, -0.3],[0, 0, 1]),
        ("Front-Left",  [-0.7, 0.7, -0.3],[0, 0, 1]),
        ("Bottom",      [0, 0.01, -1],   [0, 1, 0]),
    ]

    W, H = 640, 480
    images, labels = [], []

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=W, height=H)
    vis.add_geometry(render_mesh)
    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.mesh_show_back_face = True
    opt.light_on = True

    for label, front_vec, up_vec in views:
        ctr = vis.get_view_control()
        f = np.array(front_vec, dtype=float); f /= np.linalg.norm(f)
        ctr.set_front(f)
        ctr.set_lookat(center_r)
        ctr.set_up(np.array(up_vec, dtype=float))
        ctr.set_zoom(0.45)
        for _ in range(5):
            vis.poll_events()
            vis.update_renderer()
        img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
        images.append(img)
        labels.append(label)
        print(f"    Captured: {label}")

    vis.destroy_window()

    grid = Image.new("RGB", (W * 4, H * 2 + 60), (255, 255, 255))
    try:
        font_title = ImageFont.truetype("arial.ttf", 24)
        font_label = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font_title = ImageFont.load_default()
        font_label = font_title

    draw = ImageDraw.Draw(grid)
    header = (f"{cfg['VERSION'].upper()}  {car_name}  |  "
              f"curtain_z={curtain_z:.2f}m  smooth={cfg['SMOOTH_ITERS']}  "
              f"boundary={n_boundary}  roof_gap={has_gap}(cov={coverage:.2f})")
    draw.text((W * 2, 8), header, fill=(0, 0, 0), anchor="mt", font=font_title)

    for idx, (img_arr, lbl) in enumerate(zip(images, labels)):
        row, col = idx // 4, idx % 4
        x, y = col * W, row * H + 50
        grid.paste(Image.fromarray(img_arr), (x, y))
        draw.text((x + W // 2, y + 5), lbl, fill=(0, 0, 0), anchor="mt", font=font_label)

    multi_path = os.path.join(cfg["OUT_DIR_TUNING"], f"{car_name}_{cfg['VERSION']}_multi_view_{ts}.png")
    grid.save(multi_path, quality=95)
    print(f"    Saved: {multi_path}")

    # Scatter diagnostic
    diag_path = os.path.join(cfg["OUT_DIR_TUNING"], f"{car_name}_{cfg['VERSION']}_diagnostic_{ts}.png")
    _save_diagnostic(
        stages=[
            ("Cleaned PCD", cleaned),
            ("After patches + wall pts", meshing_cloud),
            ("Final mesh", mesh_final),
        ],
        title=f"{cfg['VERSION'].upper()}  {car_name}  curtain_z={curtain_z:.3f}  boundary={n_boundary}",
        save_path=diag_path,
    )

    print(f"\nDone.")
    print(f"  Multi-view : {multi_path}")
    print(f"  Diagnostic : {diag_path}")
    return mesh_final


if __name__ == "__main__":
    run_pipeline(CONFIG)

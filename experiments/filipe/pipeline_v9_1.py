"""pipeline_v9_1.py — Car mesh pipeline with uniform-Z curtain walls.

V9.1 key changes vs V9:
  - Uniform-Z curtain walls: Reuses FootprintWallExtruder + WallStitcher from
    V9 but with a single uniform Z for all wall tops (curtain mode). The Z is
    computed as the 10th percentile of body vertices near the XY perimeter,
    capturing the car's actual bottom line (rocker panels, sills) while being
    robust to outlier vertices. Produces perfectly straight, horizontal wall
    tops from the car's lowest point down to Z=0.
  - All other steps (cleaning, thinning, roof/bumper patches, Poisson, smooth,
    floater removal, spike removal) are identical to V9.

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v9_1.py
"""

from __future__ import annotations

import copy
import os
import sys
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # headless — no GUI window
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree, ConvexHull

# ── Path setup ─────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

os.chdir(_HERE)  # all relative paths below are from experiments/filipe/

# ── CONFIG — edit this section to iterate ──────────────────────────────────
CONFIG = dict(
    # Input
    PCD_DIR="pcd-raw",
    PICK=10,                        # index into sorted pcd-raw/ list

    # Roof gap detection (percentile-based)
    ROOF_Z_FRACTION=0.12,           # top Z fraction used for gap coverage check
    ROOF_COVERAGE_THRESHOLD=0.40,   # below this → roof GAP detected
    ROOF_GRID_RES=0.05,             # grid cell size (m) for coverage map

    # Front/rear face gap detection & patching (vertical equivalent of roof patch)
    FACE_COVERAGE_THRESHOLD=0.50,   # below this fraction -> front/rear face patch generated
    FACE_GRID_RES=0.02,             # 2 cm patch grid (vertical faces)
    FACE_X_BAND=0.10,               # X band width to sample for coverage check (m)

    # Roof patch
    ROOF_SPIKE_TRIM_PCT=99.0,       # remove scan points above this Z percentile
    ROOF_FILL_PCT=97.0,             # generate flat patch at this Z percentile height
    ROOF_PATCH_GRID_RES=0.02,       # 2 cm grid (V7 was 4 cm — denser = harder to trim)

    # Adaptive cloud thinning
    BODY_VOXEL=0.030,               # 3 cm for body panels -> smooth Poisson output
    FEATURE_VOXEL=0.005,            # 5 mm for mirror zones -> preserve detail
    BUMPER_VOXEL=0.015,             # V9: 1.5 cm (was 3 cm) — more real bumper detail
    TRANSITION_VOXEL=0.015,         # 1.5 cm transition band around mirrors
    TRANSITION_WIDTH=0.15,          # 15 cm wide gradient band each side of mirror boundary

    # Bumper depth-map patch (V9: replaces flat convex-hull patch)
    BUMPER_PATCH_GRID_RES=0.015,    # 1.5 cm grid for depth-map bumper patches
    BUMPER_DEPTH_INSET=0.005,       # push patch 5 mm inward from outermost scan to avoid z-fighting

    # Meshing
    POISSON_DEPTH=9,
    POISSON_SCALE=1.3,
    POISSON_DENSITY_Q=0.001,        # lower than V7 (0.002) → keep roof patch area
    NORMAL_RADIUS=0.05,
    NORMAL_MAX_NN=60,

    # Heavy smooth + feature preservation
    SMOOTH_ITERS=50,                # aggressive body smoothing
    SMOOTH_LAMBDA=0.5,
    SMOOTH_MU=-0.53,
    DISPLACEMENT_THRESHOLD=0.008,   # vertices displaced more than this = features (keep sharp)
    FEATURE_BLEND_WIDTH=0.004,      # smooth transition zone around features (m)

    # Post-Poisson light smooth (just to clean edge artefacts — body already smooth)
    TAUBIN_ITERS=10,
    TAUBIN_LAMBDA=0.5,
    TAUBIN_MU=-0.53,

    # Dynamic feature zones (percentiles of point cloud Y / X distributions)
    MIRROR_Y_PCT_LO=12.0,           # V9: 12% (was 10%) — wider mirror zone
    MIRROR_Y_PCT_HI=88.0,           # V9: 88% (was 90%) — wider mirror zone
    MIRROR_SNAP_RADIUS=0.15,        # max snap distance (m)
    MIRROR_FLOATER_MAX_DIST=0.15,   # V9: 15 cm (was 10 cm) — less aggressive floater removal

    FRONT_REAR_X_PCT=8.0,           # X below 8th or above 92nd pct = front/rear zone
    FRONT_REAR_SNAP_RADIUS=0.12,

    BLEND_WIDTH=0.02,

    # Z-Curtain walls (V9.1) — uniform Z from car bottom to floor
    Z_FLOOR=0.0,
    WALL_HULL_INSET=0.05,          # inset from convex hull (m)
    STITCH_TOLERANCE=0.15,         # max distance to snap wall-top to mesh vertices
    CURTAIN_Z_PERCENTILE=10,       # percentile of perimeter-adjacent Z for curtain height

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v9.1",
)
# ───────────────────────────────────────────────────────────────────────────


def _percentile_feature_zones(
    pts: np.ndarray,
    mirror_lo: float,
    mirror_hi: float,
    front_rear_pct: float,
) -> dict:
    """Compute axis-aligned feature zones from percentile distribution."""
    y_lo = float(np.percentile(pts[:, 1], mirror_lo))
    y_hi = float(np.percentile(pts[:, 1], mirror_hi))
    x_front = float(np.percentile(pts[:, 0], front_rear_pct))
    x_rear  = float(np.percentile(pts[:, 0], 100.0 - front_rear_pct))
    z_roof = float(np.percentile(pts[:, 2], CONFIG["ROOF_FILL_PCT"]))
    z_top_spike = float(np.percentile(pts[:, 2], CONFIG["ROOF_SPIKE_TRIM_PCT"]))
    return dict(
        mirror_y_lo=y_lo,
        mirror_y_hi=y_hi,
        front_x=x_front,
        rear_x=x_rear,
        roof_fill_z=z_roof,
        roof_spike_z=z_top_spike,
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
    """Thin the cloud with a 4-tier density gradient."""
    pts = np.asarray(cleaned.points)
    y_lo = zones["mirror_y_lo"]
    y_hi = zones["mirror_y_hi"]

    dist_lo = pts[:, 1] - y_lo
    dist_hi = y_hi - pts[:, 1]

    inside_mirror = (pts[:, 1] <= y_lo) | (pts[:, 1] >= y_hi)

    front_rear = (
        ((pts[:, 0] <= zones["front_x"]) | (pts[:, 0] >= zones["rear_x"]))
        & ~inside_mirror
    )

    near_lo = (~inside_mirror) & (~front_rear) & (dist_lo >= 0) & (dist_lo < transition_width)
    near_hi = (~inside_mirror) & (~front_rear) & (dist_hi >= 0) & (dist_hi < transition_width)
    transition_mask = near_lo | near_hi

    body_mask = ~inside_mirror & ~front_rear & ~transition_mask

    def _thin(mask: np.ndarray, voxel: float) -> o3d.geometry.PointCloud:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts[mask])
        return pcd.voxel_down_sample(voxel) if voxel > 0 else pcd

    feat_pcd   = _thin(inside_mirror,   feature_voxel)
    bumper_pcd = _thin(front_rear,      bumper_voxel)
    trans_pcd  = _thin(transition_mask, transition_voxel)
    body_pcd   = _thin(body_mask,       body_voxel)

    combined = feat_pcd + bumper_pcd + trans_pcd + body_pcd
    print(f"    Adaptive thin: {len(cleaned.points):,} -> {len(combined.points):,} pts")
    print(f"      mirror={len(feat_pcd.points):,}@{feature_voxel*100:.1f}cm  "
          f"bumper={len(bumper_pcd.points):,}@{bumper_voxel*100:.1f}cm  "
          f"transition={len(trans_pcd.points):,}@{transition_voxel*100:.1f}cm  "
          f"body={len(body_pcd.points):,}@{body_voxel*100:.0f}cm")
    return combined


def _remove_mirror_floaters(
    mesh: o3d.geometry.TriangleMesh,
    cleaned_pcd: o3d.geometry.PointCloud,
    zones: dict,
    max_dist: float = 0.15,
) -> o3d.geometry.TriangleMesh:
    """Remove mirror zone triangles that are far from any actual scan point."""
    pts = np.asarray(cleaned_pcd.points)
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)

    mirror_v_mask = (
        (verts[:, 1] <= zones["mirror_y_lo"]) |
        (verts[:, 1] >= zones["mirror_y_hi"])
    )
    mirror_idx = np.where(mirror_v_mask)[0]
    if len(mirror_idx) == 0:
        print("    Mirror floater removal: no mirror vertices.")
        return mesh

    tree = cKDTree(pts)
    dists, _ = tree.query(verts[mirror_idx], k=1)

    floater = np.zeros(len(verts), dtype=bool)
    floater[mirror_idx[dists > max_dist]] = True
    n_floater = int(floater.sum())

    if n_floater == 0:
        print(f"    Mirror floater removal: all mirror verts within {max_dist*100:.0f}cm of scan.")
        return mesh

    bad_tri_mask = floater[tris].any(axis=1)
    n_tri_removed = int(bad_tri_mask.sum())
    mesh.remove_triangles_by_mask(bad_tri_mask)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print(f"    Mirror floater removal: removed {n_floater:,} verts / {n_tri_removed:,} tris "
          f"(>{max_dist*100:.0f}cm from scan)")
    return mesh


def _detect_roof_gap(
    pts: np.ndarray,
    z_fraction: float,
    coverage_threshold: float,
    grid_res: float,
) -> tuple[bool, float]:
    """Return (has_gap, coverage_fraction)."""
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
    coverage = occupied / total
    return coverage < coverage_threshold, coverage


def _generate_roof_patch(
    pts: np.ndarray,
    fill_z: float,
    spike_z: float,
    grid_res: float = 0.02,
    z_band_frac: float = 0.10,
) -> o3d.geometry.PointCloud:
    """Generate a dense flat roof patch at fill_z height."""
    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    z_band_lo = z_max - (z_max - z_min) * z_band_frac
    band_mask = (pts[:, 2] > z_band_lo) & (pts[:, 2] <= spike_z)
    band_pts = pts[band_mask]

    if len(band_pts) < 10:
        band_pts = pts

    try:
        hull = ConvexHull(band_pts[:, :2])
        hull_pts_2d = band_pts[hull.vertices, :2]
    except Exception:
        hull_pts_2d = band_pts[:, :2]

    from shapely.geometry import MultiPoint
    mp = MultiPoint(hull_pts_2d)
    footprint = mp.convex_hull.buffer(-0.05)
    if footprint.is_empty or footprint.area <= 0:
        footprint = mp.convex_hull

    coords = np.array(footprint.exterior.coords)
    x_lo, y_lo = coords[:, 0].min(), coords[:, 1].min()
    x_hi, y_hi = coords[:, 0].max(), coords[:, 1].max()

    from matplotlib.path import Path
    poly_path = Path(coords)

    xs = np.arange(x_lo, x_hi, grid_res)
    ys = np.arange(y_lo, y_hi, grid_res)
    xg, yg = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([xg.ravel(), yg.ravel()])
    inside = poly_path.contains_points(grid_pts)
    grid_pts = grid_pts[inside]

    patch_xyz = np.column_stack([grid_pts, np.full(len(grid_pts), fill_z)])
    patch_normals = np.zeros_like(patch_xyz)
    patch_normals[:, 2] = 1.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(patch_xyz)
    pcd.normals = o3d.utility.Vector3dVector(patch_normals)
    return pcd


def _generate_curved_bumper_patch(
    pts: np.ndarray,
    front_x: float,
    rear_x: float,
    grid_res: float = 0.015,
    depth_inset: float = 0.005,
) -> o3d.geometry.PointCloud:
    """Depth-map bumper patches that follow the actual scan curvature (V9)."""
    from scipy.ndimage import distance_transform_edt

    combined = o3d.geometry.PointCloud()

    for label, is_front in [("front", True), ("rear", False)]:
        if is_front:
            zone_pts = pts[pts[:, 0] <= front_x]
        else:
            zone_pts = pts[pts[:, 0] >= rear_x]

        if len(zone_pts) < 20:
            print(f"    Curved bumper patch {label}: too few pts ({len(zone_pts)}), skipping.")
            continue

        y_lo, y_hi = np.percentile(zone_pts[:, 1], [3, 97])
        z_lo, z_hi = np.percentile(zone_pts[:, 2], [3, 90])

        y_bins = max(2, int(np.ceil((y_hi - y_lo) / grid_res)))
        z_bins = max(2, int(np.ceil((z_hi - z_lo) / grid_res)))

        if is_front:
            depth_map = np.full((y_bins, z_bins), np.inf)
        else:
            depth_map = np.full((y_bins, z_bins), -np.inf)

        yi_idx = np.clip(
            ((zone_pts[:, 1] - y_lo) / grid_res).astype(int), 0, y_bins - 1
        )
        zi_idx = np.clip(
            ((zone_pts[:, 2] - z_lo) / grid_res).astype(int), 0, z_bins - 1
        )

        for i in range(len(zone_pts)):
            y, z, x = yi_idx[i], zi_idx[i], zone_pts[i, 0]
            if is_front:
                if x < depth_map[y, z]:
                    depth_map[y, z] = x
            else:
                if x > depth_map[y, z]:
                    depth_map[y, z] = x

        inf_sentinel = np.inf if is_front else -np.inf
        empty_mask = depth_map == inf_sentinel
        depth_map[empty_mask] = np.nan

        valid_mask = ~np.isnan(depth_map)
        if valid_mask.sum() < 4:
            print(f"    Curved bumper patch {label}: too few valid depth cells, skipping.")
            continue

        _, nearest_idx = distance_transform_edt(~valid_mask, return_indices=True)
        depth_filled = depth_map[nearest_idx[0], nearest_idx[1]]

        if is_front:
            depth_filled = depth_filled + depth_inset
        else:
            depth_filled = depth_filled - depth_inset

        ys_center = y_lo + (np.arange(y_bins) + 0.5) * grid_res
        zs_center = z_lo + (np.arange(z_bins) + 0.5) * grid_res
        yg, zg = np.meshgrid(ys_center, zs_center, indexing="ij")

        patch_x = depth_filled.ravel()
        patch_y = yg.ravel()
        patch_z = zg.ravel()

        patch_xyz = np.column_stack([patch_x, patch_y, patch_z])
        normal_dir = -1.0 if is_front else +1.0
        patch_normals = np.zeros_like(patch_xyz)
        patch_normals[:, 0] = normal_dir

        patch_pcd = o3d.geometry.PointCloud()
        patch_pcd.points = o3d.utility.Vector3dVector(patch_xyz)
        patch_pcd.normals = o3d.utility.Vector3dVector(patch_normals)
        combined = combined + patch_pcd

        x_range = depth_filled.max() - depth_filled.min()
        print(f"    Curved bumper patch {label}: {len(patch_xyz):,} pts  "
              f"Y=[{y_lo:.2f},{y_hi:.2f}]  Z=[{z_lo:.2f},{z_hi:.2f}]  "
              f"X_range={x_range:.3f}m (curvature)")

    return combined


# ── V9.1: Heavy smooth with feature preservation ──────────────────────────

def _smooth_preserve_features(
    mesh: o3d.geometry.TriangleMesh,
    zones: dict,
    smooth_iters: int = 50,
    smooth_lambda: float = 0.5,
    smooth_mu: float = -0.53,
    disp_threshold: float = 0.008,
    blend_width: float = 0.004,
) -> o3d.geometry.TriangleMesh:
    """Aggressively smooth the body while preserving protruding features.

    1. Save original vertex positions
    2. Apply heavy Taubin smoothing
    3. Compute per-vertex displacement
    4. Build feature mask: mirror zones + high-displacement + front/rear protrusions
    5. Blend: feature verts → original, body verts → smoothed, with gradient at boundary
    """
    import copy as _copy
    original_verts = np.array(mesh.vertices)

    # Heavy Taubin smooth
    smoothed = mesh.filter_smooth_taubin(
        number_of_iterations=smooth_iters,
        lambda_filter=smooth_lambda,
        mu=smooth_mu,
    )
    smoothed_verts = np.asarray(smoothed.vertices)

    # Per-vertex displacement
    displacement = np.linalg.norm(original_verts - smoothed_verts, axis=1)

    # Feature mask: high displacement (mirrors, bull bars, etc.)
    disp_feature = displacement > disp_threshold

    # Also force mirror zone vertices to be features (regardless of displacement)
    mirror_mask = (
        (original_verts[:, 1] <= zones["mirror_y_lo"]) |
        (original_verts[:, 1] >= zones["mirror_y_hi"])
    )

    # Also force front/rear zone low vertices (bull bars, tow bars)
    # These are in front/rear X zones AND below the median Z (lower protrusions)
    z_median = np.median(original_verts[:, 2])
    front_rear_feature = (
        ((original_verts[:, 0] <= zones["front_x"]) |
         (original_verts[:, 0] >= zones["rear_x"])) &
        (original_verts[:, 2] < z_median)
    )

    feature_mask = disp_feature | mirror_mask | front_rear_feature

    n_feature = int(feature_mask.sum())
    n_body = len(feature_mask) - n_feature
    print(f"    Feature detection: {n_feature:,} feature verts, {n_body:,} body verts")
    print(f"      displacement>{disp_threshold:.3f}: {int(disp_feature.sum()):,}  "
          f"mirror_zone: {int(mirror_mask.sum()):,}  "
          f"front_rear_low: {int(front_rear_feature.sum()):,}")

    # Compute blend weight per vertex:
    # 1.0 = keep original (feature), 0.0 = use smoothed (body)
    # Gradient at the boundary using distance to nearest feature vertex
    feature_idx = np.where(feature_mask)[0]
    body_idx = np.where(~feature_mask)[0]

    weights = np.zeros(len(original_verts))
    weights[feature_mask] = 1.0

    if len(feature_idx) > 0 and len(body_idx) > 0 and blend_width > 0:
        feat_tree = cKDTree(original_verts[feature_idx, :3])
        body_dists, _ = feat_tree.query(original_verts[body_idx], k=1)
        # Linear blend in the transition zone
        blend = np.clip(1.0 - body_dists / blend_width, 0.0, 1.0)
        weights[body_idx] = blend
        n_blended = int((blend > 0).sum())
        print(f"      Blend zone: {n_blended:,} verts in {blend_width*1000:.0f}mm transition")

    # Apply blend: result = weight * original + (1-weight) * smoothed
    w = weights[:, np.newaxis]
    result_verts = w * original_verts + (1.0 - w) * smoothed_verts

    smoothed.vertices = o3d.utility.Vector3dVector(result_verts)
    smoothed.compute_vertex_normals()

    avg_body_disp = displacement[~feature_mask].mean() if n_body > 0 else 0
    avg_feat_disp = displacement[feature_mask].mean() if n_feature > 0 else 0
    print(f"    Avg displacement: body={avg_body_disp*1000:.1f}mm  feature={avg_feat_disp*1000:.1f}mm")

    return smoothed


# ── V9.1: Compute uniform curtain Z ────────────────────────────────────────

def _detect_wheel_arch_z(
    perimeter_verts: np.ndarray,
    z_floor: float,
    bin_height: float = 0.03,
    x_bin_size: float = 0.05,
    gap_threshold: float = 0.08,
    min_z: float = 0.25,
    verbose: bool = True,
) -> float | None:
    """Detect the wheel arch lip Z by finding where internal X-gaps appear.

    Scans Z-bands from top to bottom. Above the wheel arch, perimeter
    vertices span the full car length without significant internal gaps.
    At wheel well height, large X-gaps appear. The Z where this transition
    happens is the bottom of the fender arch (wheel arch lip).

    Returns the detected Z, or None if no clear arch is found.
    """
    x_vals = perimeter_verts[:, 0]
    z_vals = perimeter_verts[:, 2]

    x_lo, x_hi = np.percentile(x_vals, [2, 98])
    x_range = x_hi - x_lo
    if x_range < 0.5:
        return None

    n_x_bins = max(10, int(x_range / x_bin_size))

    z_top = np.percentile(z_vals, 95)
    z_bot = max(z_floor + 0.05, np.percentile(z_vals, 2))
    z_edges = np.arange(z_top, z_bot - bin_height, -bin_height)

    if len(z_edges) < 4:
        return None

    # Arch must be in lower half of the car
    max_arch_z = np.percentile(z_vals, 50)

    had_good = False
    for i in range(len(z_edges) - 1):
        z_hi_band = z_edges[i]
        z_lo_band = z_edges[i + 1]
        z_mid = (z_hi_band + z_lo_band) / 2

        if z_mid < min_z:
            break

        band = (z_vals >= z_lo_band) & (z_vals < z_hi_band)
        band_x = x_vals[band]

        if len(band_x) < 3:
            # Sparse band — if we already saw good coverage and are in
            # the lower half, treat as arch detection
            if had_good and z_mid < max_arch_z:
                if verbose:
                    print(f"    Wheel arch: sparse Z-band at Z~{z_mid:.3f}m")
                return float(z_hi_band)
            continue

        hist, _ = np.histogram(band_x, bins=n_x_bins, range=(x_lo, x_hi))
        occupied = hist > 0

        # Find the interior occupied range (ignore leading/trailing empties)
        first_occ = np.argmax(occupied)
        last_occ = n_x_bins - 1 - np.argmax(occupied[::-1])
        if first_occ >= last_occ:
            continue

        # Max contiguous gap within the interior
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
            if verbose:
                gap_m = max_gap * x_bin_size
                print(f"    Wheel arch: X-gap {gap_ratio:.1%} "
                      f"({gap_m:.2f}m wide) at Z~{z_mid:.3f}m")
            return float(z_hi_band)

    return None


def _compute_curtain_z(
    mesh: o3d.geometry.TriangleMesh,
    zones: dict,
    z_floor: float = 0.0,
    percentile: float = 10.0,
    hull_margin: float = 0.15,
    min_above_floor: float = 0.15,
) -> float:
    """Compute a single uniform Z for the curtain top.

    First tries to detect the wheel arch lip (fender bottom) using X-gap
    analysis of perimeter vertices. If detected, uses that Z so the curtain
    covers the wheel wells. Falls back to a percentile of perimeter Z values.
    """
    verts = np.asarray(mesh.vertices)

    # Body-only (exclude mirrors)
    body_mask = (
        (verts[:, 1] > zones["mirror_y_lo"]) &
        (verts[:, 1] < zones["mirror_y_hi"])
    )
    body_verts = verts[body_mask]

    # 2D convex hull of body XY
    body_xy = body_verts[:, :2]
    hull_2d = ConvexHull(body_xy)
    hull_pts = body_xy[hull_2d.vertices]

    # Find body verts within hull_margin of the hull contour
    hull_tree = cKDTree(hull_pts)
    dists, _ = hull_tree.query(body_xy, k=1)
    near_mask = dists <= hull_margin
    perimeter_verts = body_verts[near_mask]

    if len(perimeter_verts) == 0:
        perimeter_verts = body_verts

    # Try wheel arch detection first
    arch_z = _detect_wheel_arch_z(perimeter_verts, z_floor, verbose=True)

    if arch_z is not None:
        # Add margin above detected lip to cover the full arch curve
        arch_margin = 0.05  # 5 cm above detected lip
        curtain_z = arch_z + arch_margin
        print(f"    Using wheel arch lip Z={arch_z:.3f}m + {arch_margin:.2f}m margin = {curtain_z:.3f}m")
    else:
        curtain_z = float(np.percentile(perimeter_verts[:, 2], percentile))
        print(f"    No wheel arch detected — using p{percentile:.0f} = {curtain_z:.3f}m")

    curtain_z = max(curtain_z, z_floor + min_above_floor)

    print(f"    Curtain Z: {curtain_z:.3f}m  ({len(perimeter_verts):,} perimeter verts)")
    return curtain_z


# ───────────────────────────────────────────────────────────────────────────


def _count_boundary_edges(mesh: o3d.geometry.TriangleMesh) -> int:
    tris = np.asarray(mesh.triangles)
    ec: dict = defaultdict(int)
    for tri in tris:
        for i in range(3):
            va, vb = int(tri[i]), int(tri[(i + 1) % 3])
            ec[(min(va, vb), max(va, vb))] += 1
    return sum(1 for c in ec.values() if c == 1)


def _save_diagnostic(
    stages: list[tuple[str, o3d.geometry.TriangleMesh | o3d.geometry.PointCloud]],
    title: str,
    save_path: str,
) -> None:
    """Render top-down and side views for each stage into a grid PNG."""
    n = len(stages)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for row, (label, geom) in enumerate(stages):
        if isinstance(geom, o3d.geometry.PointCloud):
            pts = np.asarray(geom.points)
        else:
            pts = np.asarray(geom.vertices)

        if len(pts) == 0:
            continue

        z = pts[:, 2]
        z_norm = (z - z.min()) / max(z.max() - z.min(), 1e-6)
        c = plt.cm.viridis(z_norm)

        ax_top = axes[row][0]
        ax_top.scatter(pts[::4, 0], pts[::4, 1], c=c[::4], s=0.3, linewidths=0)
        ax_top.set_title(f"{label} — Top (X vs Y)", fontsize=9)
        ax_top.set_aspect("equal")
        ax_top.axis("off")

        ax_side = axes[row][1]
        ax_side.scatter(pts[::4, 1], pts[::4, 2], c=c[::4], s=0.3, linewidths=0)
        ax_side.set_title(f"{label} — Side (Y vs Z)", fontsize=9)
        ax_side.set_aspect("equal")
        ax_side.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved diagnostic: {save_path}")


# ── Main pipeline ───────────────────────────────────────────────────────────

def run_pipeline(cfg: dict) -> None:
    from experiments.filipe.src import CleaningPipeline, PipelineParams
    from experiments.filipe.src import MeshingPipeline, MeshingParams
    from experiments.filipe.src import FootprintWallExtruder, MeshRepairer
    from experiments.filipe.src.mesh_postprocessing import WallStitcher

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

    # ── STEP 1: Percentile-based feature zone detection ─────────────
    print("\n[1] Computing dynamic feature zones from percentiles...")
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
        cleaned,
        zones,
        body_voxel=cfg["BODY_VOXEL"],
        feature_voxel=cfg["FEATURE_VOXEL"],
        bumper_voxel=cfg["BUMPER_VOXEL"],
        transition_voxel=cfg["TRANSITION_VOXEL"],
        transition_width=cfg["TRANSITION_WIDTH"],
    )

    # ── STEP 2: Roof gap detection & patching ───────────────────────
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
        print(f"    No spike points above Z={spike_z:.3f}m")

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
        print(f"    Generating roof patch at Z={fill_z:.3f}m (grid={cfg['ROOF_PATCH_GRID_RES']*100:.0f}cm)...")
        roof_patch = _generate_roof_patch(
            pts_trimmed,
            fill_z=fill_z,
            spike_z=spike_z,
            grid_res=cfg["ROOF_PATCH_GRID_RES"],
        )
        n_before = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + roof_patch
        print(f"    Merged roof patch: {n_before:,} + {len(roof_patch.points):,} "
              f"= {len(meshing_cloud.points):,} pts")
    else:
        print("    No roof gap — using thinned cloud directly.")

    # ── STEP 2b: Front/rear depth-map bumper patches (V9) ───────────
    print("\n[2b] Front/rear depth-map bumper patches (V9 — curved, not flat)...")
    bumper_patch = _generate_curved_bumper_patch(
        pts=np.asarray(cleaned.points),
        front_x=zones["front_x"],
        rear_x=zones["rear_x"],
        grid_res=cfg["BUMPER_PATCH_GRID_RES"],
        depth_inset=cfg["BUMPER_DEPTH_INSET"],
    )
    if len(bumper_patch.points) > 0:
        n_before = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + bumper_patch
        print(f"    Merged bumper patch: {n_before:,} + {len(bumper_patch.points):,} "
              f"= {len(meshing_cloud.points):,} pts")
    else:
        print("    No bumper patches generated.")

    # ── STEP 3: Poisson reconstruction ─────────────────────────────
    print("\n[3] Poisson reconstruction...")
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

    # ── STEP 3b: Compute curtain Z from raw mesh (before smoothing) ──
    print("\n[3b] Computing curtain Z from raw Poisson mesh...")
    curtain_z = _compute_curtain_z(
        base_mesh, zones, z_floor=cfg["Z_FLOOR"],
        percentile=cfg["CURTAIN_Z_PERCENTILE"],
    )

    # ── STEP 4: Heavy smooth with feature preservation ──────────────
    print(f"\n[4] Heavy smooth ({cfg['SMOOTH_ITERS']} iters) + feature preservation...")
    smoothed = _smooth_preserve_features(
        base_mesh, zones,
        smooth_iters=cfg["SMOOTH_ITERS"],
        smooth_lambda=cfg["SMOOTH_LAMBDA"],
        smooth_mu=cfg["SMOOTH_MU"],
        disp_threshold=cfg["DISPLACEMENT_THRESHOLD"],
        blend_width=cfg["FEATURE_BLEND_WIDTH"],
    )

    # ── STEP 5: No snap needed ──────────────────────────────────────
    print("\n[5] Snap skipped — mirror detail preserved via 5 mm voxel cloud.")

    # ── STEP 5b: Mirror floater removal (V9: max_dist=15 cm) ────────
    print(f"\n[5b] Mirror floater removal (max_dist={cfg['MIRROR_FLOATER_MAX_DIST']*100:.0f}cm)...")
    smoothed = _remove_mirror_floaters(
        smoothed, cleaned, zones,
        max_dist=cfg["MIRROR_FLOATER_MAX_DIST"],
    )

    # ── STEP 6: Spike removal ───────────────────────────────────────
    print("\n[6] Spike removal...")
    smoothed.compute_triangle_normals()
    tv = np.asarray(smoothed.vertices)
    ti = np.asarray(smoothed.triangles)
    t0, t1, t2 = tv[ti[:, 0]], tv[ti[:, 1]], tv[ti[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(t1 - t0, t2 - t0), axis=1)
    spike = areas > np.percentile(areas, 99.5)
    print(f"    Removing {spike.sum():,} spike triangles")
    if spike.sum() > 0:
        smoothed.remove_triangles_by_mask(spike)
        smoothed.remove_unreferenced_vertices()
        smoothed.compute_vertex_normals()
    print(f"    After: {len(smoothed.vertices):,} V, {len(smoothed.triangles):,} T")

    # ── STEP 7: Z-Curtain walls (V9.1 — uniform Z via FootprintWallExtruder) ──
    print(f"\n[7] Z-Curtain wall generation (curtain_z={curtain_z:.3f}m)...")

    # ── STEP 7a: Selective trim — sides only (preserve front/rear features) ─
    # Only trim triangles in the side zone (front_x < centroid_X < rear_x)
    # below curtain_z. Keeps bull bars, tow bars, bumper detail intact.
    v_now = np.asarray(smoothed.vertices)
    tri_now = np.asarray(smoothed.triangles)
    tri_verts = v_now[tri_now]                    # (N, 3, 3)
    tri_z_min = tri_verts[:, :, 2].min(axis=1)    # min Z per triangle
    tri_x_centroid = tri_verts[:, :, 0].mean(axis=1)  # centroid X

    side_and_below = (
        (tri_z_min < curtain_z) &
        (tri_x_centroid > zones["front_x"]) &
        (tri_x_centroid < zones["rear_x"])
    )
    n_trimmed = int(side_and_below.sum())
    if n_trimmed > 0:
        smoothed.remove_triangles_by_mask(side_and_below)
        smoothed.remove_unreferenced_vertices()
        smoothed.compute_vertex_normals()
    print(f"    Trimmed {n_trimmed:,} side-zone triangles below Z={curtain_z:.3f}m")
    print(f"    (kept front/rear zones intact for bull bars, tow bars, etc.)")
    print(f"    After trim: {len(smoothed.vertices):,} V, {len(smoothed.triangles):,} T")

    v_now = np.asarray(smoothed.vertices)
    footprint_mask = (
        (v_now[:, 1] > zones["mirror_y_lo"]) &
        (v_now[:, 1] < zones["mirror_y_hi"])
    )
    n_car_verts = len(smoothed.vertices)
    walled = FootprintWallExtruder.extrude(
        smoothed, z_floor=cfg["Z_FLOOR"], alpha=0.3,
        contour_resolution=0.02, vertex_mask=footprint_mask,
        hull_inset=cfg["WALL_HULL_INSET"], uniform_z_top=curtain_z,
        verbose=True,
    )
    n_contour = (len(walled.vertices) - n_car_verts) // 2

    # ── STEP 8: Wall stitching ──────────────────────────────────────
    print("\n[8] Wall stitching...")
    stitched = WallStitcher.stitch(
        walled, n_car_verts=n_car_verts, n_contour=n_contour,
        snap_tolerance=cfg["STITCH_TOLERANCE"], verbose=True,
    )

    # ── STEP 9: Mesh repair ─────────────────────────────────────────
    print("\n[9] Mesh repair...")
    mesh_final = MeshRepairer.repair(stitched, fill_holes=True,
                                     fix_normals=True, verbose=True)

    # ── STEP 10: Export STL ────────────────────────────────────────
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
    print(f"Body voxel={cfg['BODY_VOXEL']*100:.0f}cm  "
          f"Bumper voxel={cfg['BUMPER_VOXEL']*100:.1f}cm  "
          f"Feature voxel={cfg['FEATURE_VOXEL']*100:.1f}cm  "
          f"Taubin={cfg['TAUBIN_ITERS']}")
    print(f"Mirror zone Y: [{zones['mirror_y_lo']:.3f}, {zones['mirror_y_hi']:.3f}]  "
          f"floater_max_dist={cfg['MIRROR_FLOATER_MAX_DIST']*100:.0f}cm")
    print(f"Front/rear zone X: <{zones['front_x']:.3f} / >{zones['rear_x']:.3f}")
    print(f"Roof gap: {has_gap}  coverage={coverage:.3f}  fill_z={zones['roof_fill_z']:.3f}")
    print(f"Curtain Z: {curtain_z:.3f}m (p{cfg['CURTAIN_Z_PERCENTILE']})  "
          f"hull_inset={cfg['WALL_HULL_INSET']*100:.0f}cm  "
          f"stitch_tol={cfg['STITCH_TOLERANCE']*100:.0f}cm")
    print("=" * 65)

    os.makedirs(cfg["OUT_DIR_TUNING"], exist_ok=True)

    # ── STEP 11: Multi-view render ──────────────────────────────────
    print("\n[11] Multi-view render (8 angles)...")
    from PIL import Image, ImageDraw, ImageFont

    render_mesh = copy.deepcopy(mesh_final)
    render_mesh.compute_vertex_normals()
    if not render_mesh.has_vertex_colors():
        render_mesh.paint_uniform_color([0.7, 0.7, 0.7])

    verts_r = np.asarray(render_mesh.vertices)
    center_r = verts_r.mean(axis=0)

    views = [
        ("Front",        [ 0,  1, -0.3], [0, 0, 1]),
        ("Back",         [ 0, -1, -0.3], [0, 0, 1]),
        ("Right",        [ 1,  0, -0.3], [0, 0, 1]),
        ("Left",         [-1,  0, -0.3], [0, 0, 1]),
        ("Top",          [ 0,  0.01,  1], [0, -1, 0]),
        ("Front-Right",  [ 0.7,  0.7, -0.3], [0, 0, 1]),
        ("Front-Left",   [-0.7,  0.7, -0.3], [0, 0, 1]),
        ("Bottom",       [ 0,  0.01, -1], [0,  1, 0]),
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
              f"body={cfg['BODY_VOXEL']*100:.0f}cm  bumper={cfg['BUMPER_VOXEL']*100:.1f}cm  "
              f"taubin={cfg['TAUBIN_ITERS']}  floater={cfg['MIRROR_FLOATER_MAX_DIST']*100:.0f}cm  "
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

    # ── STEP 12: Scatter diagnostic PNG ────────────────────────────
    diag_name = f"{car_name}_{cfg['VERSION']}_diagnostic_{ts}.png"
    diag_path = os.path.join(cfg["OUT_DIR_TUNING"], diag_name)

    title = (f"{cfg['VERSION'].upper()}  {car_name}\n"
             f"body={cfg['BODY_VOXEL']*100:.0f}cm  bumper={cfg['BUMPER_VOXEL']*100:.1f}cm  "
             f"feat={cfg['FEATURE_VOXEL']*100:.1f}cm  taubin={cfg['TAUBIN_ITERS']}  "
             f"mirror_y=[{zones['mirror_y_lo']:.2f},{zones['mirror_y_hi']:.2f}]  "
             f"floater={cfg['MIRROR_FLOATER_MAX_DIST']*100:.0f}cm  "
             f"roof_gap={has_gap}(cov={coverage:.2f})  boundary={n_boundary}")

    _save_diagnostic(
        stages=[
            ("Cleaned PCD",              cleaned),
            ("Thinned cloud (V9)",        thinned),
            ("After roof+bumper patches", meshing_cloud),
            ("Base mesh (Poisson)",       base_mesh),
            ("Final (curtain+repair)",    mesh_final),
        ],
        title=title,
        save_path=diag_path,
    )

    print(f"\nDone.")
    print(f"  Multi-view : {multi_path}")
    print(f"  Diagnostic : {diag_path}")
    return mesh_final


if __name__ == "__main__":
    run_pipeline(CONFIG)

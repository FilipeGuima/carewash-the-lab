"""pipeline_v9.py — Standalone iteration script for car mesh pipeline.

V9 key changes vs V8:
  - Bumper flat-wall fix: replace flat convex-hull patch with a DEPTH-MAP patch.
    * Instead of placing all patch points at a single constant X (= flat wall),
      we compute a per-Y-Z-cell depth from the actual scan (min X for front,
      max X for rear) and place points there.
    * Poisson now sees a curved, scan-faithful bumper surface instead of a
      perfectly flat plane.
    * BUMPER_VOXEL reduced 3 cm → 1.5 cm so the real bumper scan contributes
      more detail in addition to the depth-map patch.
  - Mirror matching fix: loosen mirror floater removal 10 cm → 15 cm max_dist.
    * Over-aggressive removal was deleting valid mirror mesh triangles that
      Poisson reconstructed slightly beyond the cleaned scan boundary.
  - Mirror zone widened: 10%/90% → 12%/88% percentile Y.
    * Captures a larger share of mirror-adjacent scan points at fine 5 mm voxel
      density, improving Poisson detail in the mirror area.

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v9.py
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
from scipy.spatial import cKDTree, Delaunay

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

    # Walls
    Z_FLOOR=0.0,
    WALL_HULL_INSET=0.05,
    FOOTPRINT_Z_MIN=0.8,
    STITCH_TOLERANCE=0.15,

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v9",
)
# ───────────────────────────────────────────────────────────────────────────


def _percentile_feature_zones(
    pts: np.ndarray,
    mirror_lo: float,
    mirror_hi: float,
    front_rear_pct: float,
) -> dict:
    """Compute axis-aligned feature zones from percentile distribution.

    Axis convention assumed:
      X = car length (front bumper to rear bumper)
      Y = car width  (left mirror to right mirror)
      Z = car height (floor to roof)

    Returns a dict of zone boundaries used for adaptive thinning and snapping.
    """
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
    """Thin the cloud with a 4-tier density gradient to avoid hard jumps.

    Tiers (evaluated in priority order):
      1. Mirror zone (Y extremes)           : feature_voxel  (5 mm) — mirror detail
      2. Front/rear bumper (X extremes)     : bumper_voxel   (1.5 cm) — real scan detail
      3. Transition band (15 cm near mirrors): transition_voxel (1.5 cm) — bridges density gap
      4. Body zone (everything else)        : body_voxel     (3 cm) — smooth panels
    """
    pts = np.asarray(cleaned.points)
    y_lo = zones["mirror_y_lo"]
    y_hi = zones["mirror_y_hi"]

    dist_lo = pts[:, 1] - y_lo   # positive = outside mirror (body side)
    dist_hi = y_hi - pts[:, 1]   # positive = outside mirror (body side)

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
    """Remove mirror zone triangles that are far from any actual scan point.

    V9: max_dist raised from 0.10 to 0.15 m — the previous 10 cm threshold
    was too aggressive and removed valid mirror mesh geometry that Poisson
    reconstructed slightly beyond the cleaned scan boundary (e.g. the back
    face of the mirror housing, which the scanner can't reach directly).
    """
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


def _detect_face_gap(
    pts: np.ndarray,
    x_val: float,
    x_band: float,
    grid_res: float,
    coverage_threshold: float,
) -> tuple[bool, float]:
    """Check if the front or rear vertical face has sparse scan coverage."""
    band = pts[(pts[:, 0] >= x_val - x_band) & (pts[:, 0] <= x_val + x_band)]
    if len(band) == 0:
        return True, 0.0
    y_lo, y_hi = np.percentile(pts[:, 1], [5, 95])
    z_lo, z_hi = np.percentile(pts[:, 2], [10, 90])
    y_bins = max(1, int(np.ceil((y_hi - y_lo) / grid_res)))
    z_bins = max(1, int(np.ceil((z_hi - z_lo) / grid_res)))
    yi = np.clip(((band[:, 1] - y_lo) / grid_res).astype(int), 0, y_bins - 1)
    zi = np.clip(((band[:, 2] - z_lo) / grid_res).astype(int), 0, z_bins - 1)
    occupied = len(set(zip(yi, zi)))
    coverage = occupied / (y_bins * z_bins)
    return coverage < coverage_threshold, coverage


def _generate_face_patch(
    pts: np.ndarray,
    fill_x: float,
    normal_x: float,
    grid_res: float = 0.02,
) -> o3d.geometry.PointCloud:
    """Generate a dense flat vertical patch at fill_x to close a front/rear gap."""
    y_lo, y_hi = np.percentile(pts[:, 1], [5, 95])
    z_lo, z_hi = np.percentile(pts[:, 2], [5, 85])

    ys = np.arange(y_lo, y_hi, grid_res)
    zs = np.arange(z_lo, z_hi, grid_res)
    yg, zg = np.meshgrid(ys, zs)
    patch_xyz = np.column_stack([
        np.full(yg.size, fill_x),
        yg.ravel(),
        zg.ravel(),
    ])
    patch_normals = np.zeros_like(patch_xyz)
    patch_normals[:, 0] = normal_x

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(patch_xyz)
    pcd.normals = o3d.utility.Vector3dVector(patch_normals)
    return pcd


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
        band_pts = pts  # fallback

    from scipy.spatial import ConvexHull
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
    """Depth-map bumper patches that follow the actual scan curvature.

    V9 replacement for the flat convex-hull patch in V8.

    For each Y-Z grid cell in the front/rear bumper zone, this function finds
    the ACTUAL outermost X coordinate from the real scan (min X for front,
    max X for rear). The patch is placed at those positions rather than at a
    single constant X, so Poisson sees a curved surface that matches the true
    bumper profile instead of an artificial flat wall.

    Empty cells (no scan coverage) are filled using nearest-neighbour
    interpolation from adjacent cells, maintaining a smooth closed surface.

    depth_inset: pull the patch slightly INWARD (toward car centre) from the
    absolute outermost scan X so the patch overlaps the real scan slightly,
    giving Poisson a closed watertight hint without overriding scan detail.
    """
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

        # Depth map: per Y-Z cell, store the outermost X from the actual scan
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

        # Mark empty cells as NaN
        inf_sentinel = np.inf if is_front else -np.inf
        empty_mask = depth_map == inf_sentinel
        depth_map[empty_mask] = np.nan

        valid_mask = ~np.isnan(depth_map)
        if valid_mask.sum() < 4:
            print(f"    Curved bumper patch {label}: too few valid depth cells, skipping.")
            continue

        # Fill empty cells via nearest-neighbour (distance_transform_edt trick)
        _, nearest_idx = distance_transform_edt(~valid_mask, return_indices=True)
        depth_filled = depth_map[nearest_idx[0], nearest_idx[1]]

        # Apply inset: push patch slightly toward car centre to help Poisson close
        if is_front:
            depth_filled = depth_filled + depth_inset   # front: push X slightly higher (inward)
        else:
            depth_filled = depth_filled - depth_inset   # rear:  push X slightly lower  (inward)

        # Generate patch point cloud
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


def _snap_zone_to_original(
    v_out: np.ndarray,
    zone_mask: np.ndarray,
    v_orig: np.ndarray,
    snap_radius: float,
    blend_width: float,
    tree_orig: cKDTree,
) -> tuple[np.ndarray, int]:
    """Snap vertices in zone_mask to their nearest original-mesh vertex."""
    zone_idx = np.where(zone_mask)[0]
    if len(zone_idx) == 0:
        return v_out, 0

    dists, nearest = tree_orig.query(v_out[zone_idx], k=1)
    snap_ok = dists < snap_radius
    v_out[zone_idx[snap_ok]] = v_orig[nearest[snap_ok]]
    n_snapped = int(snap_ok.sum())

    body_idx = np.where(~zone_mask)[0]
    snapped_pts = v_out[zone_idx[snap_ok]]
    if len(body_idx) > 0 and len(snapped_pts) > 0:
        body_verts = v_out[body_idx]
        finite_body = np.isfinite(body_verts).all(axis=1)
        valid_body_idx = body_idx[finite_body]
        if len(valid_body_idx) > 0:
            tree_zone = cKDTree(snapped_pts)
            body_dists, _ = tree_zone.query(v_out[valid_body_idx], k=1)
            blend_mask = body_dists < blend_width
            if blend_mask.any():
                bi = valid_body_idx[blend_mask]
                bd = body_dists[blend_mask]
                w = 1.0 - (bd / blend_width)
                d2, n2 = tree_orig.query(v_out[bi], k=1)
                v_out[bi] = (w[:, np.newaxis] * v_orig[n2]
                             + (1.0 - w[:, np.newaxis]) * v_out[bi])

    return v_out, n_snapped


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
        pts=np.asarray(cleaned.points),   # use full cleaned PCD for accurate Y-Z silhouette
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

    # ── STEP 4: Light Taubin smooth ─────────────────────────────────
    print(f"\n[4] Light Taubin smooth ({cfg['TAUBIN_ITERS']} iters — artefact clean only)...")
    smoothed = base_mesh.filter_smooth_taubin(
        number_of_iterations=cfg["TAUBIN_ITERS"],
        lambda_filter=cfg["TAUBIN_LAMBDA"],
        mu=cfg["TAUBIN_MU"],
    )
    smoothed.compute_vertex_normals()

    # ── STEP 5: No snap needed ──────────────────────────────────────
    n_mirror = 0
    n_fr = 0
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
    el = [np.linalg.norm(t1 - t0, axis=1), np.linalg.norm(t2 - t1, axis=1),
          np.linalg.norm(t0 - t2, axis=1)]
    spike = areas > np.percentile(areas, 99.5)
    print(f"    Removing {spike.sum():,} spike triangles")
    if spike.sum() > 0:
        smoothed.remove_triangles_by_mask(spike)
        smoothed.remove_unreferenced_vertices()
        smoothed.compute_vertex_normals()
    print(f"    After: {len(smoothed.vertices):,} V, {len(smoothed.triangles):,} T")

    # ── STEP 7: Footprint walls ─────────────────────────────────────
    print("\n[7] Footprint wall extrusion...")
    v_now = np.asarray(smoothed.vertices)
    footprint_mask = (
        (v_now[:, 1] > zones["mirror_y_lo"]) &
        (v_now[:, 1] < zones["mirror_y_hi"]) &
        (v_now[:, 2] > cfg["FOOTPRINT_Z_MIN"])
    )
    n_car_verts = len(smoothed.vertices)
    walled = FootprintWallExtruder.extrude(
        smoothed, z_floor=cfg["Z_FLOOR"], alpha=0.3,
        contour_resolution=0.02, vertex_mask=footprint_mask,
        hull_inset=cfg["WALL_HULL_INSET"], verbose=True,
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

    # ── STEP 10: Export STL ─────────────────────────────────────────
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
            ("Final (walls+repair)",      mesh_final),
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

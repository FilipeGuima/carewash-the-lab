"""pipeline_v18.py — Curtain Approach.

New strategy (simpler than V17):
  1.  Clean the car point cloud.
  2.  Detect "wheel height" — the z-level where the car body starts
      (lowest dense band of the cleaned cloud, above the removed floor).
  3.  Detect missing roof → patch if needed (same logic as V17).
  4.  Poisson-mesh ONLY the upper body (points at z >= wheel_z) + roof patch.
  5.  Bbox-crop the top mesh at wheel_z (clean horizontal cut).
  6.  Build a "curtain" — a vertical quad-shell around the car's XY footprint
      from wheel_z down to z=0, plus a flat floor cap.
  7.  Combine top mesh + curtain → repair → export STL.

Why curtain is better than V17's wall stitching:
  - No complex HC Laplacian / morphing needed — top scan kept as-is.
  - Curtain is constructed once from the clean XY hull — no holes by design.
  - Easier to achieve near-watertight results.
  - Mirrors / features fully preserved inside the Poisson top mesh.

Run:
    python experiments/filipe/pipeline_v18.py
    python experiments/filipe/pipeline_v18.py --cars 0 5 10
    python experiments/filipe/pipeline_v18.py --no-fast
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree, ConvexHull

# ── Path setup ────────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
os.chdir(_HERE)

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG: Dict = dict(
    PCD_DIR="pcd-raw",
    # Subset of car indices (None = all).  Same defaults as V17 for quick tests.
    CARS=[10],
    SKIP_EXISTING=False,

    # ── Roof gap detection (identical to V17) ───────────────────────────────
    ROOF_Z_FRACTION=0.12,
    ROOF_COVERAGE_THRESHOLD=0.40,
    ROOF_GRID_RES=0.05,
    ROOF_SPIKE_TRIM_PCT=99.0,
    ROOF_FILL_PCT=97.0,
    ROOF_PATCH_GRID_RES=0.02,

    # ── Wheel height detection ───────────────────────────────────────────────
    # Percentile of the cleaned-cloud z values used as the curtain attachment
    # height.  The floor is already removed, so the lowest points are the
    # car sills / lower door panels.
    # 8 → roughly bottom of door sills (typically 0.25–0.45 m depending on car)
    WHEEL_Z_PERCENTILE=8,

    # ── Curtain geometry ────────────────────────────────────────────────────
    # Outward buffer applied to the XY concave hull before building the curtain.
    # Small positive value gives a safety margin so the curtain sits just
    # outside the cleaned cloud footprint.
    CURTAIN_HULL_BUFFER=0.05,
    # Vertex spacing along the curtain perimeter (metres).
    CURTAIN_RESOLUTION=0.03,
    # Concave hull ratio [0=convex, 1=very concave].  0.3 gives a good
    # compromise between tight fit and robustness.
    CURTAIN_HULL_RATIO=0.3,
    # Floor height (z=0 = scanner ground level).
    Z_FLOOR=0.0,

    # ── Speed mode ──────────────────────────────────────────────────────────
    # FAST=True  → depth=7, pre-thin, Taubin (seconds per car)
    # FAST=False → depth adaptive, no pre-thin, no smoothing (more accurate)
    FAST=False,
    FAST_POISSON_DEPTH=7,
    FAST_PRE_THIN_VOXEL=0.025,
    FAST_TAUBIN_ITERS=5,

    # Full-quality overrides (FAST=False)
    POISSON_DEPTH=9,
    POISSON_SCALE=1.3,
    POISSON_DENSITY_Q=0.002,
    NORMAL_RADIUS=0.05,
    NORMAL_MAX_NN=60,
    BBOX_CROP_MARGIN=0.02,

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v18",
)

# ── Cleaning parameter sets (identical to V17) ────────────────────────────────
_CLEAN_STANDARD = dict(
    voxel_size=0.004931, ransac_dist=0.036260, stat_nb=15,
    stat_std=3.302141, rad_nb=6, rad_r=0.049533,
    dbscan_eps=0.082469, dbscan_min=31, dbscan_min_cluster=500,
    dbscan_keep_largest_only=False,
    recovery_radius=0.001007, normal_z_thresh=0.766057,
    normal_filter_z_max=0.347346, floor_band_bin_size=0.5,
    floor_band_width=0.08, floor_band_search_max=0.561989,
    z_min=-0.05, z_max=2.0, max_planes=5, min_plane_pts=5000,
)

_CLEAN_LIGHT = {
    **_CLEAN_STANDARD,
    "max_planes": 0,
    "stat_std": 4.0,
    "rad_nb": 4,
    "recovery_radius": 0.002,
}

_CLEAN_VGA = {
    **_CLEAN_STANDARD,
    "voxel_size": 0.003,
    "stat_std": 3.5,
}


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class CarResult:
    """Metrics and file paths for one processed car."""
    car_name: str
    pcd_file: str
    status: str                   # "success" | "failed" | "skipped"
    error: Optional[str] = None
    raw_pts: int = 0
    cleaned_pts: int = 0
    is_prefiltered: bool = False
    is_vga: bool = False
    poisson_depth: int = 0
    wheel_z: float = 0.0
    roof_gap: bool = False
    roof_coverage: float = 0.0
    mesh_vertices: int = 0
    mesh_triangles: int = 0
    boundary_edges: int = 0
    stl_path: Optional[str] = None
    diagnostic_path: Optional[str] = None


# ── Classification helpers (identical to V17) ─────────────────────────────────

def _classify_pcd(filename: str, n_raw_pts: int) -> dict:
    lower = filename.lower()
    return dict(
        is_prefiltered=any(kw in lower for kw in
                           ["gefilterd", "geprojecteerd", "filtered", "projected"]),
        is_vga="vga" in lower,
        is_large=n_raw_pts > 1_000_000,
        is_small=n_raw_pts < 400_000,
    )


def _select_cleaning_params(cls: dict) -> dict:
    if cls["is_prefiltered"]:
        return _CLEAN_LIGHT
    if cls["is_vga"]:
        return _CLEAN_VGA
    return _CLEAN_STANDARD


def _select_poisson_depth(cleaned_pts: int) -> int:
    if cleaned_pts > 200_000:
        return 9
    if cleaned_pts > 80_000:
        return 8
    return 7


# ── Roof gap helpers (identical to V17) ───────────────────────────────────────

def _detect_roof_gap(pts: np.ndarray, cfg: dict) -> Tuple[bool, float]:
    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    z_cut = z_max - (z_max - z_min) * cfg["ROOF_Z_FRACTION"]
    roof = pts[pts[:, 2] > z_cut]
    if len(roof) == 0:
        return True, 0.0
    gr = cfg["ROOF_GRID_RES"]
    x_lo, x_hi = np.percentile(pts[:, 0], [5, 95])
    y_lo, y_hi = np.percentile(pts[:, 1], [5, 95])
    xb = max(1, int(np.ceil((x_hi - x_lo) / gr)))
    yb = max(1, int(np.ceil((y_hi - y_lo) / gr)))
    xi = np.clip(((roof[:, 0] - x_lo) / gr).astype(int), 0, xb - 1)
    yi = np.clip(((roof[:, 1] - y_lo) / gr).astype(int), 0, yb - 1)
    cov = len(set(zip(xi, yi))) / (xb * yb)
    return cov < cfg["ROOF_COVERAGE_THRESHOLD"], cov


def _generate_roof_patch(
    pts: np.ndarray, fill_z: float, spike_z: float, cfg: dict
) -> o3d.geometry.PointCloud:
    from shapely.geometry import MultiPoint
    from matplotlib.path import Path as MplPath

    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    z_lo = z_max - (z_max - z_min) * 0.10
    band = pts[(pts[:, 2] > z_lo) & (pts[:, 2] <= spike_z)]
    if len(band) < 10:
        band = pts

    try:
        h = ConvexHull(band[:, :2])
        hull_2d = band[h.vertices, :2]
    except Exception:
        hull_2d = band[:, :2]

    fp = MultiPoint(hull_2d).convex_hull.buffer(-0.05)
    if fp.is_empty or fp.area <= 0:
        fp = MultiPoint(hull_2d).convex_hull

    coords = np.array(fp.exterior.coords)
    x_lo, y_lo = coords[:, 0].min(), coords[:, 1].min()
    x_hi, y_hi = coords[:, 0].max(), coords[:, 1].max()

    gr = cfg["ROOF_PATCH_GRID_RES"]
    xs = np.arange(x_lo, x_hi, gr)
    ys = np.arange(y_lo, y_hi, gr)
    xg, yg = np.meshgrid(xs, ys)
    gpts = np.column_stack([xg.ravel(), yg.ravel()])
    inside = MplPath(coords).contains_points(gpts)
    gpts = gpts[inside]

    xyz = np.column_stack([gpts, np.full(len(gpts), fill_z)])
    norms = np.zeros_like(xyz)
    norms[:, 2] = 1.0
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.normals = o3d.utility.Vector3dVector(norms)
    return pcd


# ── Wheel height detection ────────────────────────────────────────────────────

def _detect_wheel_height(pts: np.ndarray, cfg: dict) -> float:
    """Return the z-level of the car body bottom (wheel / sill height).

    After floor removal the lowest points in the cleaned cloud correspond to
    the bottom of the door sills / lower panels.  The Nth percentile of z
    gives a robust estimate without being dragged down by stray low points.

    Args:
        pts: Cleaned-cloud point array (N×3).
        cfg: Pipeline config dict.

    Returns:
        wheel_z: The z-height used as the top of the curtain.
    """
    return float(np.percentile(pts[:, 2], cfg["WHEEL_Z_PERCENTILE"]))


# ── Curtain mesh builder ──────────────────────────────────────────────────────

def _build_curtain_mesh(
    pts_xy: np.ndarray,
    wheel_z: float,
    z_floor: float,
    hull_buffer: float,
    resolution: float,
    hull_ratio: float,
) -> o3d.geometry.TriangleMesh:
    """Build a vertical curtain mesh around the car's XY footprint.

    The curtain consists of:
    * **Walls**: a vertical quad-strip from ``wheel_z`` down to ``z_floor``
      following the car's 2-D concave hull.
    * **Floor cap**: a flat polygon at ``z_floor`` closing the bottom.

    Winding order is chosen so outward normals face away from the car on the
    walls and downward on the floor cap.

    Args:
        pts_xy:      (N×2) XY coordinates of the cleaned point cloud.
        wheel_z:     Z height where the curtain attaches to the top mesh.
        z_floor:     Z height of the floor (usually 0.0).
        hull_buffer: Outward offset (metres) applied to the concave hull.
        resolution:  Approximate vertex spacing along the curtain perimeter.
        hull_ratio:  Concave-hull ratio passed to shapely (0=convex,1=very concave).

    Returns:
        An ``open3d.geometry.TriangleMesh`` representing the curtain.
    """
    from shapely.geometry import MultiPoint

    mp = MultiPoint(pts_xy)

    # Compute concave hull (shapely ≥ 2.0) or fall back to convex hull.
    try:
        hull = mp.concave_hull(ratio=hull_ratio)
    except AttributeError:
        hull = mp.convex_hull

    # Apply outward buffer.
    if hull_buffer != 0.0:
        hull = hull.buffer(hull_buffer)

    if hull.is_empty:
        raise ValueError("Curtain hull is empty — check pts_xy or hull_buffer.")

    # Resample the exterior ring at uniform spacing.
    ring = hull.exterior
    total_len = ring.length
    n_pts = max(12, int(total_len / resolution))
    dists = np.linspace(0.0, total_len, n_pts, endpoint=False)
    perimeter = np.array([ring.interpolate(d).coords[0] for d in dists])  # (n, 2)
    n = len(perimeter)

    # ── Build curtain walls ───────────────────────────────────────────────────
    # Shapely exterior rings are CCW (counterclockwise) viewed from above.
    # With the winding [top[i], bot[i], bot[j]] and [top[i], bot[j], top[j]]
    # for a CCW ring, outward normals point away from the hull interior. ✓
    verts_top = np.column_stack(
        [perimeter[:, 0], perimeter[:, 1], np.full(n, wheel_z)]
    )
    verts_bot = np.column_stack(
        [perimeter[:, 0], perimeter[:, 1], np.full(n, z_floor)]
    )
    vertices = np.vstack([verts_top, verts_bot])
    # top ring  → indices  0 .. n-1
    # bottom ring → indices n .. 2n-1

    triangles: List = []
    for i in range(n):
        j = (i + 1) % n
        triangles.append([i,   n + i, n + j])   # outward-facing
        triangles.append([i,   n + j, j      ])  # outward-facing

    # ── Floor cap ─────────────────────────────────────────────────────────────
    # Fan triangulation from the centroid.
    # Winding [ci, bot[j], bot[i]] (CW from above) → normal points DOWN (-Z). ✓
    centroid = np.array(
        [[perimeter[:, 0].mean(), perimeter[:, 1].mean(), z_floor]]
    )
    ci = len(vertices)
    vertices = np.vstack([vertices, centroid])

    for i in range(n):
        j = (i + 1) % n
        triangles.append([ci, n + j, n + i])  # downward-facing floor

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices  = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(np.array(triangles, dtype=np.int32))
    mesh.compute_vertex_normals()
    return mesh


# ── Misc helpers ──────────────────────────────────────────────────────────────

def _count_boundary_edges(mesh: o3d.geometry.TriangleMesh) -> int:
    ec: dict = defaultdict(int)
    for tri in np.asarray(mesh.triangles):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            ec[(min(a, b), max(a, b))] += 1
    return sum(1 for c in ec.values() if c == 1)


def _save_diagnostic(
    stages: list, title: str, save_path: str
) -> None:
    n = len(stages)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=9, fontweight="bold")
    for row, (label, geom) in enumerate(stages):
        pts = (
            np.asarray(geom.points)
            if isinstance(geom, o3d.geometry.PointCloud)
            else np.asarray(geom.vertices)
        )
        if not len(pts):
            continue
        z = pts[:, 2]
        c = plt.cm.viridis((z - z.min()) / max(z.max() - z.min(), 1e-6))
        axes[row][0].scatter(pts[::4, 0], pts[::4, 1], c=c[::4], s=0.3, linewidths=0)
        axes[row][0].set_title(f"{label} — Top (XY)", fontsize=8)
        axes[row][0].set_aspect("equal"); axes[row][0].axis("off")
        axes[row][1].scatter(pts[::4, 1], pts[::4, 2], c=c[::4], s=0.3, linewidths=0)
        axes[row][1].set_title(f"{label} — Side (YZ)", fontsize=8)
        axes[row][1].set_aspect("equal"); axes[row][1].axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"      Diagnostic: {save_path}")


# ── Single-car processor ──────────────────────────────────────────────────────

def _process_single_car(
    pcd_path: str, car_name: str, cfg: dict, ts: str
) -> CarResult:
    """Run the full V18 curtain pipeline on one car.

    Args:
        pcd_path: Absolute path to the raw ``.pcd`` file.
        car_name: Human-readable car identifier used in output filenames.
        cfg:      Full config dict.
        ts:       Timestamp string shared across the batch run.

    Returns:
        A ``CarResult`` dataclass with all metrics and output paths.
    """
    from experiments.filipe.src import CleaningPipeline, PipelineParams
    from experiments.filipe.src import MeshingPipeline, MeshingParams
    from experiments.filipe.src import MeshRepairer

    result = CarResult(
        car_name=car_name, pcd_file=os.path.basename(pcd_path), status="failed"
    )

    # ── 0. Load & classify ────────────────────────────────────────────────────
    print("  [0] Load & classify...")
    raw = o3d.io.read_point_cloud(pcd_path)
    result.raw_pts = len(raw.points)
    if result.raw_pts == 0:
        raise ValueError("Empty point cloud.")
    print(f"      Raw: {result.raw_pts:,} pts")

    cls = _classify_pcd(os.path.basename(pcd_path), result.raw_pts)
    result.is_prefiltered = cls["is_prefiltered"]
    result.is_vga         = cls["is_vga"]
    tags = [k for k, v in cls.items() if v] or ["standard"]
    print(f"      Classification: {', '.join(tags)}")

    # ── 1. Clean ──────────────────────────────────────────────────────────────
    print("  [1] Cleaning...")
    cp_dict  = _select_cleaning_params(cls)
    clean_result = CleaningPipeline().run(raw, PipelineParams(**cp_dict))
    cleaned  = clean_result.cleaned_cloud
    result.cleaned_pts = len(cleaned.points)
    if result.cleaned_pts < 1000:
        raise ValueError(f"Only {result.cleaned_pts} pts after cleaning.")
    print(f"      Cleaned: {result.cleaned_pts:,} pts "
          f"(removed {result.raw_pts - result.cleaned_pts:,})")
    pts_clean = np.asarray(cleaned.points)

    # ── 2. Detect wheel height ────────────────────────────────────────────────
    print("  [2] Detect wheel height...")
    wheel_z = _detect_wheel_height(pts_clean, cfg)
    result.wheel_z = wheel_z
    print(f"      wheel_z = {wheel_z:.3f} m  "
          f"(z{cfg['WHEEL_Z_PERCENTILE']}th percentile of cleaned cloud)")

    # ── 3. Roof gap detection & patching ──────────────────────────────────────
    print("  [3] Roof gap detection...")
    spike_z    = float(np.percentile(pts_clean[:, 2], cfg["ROOF_SPIKE_TRIM_PCT"]))
    spike_mask = pts_clean[:, 2] <= spike_z
    n_spikes   = int((~spike_mask).sum())
    if n_spikes > 0:
        trimmed_pcd = cleaned.select_by_index(np.where(spike_mask)[0])
        print(f"      Trimmed {n_spikes:,} spike pts above Z={spike_z:.3f} m")
    else:
        trimmed_pcd = cleaned

    pts_trimmed = np.asarray(trimmed_pcd.points)
    has_gap, coverage = _detect_roof_gap(pts_trimmed, cfg)
    result.roof_gap      = has_gap
    result.roof_coverage = coverage
    fill_z = float(np.percentile(pts_trimmed[:, 2], cfg["ROOF_FILL_PCT"]))
    print(f"      Coverage: {coverage:.3f}  Gap: {has_gap}  fill_z: {fill_z:.3f} m")

    # ── 4. Build meshing cloud (FULL cloud + roof patch) ─────────────────────
    # IMPORTANT: always feed the FULL cleaned cloud into Poisson, not just the
    # upper body.  Poisson is an implicit surface reconstructor — without side
    # points it has no boundary constraints and freely expands the surface far
    # outside the car's actual footprint (the "unconstrained fan" artefact
    # visible when only upper-body points are used).  The crop at wheel_z in
    # step 9 removes the lower half; the curtain then fills in below.
    print("  [4] Build meshing cloud (full cloud + roof patch)...")
    meshing_cloud = trimmed_pcd
    if has_gap:
        roof_patch = _generate_roof_patch(pts_trimmed, fill_z, spike_z, cfg)
        n_before   = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + roof_patch
        print(f"      Roof patch added: {n_before:,} + {len(roof_patch.points):,} "
              f"= {len(meshing_cloud.points):,}")
    else:
        print("      No roof gap.")

    # ── 5. Pre-thin for Poisson (FAST mode) ──────────────────────────────────
    fast = cfg.get("FAST", False)
    if fast:
        voxel = cfg["FAST_PRE_THIN_VOXEL"]
        thinned = meshing_cloud.voxel_down_sample(voxel)
        print(f"  [5] Pre-thin: {len(meshing_cloud.points):,} → "
              f"{len(thinned.points):,} pts  (voxel={voxel} m)")
        meshing_cloud = thinned

    # ── 6. Poisson reconstruction (full cloud) ────────────────────────────────
    depth = (
        cfg["FAST_POISSON_DEPTH"]
        if fast
        else _select_poisson_depth(result.cleaned_pts)
    )
    result.poisson_depth = depth
    print(f"  [6] Poisson  depth={depth}  ({'FAST' if fast else 'FULL'})  "
          f"({len(meshing_cloud.points):,} pts)...")

    mesh_params = MeshingParams(
        poisson_depth=depth,
        poisson_scale=cfg["POISSON_SCALE"],
        density_quantile=cfg["POISSON_DENSITY_Q"],
        normal_radius=cfg["NORMAL_RADIUS"],
        normal_max_nn=cfg["NORMAL_MAX_NN"],
        bbox_crop_margin=cfg["BBOX_CROP_MARGIN"],
        fill_holes=False,   # lower half will be replaced by the curtain
    )
    mesh_result = MeshingPipeline().run(meshing_cloud, mesh_params)
    top_mesh = mesh_result.mesh
    print(f"      Raw Poisson: {len(top_mesh.vertices):,} V, "
          f"{len(top_mesh.triangles):,} T")

    # ── 7. Optional: Taubin smooth (FAST mode) ────────────────────────────────
    if fast and cfg["FAST_TAUBIN_ITERS"] > 0:
        iters = cfg["FAST_TAUBIN_ITERS"]
        print(f"  [7] Taubin smooth ({iters} iters)...")
        top_mesh = top_mesh.filter_smooth_taubin(
            number_of_iterations=iters, lambda_filter=0.5, mu=-0.53
        )
        top_mesh.compute_vertex_normals()

    # ── 8. Spike removal ──────────────────────────────────────────────────────
    print("  [8] Spike removal...")
    top_mesh.compute_triangle_normals()
    tv = np.asarray(top_mesh.vertices)
    ti = np.asarray(top_mesh.triangles)
    if len(ti) > 0:
        t0, t1, t2 = tv[ti[:, 0]], tv[ti[:, 1]], tv[ti[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(t1 - t0, t2 - t0), axis=1)
        spike_mask_t = areas > np.percentile(areas, 99.5)
        if spike_mask_t.sum() > 0:
            top_mesh.remove_triangles_by_mask(spike_mask_t)
            top_mesh.remove_unreferenced_vertices()
            top_mesh.compute_vertex_normals()
        print(f"      Removed {spike_mask_t.sum():,} spikes → "
              f"{len(top_mesh.vertices):,} V, {len(top_mesh.triangles):,} T")

    # ── 9. Crop top mesh at wheel_z (clean horizontal cut) ───────────────────
    print(f"  [9] Crop top mesh at wheel_z={wheel_z:.3f} m...")
    bbox_full  = top_mesh.get_axis_aligned_bounding_box()
    min_bound  = bbox_full.min_bound.copy()
    min_bound[2] = wheel_z
    bbox_upper = o3d.geometry.AxisAlignedBoundingBox(min_bound, bbox_full.max_bound)
    top_mesh   = top_mesh.crop(bbox_upper)
    top_mesh.compute_vertex_normals()
    print(f"      After crop: {len(top_mesh.vertices):,} V, "
          f"{len(top_mesh.triangles):,} T")

    # ── 10. Build curtain mesh ────────────────────────────────────────────────
    print("  [10] Build curtain mesh...")
    curtain_mesh = _build_curtain_mesh(
        pts_xy       = pts_clean[:, :2],
        wheel_z      = wheel_z,
        z_floor      = cfg["Z_FLOOR"],
        hull_buffer  = cfg["CURTAIN_HULL_BUFFER"],
        resolution   = cfg["CURTAIN_RESOLUTION"],
        hull_ratio   = cfg["CURTAIN_HULL_RATIO"],
    )
    print(f"      Curtain: {len(curtain_mesh.vertices):,} V, "
          f"{len(curtain_mesh.triangles):,} T")

    # ── 11. Combine top mesh + curtain ────────────────────────────────────────
    print("  [11] Combine top mesh + curtain...")
    combined = top_mesh + curtain_mesh
    combined.compute_vertex_normals()
    print(f"      Combined: {len(combined.vertices):,} V, "
          f"{len(combined.triangles):,} T")

    # ── 12. Repair ────────────────────────────────────────────────────────────
    print("  [12] Repair...")
    mesh_final = MeshRepairer.repair(
        combined, fill_holes=True, fix_normals=True, verbose=True
    )

    result.mesh_vertices  = len(mesh_final.vertices)
    result.mesh_triangles = len(mesh_final.triangles)
    result.boundary_edges = _count_boundary_edges(mesh_final)
    print(f"      Final: {result.mesh_vertices:,} V  {result.mesh_triangles:,} T  "
          f"boundary={result.boundary_edges}")

    # ── 13. Export STL ────────────────────────────────────────────────────────
    safe     = car_name.replace(" ", "_").replace("/", "-")
    stl_name = f"{safe}_{cfg['VERSION']}_{ts}.stl"
    stl_path = os.path.join(cfg["OUT_DIR_MESHES"], stl_name)
    os.makedirs(cfg["OUT_DIR_MESHES"], exist_ok=True)
    o3d.io.write_triangle_mesh(stl_path, mesh_final, write_ascii=False)
    result.stl_path = stl_path
    print(f"  [13] STL: {stl_path}")

    # ── 14. Diagnostic scatter plot ───────────────────────────────────────────
    os.makedirs(cfg["OUT_DIR_TUNING"], exist_ok=True)
    diag_path = os.path.join(
        cfg["OUT_DIR_TUNING"], f"{safe}_{cfg['VERSION']}_diagnostic_{ts}.png"
    )
    _save_diagnostic(
        stages=[
            ("Cleaned PCD (full)",            cleaned),
            (f"Meshing cloud (full+patch)",    meshing_cloud),
            (f"Top mesh (Poisson, crop z≥{wheel_z:.2f}m)", top_mesh),
            ("Curtain mesh",                  curtain_mesh),
            ("Final (top+curtain)",           mesh_final),
        ],
        title=(
            f"{cfg['VERSION'].upper()}  {car_name}  depth={depth}  "
            f"wheel_z={wheel_z:.3f}m  gap={has_gap}(cov={coverage:.2f})  "
            f"boundary={result.boundary_edges}"
        ),
        save_path=diag_path,
    )
    result.diagnostic_path = diag_path
    result.status = "success"
    return result


# ── Batch summary ──────────────────────────────────────────────────────────────

def _save_batch_summary(
    results: List[CarResult], cfg: dict, ts: str
) -> None:
    """Write JSON metrics file for the batch run."""
    os.makedirs(cfg["OUT_DIR_TUNING"], exist_ok=True)
    data = {
        "run_timestamp": ts,
        "version": cfg["VERSION"],
        "total":   len(results),
        "success": sum(1 for r in results if r.status == "success"),
        "failed":  sum(1 for r in results if r.status == "failed"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "results": [asdict(r) for r in results],
    }
    json_path = os.path.join(
        cfg["OUT_DIR_TUNING"], f"batch_{cfg['VERSION']}_{ts}.json"
    )
    Path(json_path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  Summary JSON: {json_path}")


# ── Batch runner ──────────────────────────────────────────────────────────────

def run_batch(
    cfg: dict, car_indices: Optional[List[int]] = None
) -> List[CarResult]:
    """Process all (or selected) PCD files through the V18 curtain pipeline.

    Args:
        cfg:         Full config dict.
        car_indices: Override list of file indices (overrides cfg["CARS"]).

    Returns:
        List of ``CarResult``, one per car attempted.
    """
    pcd_files = sorted(f for f in os.listdir(cfg["PCD_DIR"]) if f.endswith(".pcd"))
    indices   = car_indices or cfg.get("CARS") or list(range(len(pcd_files)))
    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 70)
    print(f"Pipeline {cfg['VERSION'].upper()} — Curtain Approach — Batch Mode")
    print(f"  {len(indices)} / {len(pcd_files)} cars  ts={ts}")
    print(f"  FAST={cfg['FAST']}  wheel_z_pct={cfg['WHEEL_Z_PERCENTILE']}"
          f"  hull_buffer={cfg['CURTAIN_HULL_BUFFER']}m")
    print("=" * 70)

    results: List[CarResult] = []

    for run_i, file_idx in enumerate(indices):
        if file_idx >= len(pcd_files):
            print(f"\n[{run_i+1}/{len(indices)}] Index {file_idx} out of range — skip")
            continue

        fname    = pcd_files[file_idx]
        car_name = fname.replace(".pcd", "")
        pcd_path = os.path.join(cfg["PCD_DIR"], fname)

        print(f"\n{'='*70}")
        print(f"[{run_i+1}/{len(indices)}]  [{file_idx}]  {car_name}")
        print(f"{'='*70}")

        if cfg.get("SKIP_EXISTING"):
            safe = car_name.replace(" ", "_").replace("/", "-")
            existing = [
                f for f in os.listdir(cfg["OUT_DIR_MESHES"])
                if f.startswith(safe + f"_{cfg['VERSION']}_") and f.endswith(".stl")
            ]
            if existing:
                print(f"  SKIP — STL exists: {existing[0]}")
                results.append(CarResult(
                    car_name=car_name, pcd_file=fname, status="skipped",
                    stl_path=os.path.join(cfg["OUT_DIR_MESHES"], existing[0]),
                ))
                continue

        try:
            r = _process_single_car(pcd_path, car_name, cfg, ts)
            results.append(r)
            print(f"\n  SUCCESS  V={r.mesh_vertices:,}  T={r.mesh_triangles:,}  "
                  f"boundary={r.boundary_edges}  wheel_z={r.wheel_z:.3f}m")
        except Exception:
            err = traceback.format_exc()
            print(f"\n  FAILED:\n{err}")
            results.append(CarResult(
                car_name=car_name, pcd_file=fname, status="failed", error=err,
            ))

    n_ok   = sum(1 for r in results if r.status == "success")
    n_err  = sum(1 for r in results if r.status == "failed")
    n_skip = sum(1 for r in results if r.status == "skipped")

    print(f"\n{'='*70}")
    print(f"BATCH DONE  success={n_ok}  failed={n_err}  skipped={n_skip}")
    print(f"{'='*70}")

    if n_err:
        print("\nFailed cars:")
        for r in results:
            if r.status == "failed":
                print(f"  • {r.car_name}")
                print(f"    {(r.error or '').splitlines()[-1]}")

    _save_batch_summary(results, cfg, ts)
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Pipeline V18 — Curtain Approach — multi-car batch"
    )
    ap.add_argument(
        "--cars", nargs="*", type=int, default=None,
        help="Car file indices to process (default: CARS list in CONFIG)",
    )
    ap.add_argument(
        "--all", action="store_true",
        help="Process all PCD files in pcd-raw/",
    )
    ap.add_argument(
        "--skip-existing", action="store_true",
        help="Skip cars whose v18 STL already exists",
    )
    ap.add_argument(
        "--no-fast", action="store_true",
        help="Disable FAST mode — use full Poisson depth + no pre-thin",
    )
    ap.add_argument(
        "--wheel-pct", type=float, default=None,
        help="Override WHEEL_Z_PERCENTILE (e.g. 5, 10, 15)",
    )
    ap.add_argument(
        "--hull-buffer", type=float, default=None,
        help="Override CURTAIN_HULL_BUFFER in metres (e.g. 0.05)",
    )
    args = ap.parse_args()

    cfg = dict(CONFIG)
    if args.skip_existing:
        cfg["SKIP_EXISTING"] = True
    if args.no_fast:
        cfg["FAST"] = False
    if args.wheel_pct is not None:
        cfg["WHEEL_Z_PERCENTILE"] = args.wheel_pct
    if args.hull_buffer is not None:
        cfg["CURTAIN_HULL_BUFFER"] = args.hull_buffer

    car_indices = None
    if args.all:
        car_indices = None  # run_batch handles None → all files
        cfg["CARS"] = None
    elif args.cars is not None:
        car_indices = args.cars

    run_batch(cfg, car_indices=car_indices)

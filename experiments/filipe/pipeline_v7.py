"""pipeline_v7.py — Standalone iteration script for car mesh pipeline.

V7 key changes vs V6 (notebook Cell 6):
  - Percentile-based dynamic feature zone detection (mirrors, front/rear protrusions)
    instead of hardcoded MIRROR_Y_PCT. Adapts to any car size/sensor position.
  - Improved roof patch: trim top-spike points (99th pct Z cutoff) BEFORE meshing,
    then fill at 95th-percentile height. More robust than using z_max.
  - Front/rear protection zones for bull bars, tow hitches, front grilles.
  - Diagnostic PNG saved automatically after each run.

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v7.py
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

    # Roof patch improvement: trim spikes then fill at stable roof height
    # Rule: ROOF_SPIKE_TRIM_PCT > ROOF_FILL_PCT (trim first, fill just below)
    ROOF_SPIKE_TRIM_PCT=99.0,       # remove scan points above this Z percentile
    ROOF_FILL_PCT=97.0,             # generate flat patch at this Z percentile height

    # Meshing
    POISSON_DEPTH=9,
    POISSON_SCALE=1.3,
    POISSON_DENSITY_Q=0.002,
    NORMAL_RADIUS=0.05,
    NORMAL_MAX_NN=60,

    # Post-processing
    DECIMATE_TARGET=50_000,         # target triangle count after decimation
    TAUBIN_ITERS=100,               # Taubin smoothing iterations
    TAUBIN_LAMBDA=0.5,
    TAUBIN_MU=-0.53,

    # Dynamic feature zones (percentiles of point cloud Y and Z distributions)
    # Mirrors: outermost N% of Y extent → snap back to original scan
    MIRROR_Y_PCT_LO=10.0,           # Y below this percentile = left mirror zone
    MIRROR_Y_PCT_HI=90.0,           # Y above this percentile = right mirror zone
    MIRROR_SNAP_RADIUS=0.15,        # max snap distance (m)

    # Front/rear protection: outermost N% of X extent → keep original detail
    # X = length axis (front bumper to rear bumper) for bull bars, tow hitch, grille
    FRONT_REAR_X_PCT=8.0,           # X below 8th or above 92nd pct = front/rear zone
    FRONT_REAR_SNAP_RADIUS=0.12,

    # Blend transition width around feature zones
    BLEND_WIDTH=0.10,               # metres of gradual transition

    # Walls
    Z_FLOOR=0.0,
    WALL_HULL_INSET=0.05,
    FOOTPRINT_Z_MIN=0.8,            # only use verts above this Z for footprint hull
    STITCH_TOLERANCE=0.15,

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v7",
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

    Returns a dict of zone boundaries used for feature snapping.
    """
    # Mirrors: Y-axis extremes (left/right sides)
    y_lo = float(np.percentile(pts[:, 1], mirror_lo))
    y_hi = float(np.percentile(pts[:, 1], mirror_hi))
    # Front/rear protrusions: X-axis extremes
    x_front = float(np.percentile(pts[:, 0], front_rear_pct))
    x_rear  = float(np.percentile(pts[:, 0], 100.0 - front_rear_pct))
    z_roof = float(np.percentile(pts[:, 2], CONFIG["ROOF_FILL_PCT"]))
    z_top_spike = float(np.percentile(pts[:, 2], CONFIG["ROOF_SPIKE_TRIM_PCT"]))
    return dict(
        mirror_y_lo=y_lo,
        mirror_y_hi=y_hi,
        front_x=x_front,   # X below this → front bumper / bull bar zone
        rear_x=x_rear,     # X above this → rear tow hitch zone
        roof_fill_z=z_roof,
        roof_spike_z=z_top_spike,
    )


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
    grid_res: float = 0.04,
    z_band_frac: float = 0.15,
) -> o3d.geometry.PointCloud:
    """Generate a dense flat roof patch at fill_z height.

    Strategy (V7):
      1. Use points in top z_band_frac of car (below spike_z cutoff).
      2. Build 2D convex hull of those points.
      3. Fill with grid at fill_z height, pointing up (+Z normals).
    """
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

    # Inset 5 cm to avoid overlap with existing scan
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

    # Dense grid
    xs = np.arange(x_lo, x_hi, grid_res)
    ys = np.arange(y_lo, y_hi, grid_res)
    xg, yg = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([xg.ravel(), yg.ravel()])
    inside = poly_path.contains_points(grid_pts)
    grid_pts = grid_pts[inside]

    patch_xyz = np.column_stack([grid_pts, np.full(len(grid_pts), fill_z)])
    patch_normals = np.zeros_like(patch_xyz)
    patch_normals[:, 2] = 1.0  # upward normals

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(patch_xyz)
    pcd.normals = o3d.utility.Vector3dVector(patch_normals)
    return pcd


def _snap_zone_to_original(
    v_out: np.ndarray,
    zone_mask: np.ndarray,
    v_orig: np.ndarray,
    snap_radius: float,
    blend_width: float,
    tree_orig: cKDTree,
) -> tuple[np.ndarray, int]:
    """Snap vertices in zone_mask to their nearest original-mesh vertex.

    Returns updated vertex array and number of snapped vertices.
    """
    zone_idx = np.where(zone_mask)[0]
    if len(zone_idx) == 0:
        return v_out, 0

    dists, nearest = tree_orig.query(v_out[zone_idx], k=1)
    snap_ok = dists < snap_radius
    v_out[zone_idx[snap_ok]] = v_orig[nearest[snap_ok]]
    n_snapped = int(snap_ok.sum())

    # Blend transition into body zone
    body_idx = np.where(~zone_mask)[0]
    snapped_pts = v_out[zone_idx[snap_ok]]
    if len(body_idx) > 0 and len(snapped_pts) > 0:
        # Only use body verts that are finite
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
                w = 1.0 - (bd / blend_width)  # 1 = near zone, 0 = far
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
    """Render top-down and side views for each stage into a grid PNG.

    Each stage produces 2 subplots (top / side) using scatter from vertex XY/XZ.
    """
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

        # Top-down (XY)
        ax_top = axes[row][0]
        ax_top.scatter(pts[::4, 0], pts[::4, 1], c=c[::4], s=0.3, linewidths=0)
        ax_top.set_title(f"{label} — Top (X vs Y)", fontsize=9)
        ax_top.set_aspect("equal")
        ax_top.axis("off")

        # Side (YZ)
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

    # ── STEP 2: Roof gap detection & patching ───────────────────────
    print("\n[2] Roof gap detection & patching...")

    # First: trim spike points above 99th pct Z so they don't conflict
    # with the roof patch during Poisson reconstruction.
    spike_z = zones["roof_spike_z"]
    spike_mask = pts_clean[:, 2] <= spike_z
    n_spikes = int((~spike_mask).sum())
    if n_spikes > 0:
        trimmed_pcd = o3d.geometry.PointCloud()
        trimmed_pcd.points = o3d.utility.Vector3dVector(pts_clean[spike_mask])
        if cleaned.has_normals():
            norms = np.asarray(cleaned.normals)
            trimmed_pcd.normals = o3d.utility.Vector3dVector(norms[spike_mask])
        print(f"    Trimmed {n_spikes:,} spike points above Z={spike_z:.3f}m")
    else:
        trimmed_pcd = cleaned
        print(f"    No spike points above Z={spike_z:.3f}m")

    pts_trimmed = np.asarray(trimmed_pcd.points)

    # Detect gap on the trimmed cloud (z_max is now clean)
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
        print(f"    Generating roof patch at Z={fill_z:.3f}m...")
        roof_patch = _generate_roof_patch(
            pts_trimmed,
            fill_z=fill_z,
            spike_z=spike_z,
        )
        n_before = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + roof_patch
        print(f"    Merged roof patch: {n_before:,} + {len(roof_patch.points):,} "
              f"= {len(meshing_cloud.points):,} pts")
    else:
        print("    No roof gap — using trimmed cloud directly.")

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

    # ── STEP 4: Decimate ────────────────────────────────────────────
    print(f"\n[4] Quadric decimation ({cfg['DECIMATE_TARGET']:,} triangles)...")
    decimated = base_mesh.simplify_quadric_decimation(
        target_number_of_triangles=cfg["DECIMATE_TARGET"]
    )
    decimated.compute_vertex_normals()
    print(f"    Result: {len(decimated.vertices):,} V, {len(decimated.triangles):,} T")

    # ── STEP 5: Taubin smoothing ────────────────────────────────────
    print(f"\n[5] Taubin smoothing ({cfg['TAUBIN_ITERS']} iters)...")
    smoothed = decimated.filter_smooth_taubin(
        number_of_iterations=cfg["TAUBIN_ITERS"],
        lambda_filter=cfg["TAUBIN_LAMBDA"],
        mu=cfg["TAUBIN_MU"],
    )
    smoothed.compute_vertex_normals()

    # ── STEP 6: Restore feature zones from original mesh ───────────
    print("\n[6] Restoring feature zones (mirrors + front/rear)...")
    v_orig = np.asarray(base_mesh.vertices)
    tree_orig = cKDTree(v_orig)
    v_out = np.asarray(smoothed.vertices).copy()

    # Mirror zones (left + right Y extremes)
    mirror_mask = (
        (v_out[:, 1] <= zones["mirror_y_lo"]) |
        (v_out[:, 1] >= zones["mirror_y_hi"])
    )
    v_out, n_mirror = _snap_zone_to_original(
        v_out, mirror_mask, v_orig,
        cfg["MIRROR_SNAP_RADIUS"], cfg["BLEND_WIDTH"], tree_orig,
    )
    print(f"    Mirror snapped: {n_mirror:,} / {mirror_mask.sum():,} verts")

    # Front/rear zones on X axis (bull bar, tow hitch, front grille)
    fr_mask = (
        (v_out[:, 0] <= zones["front_x"]) |
        (v_out[:, 0] >= zones["rear_x"])
    ) & ~mirror_mask  # don't double-snap corner verts already handled by mirrors
    v_out, n_fr = _snap_zone_to_original(
        v_out, fr_mask, v_orig,
        cfg["FRONT_REAR_SNAP_RADIUS"], cfg["BLEND_WIDTH"], tree_orig,
    )
    print(f"    Front/rear snapped: {n_fr:,} / {fr_mask.sum():,} verts")

    smoothed.vertices = o3d.utility.Vector3dVector(v_out)
    smoothed.compute_vertex_normals()

    # ── STEP 7: Spike removal ───────────────────────────────────────
    print("\n[7] Spike removal...")
    smoothed.compute_triangle_normals()
    tv = np.asarray(smoothed.vertices)
    ti = np.asarray(smoothed.triangles)
    t0, t1, t2 = tv[ti[:, 0]], tv[ti[:, 1]], tv[ti[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(t1 - t0, t2 - t0), axis=1)
    el = [np.linalg.norm(t1 - t0, axis=1), np.linalg.norm(t2 - t1, axis=1),
          np.linalg.norm(t0 - t2, axis=1)]
    aspect = np.maximum(el[0], np.maximum(el[1], el[2])) / np.clip(
        np.minimum(el[0], np.minimum(el[1], el[2])), 1e-10, None)
    spike = (areas > np.percentile(areas, 99.5)) | (aspect > 50.0)
    print(f"    Removing {spike.sum():,} spike triangles")
    if spike.sum() > 0:
        smoothed.remove_triangles_by_mask(spike)
        smoothed.remove_unreferenced_vertices()
        smoothed.compute_vertex_normals()
    print(f"    After: {len(smoothed.vertices):,} V, {len(smoothed.triangles):,} T")

    # ── STEP 8: Footprint walls ─────────────────────────────────────
    print("\n[8] Footprint wall extrusion...")
    v_now = np.asarray(smoothed.vertices)
    bb_lo, bb_hi = v_now.min(axis=0), v_now.max(axis=0)
    # Exclude mirror/feature verts from footprint — walls follow body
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

    # ── STEP 9: Wall stitching ──────────────────────────────────────
    print("\n[9] Wall stitching...")
    stitched = WallStitcher.stitch(
        walled, n_car_verts=n_car_verts, n_contour=n_contour,
        snap_tolerance=cfg["STITCH_TOLERANCE"], verbose=True,
    )

    # ── STEP 10: Mesh repair ────────────────────────────────────────
    print("\n[10] Mesh repair...")
    mesh_final = MeshRepairer.repair(stitched, fill_holes=True,
                                     fix_normals=True, verbose=True)

    # ── STEP 11: Export STL ─────────────────────────────────────────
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
    print(f"Decimate={cfg['DECIMATE_TARGET']:,}  Taubin={cfg['TAUBIN_ITERS']}")
    print(f"Mirror zone Y: [{zones['mirror_y_lo']:.3f}, {zones['mirror_y_hi']:.3f}]  "
          f"snapped={n_mirror:,}")
    print(f"Front/rear zone X: <{zones['front_x']:.3f} / >{zones['rear_x']:.3f}  "
          f"snapped={n_fr:,}")
    print(f"Roof gap: {has_gap}  coverage={coverage:.3f}  fill_z={zones['roof_fill_z']:.3f}")
    print("=" * 65)

    os.makedirs(cfg["OUT_DIR_TUNING"], exist_ok=True)

    # ── STEP 12: Multi-view render (matches notebook Cell 7) ───────
    print("\n[12] Multi-view render (8 angles)...")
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

    # Single Visualizer kept open for all captures — changing camera between shots.
    # This avoids the headless reinitialisation failure on Windows when
    # create_window() is called multiple times in one process.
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
              f"decimate={cfg['DECIMATE_TARGET']:,}  taubin={cfg['TAUBIN_ITERS']}  "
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

    # ── STEP 13: Save scatter diagnostic PNG ───────────────────────
    diag_name = f"{car_name}_{cfg['VERSION']}_diagnostic_{ts}.png"
    diag_path = os.path.join(cfg["OUT_DIR_TUNING"], diag_name)

    title = (f"{cfg['VERSION'].upper()}  {car_name}\n"
             f"decimate={cfg['DECIMATE_TARGET']:,}  taubin={cfg['TAUBIN_ITERS']}  "
             f"mirror_y=[{zones['mirror_y_lo']:.2f},{zones['mirror_y_hi']:.2f}]  "
             f"front/rear_x=[{zones['front_x']:.2f},{zones['rear_x']:.2f}]  "
             f"roof_gap={has_gap} (cov={coverage:.2f})  boundary={n_boundary}")

    _save_diagnostic(
        stages=[
            ("Cleaned PCD",          cleaned),
            ("After roof patch",     meshing_cloud),
            ("Base mesh (Poisson)", base_mesh),
            ("Decimated + smoothed", smoothed),
            ("Final (walls+repair)", mesh_final),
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

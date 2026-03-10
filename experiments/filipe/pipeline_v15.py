"""pipeline_v15.py — Standalone iteration script for car mesh pipeline.

V15 — BACK TO BASICS: V7 foundation + V12 HC Laplacian.

V13/V14 with pymeshlab Two-Step Smoothing was a regression — it created
spike/fan artifacts and distorted geometry. The bilateral normal filter
is not suited for this mesh topology.

V15 takes the two things that ACTUALLY WORKED:
  1. V7's proven pipeline: Full Poisson → Decimate 50k → Walls → Repair
  2. V12's HC Laplacian with pinned vertices (the ONLY genuine improvement)

And combines them WITHOUT any pymeshlab. Simple and effective:
  - Poisson depth=9 (full density)
  - Decimate to 50k triangles
  - HC Laplacian smoothing with mirrors/bumpers PINNED (trimesh)
  - Snap pinned features to original Poisson mesh (from V7, for extra fidelity)
  - Walls + stitch + repair + export

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v15.py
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
from scipy.spatial import cKDTree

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
    PICK=10,

    # Roof gap detection
    ROOF_Z_FRACTION=0.12,
    ROOF_COVERAGE_THRESHOLD=0.40,
    ROOF_GRID_RES=0.05,

    # Roof patch
    ROOF_SPIKE_TRIM_PCT=99.0,
    ROOF_FILL_PCT=97.0,
    ROOF_PATCH_GRID_RES=0.02,

    # Meshing (Poisson on FULL cloud — V7 defaults)
    POISSON_DEPTH=9,
    POISSON_SCALE=1.3,
    POISSON_DENSITY_Q=0.002,         # V7 default — keeps full mesh coverage
    NORMAL_RADIUS=0.05,
    NORMAL_MAX_NN=60,

    # Decimation — V7 level
    DECIMATE_TARGET=50_000,

    # HC Laplacian smoothing (trimesh) — from V12, the ONLY real improvement
    HC_ALPHA=0.1,                    # shrinkage control
    HC_BETA=0.7,                     # aggressiveness
    HC_ITERATIONS=30,                # more iterations than V12 (20) since this is
                                     # now the ONLY smoothing pass (no Two-Step)

    # Feature zones (pinned during HC Laplacian)
    MIRROR_Y_PCT_LO=10.0,
    MIRROR_Y_PCT_HI=90.0,
    FRONT_REAR_X_PCT=8.0,

    # Mirror snap — from V7, restores feature fidelity after smoothing
    SNAP_BLEND_WIDTH=0.10,           # transition zone width around feature boundary

    # Walls
    Z_FLOOR=0.0,
    WALL_HULL_INSET=0.05,
    FOOTPRINT_Z_MIN=0.8,
    STITCH_TOLERANCE=0.15,

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v15",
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


def _detect_roof_gap(
    pts: np.ndarray,
    z_fraction: float,
    coverage_threshold: float,
    grid_res: float,
) -> tuple[bool, float]:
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
    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    z_band_lo = z_max - (z_max - z_min) * z_band_frac
    band_mask = (pts[:, 2] > z_band_lo) & (pts[:, 2] <= spike_z)
    band_pts = pts[band_mask]
    if len(band_pts) < 10:
        band_pts = pts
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


def _o3d_to_trimesh(mesh: o3d.geometry.TriangleMesh):
    """Convert Open3D TriangleMesh to trimesh.Trimesh."""
    import trimesh
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _trimesh_to_o3d(tm) -> o3d.geometry.TriangleMesh:
    """Convert trimesh.Trimesh to Open3D TriangleMesh."""
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(tm.vertices)
    mesh.triangles = o3d.utility.Vector3iVector(tm.faces)
    mesh.compute_vertex_normals()
    return mesh


def _smooth_with_pinned_features(
    mesh: o3d.geometry.TriangleMesh,
    zones: dict,
    alpha: float = 0.1,
    beta: float = 0.7,
    iterations: int = 30,
) -> o3d.geometry.TriangleMesh:
    """HC Laplacian smoothing with mirror + bumper vertices PINNED.

    Uses trimesh's filter_humphrey with a custom Laplacian operator where
    feature-zone vertices are pinned (frozen). The Laplacian naturally creates
    gradual transitions between pinned and free regions.
    """
    from trimesh.smoothing import filter_humphrey, laplacian_calculation

    tm = _o3d_to_trimesh(mesh)
    verts = tm.vertices

    # Identify feature vertices to PIN
    mirror_mask = (
        (verts[:, 1] <= zones["mirror_y_lo"]) |
        (verts[:, 1] >= zones["mirror_y_hi"])
    )
    bumper_mask = (
        (verts[:, 0] <= zones["front_x"]) |
        (verts[:, 0] >= zones["rear_x"])
    )
    feature_mask = mirror_mask | bumper_mask
    pinned_indices = np.where(feature_mask)[0]

    n_pinned = len(pinned_indices)
    n_total = len(verts)
    n_free = n_total - n_pinned
    print(f"    Pinned: {n_pinned:,} verts ({100*n_pinned/n_total:.1f}%)  "
          f"Free (smoothed): {n_free:,} verts ({100*n_free/n_total:.1f}%)")
    print(f"    HC Laplacian: alpha={alpha}, beta={beta}, iterations={iterations}")

    lap = laplacian_calculation(tm, equal_weight=True, pinned_vertices=pinned_indices)
    filter_humphrey(
        tm,
        alpha=alpha,
        beta=beta,
        iterations=iterations,
        laplacian_operator=lap,
    )

    return _trimesh_to_o3d(tm)


def _snap_features_to_original(
    mesh: o3d.geometry.TriangleMesh,
    base_mesh: o3d.geometry.TriangleMesh,
    zones: dict,
    blend_width: float = 0.10,
) -> o3d.geometry.TriangleMesh:
    """Snap mirror and bumper vertices back to the original Poisson mesh.

    For feature-zone vertices: replace with nearest vertex from base_mesh.
    For transition-zone vertices: blend between smoothed and original positions.
    Body vertices: untouched (keep smoothed positions).
    """
    verts = np.asarray(mesh.vertices).copy()
    base_verts = np.asarray(base_mesh.vertices)
    tree = cKDTree(base_verts)

    # Compute signed distance to each feature boundary
    y_dist_lo = zones["mirror_y_lo"] - verts[:, 1]  # positive = inside mirror zone
    y_dist_hi = verts[:, 1] - zones["mirror_y_hi"]
    x_dist_front = zones["front_x"] - verts[:, 0]
    x_dist_rear = verts[:, 0] - zones["rear_x"]

    # Max signed distance to any feature boundary (positive = inside feature zone)
    feature_dist = np.maximum.reduce([y_dist_lo, y_dist_hi, x_dist_front, x_dist_rear])

    # Blend weight: 1.0 inside feature zone, 0.0 outside blend_width
    blend = np.clip(feature_dist / blend_width, 0.0, 1.0)

    # Find nearest base mesh vertex for all vertices
    _, idx = tree.query(verts, k=1)
    base_pos = base_verts[idx]

    # Blend: w=1 → base_pos (feature), w=0 → current (smoothed body)
    snap_mask = blend > 0.0
    verts[snap_mask] = (
        blend[snap_mask, None] * base_pos[snap_mask] +
        (1.0 - blend[snap_mask, None]) * verts[snap_mask]
    )

    n_snapped = int(snap_mask.sum())
    n_full = int((blend >= 1.0).sum())
    print(f"    Snap: {n_full:,} full snap, {n_snapped - n_full:,} blended, "
          f"{len(verts) - n_snapped:,} untouched")

    result = o3d.geometry.TriangleMesh(mesh)
    result.vertices = o3d.utility.Vector3dVector(verts)
    result.compute_vertex_normals()
    return result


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

    # ── STEP 2: Roof gap detection & patching ───────────────────────
    print("\n[2] Roof gap detection & patching...")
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
            pts_trimmed, fill_z=fill_z, spike_z=spike_z,
            grid_res=cfg["ROOF_PATCH_GRID_RES"],
        )
        n_before = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + roof_patch
        print(f"    Merged roof patch: {n_before:,} + {len(roof_patch.points):,} "
              f"= {len(meshing_cloud.points):,} pts")

    # ── STEP 3: Poisson reconstruction (FULL cloud) ─────────────────
    print("\n[3] Poisson reconstruction (full cloud)...")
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
    print(f"    Base mesh: {len(base_mesh.vertices):,} V, {len(base_mesh.triangles):,} T")

    # ── STEP 4: Decimate ────────────────────────────────────────────
    print(f"\n[4] Quadric decimation ({cfg['DECIMATE_TARGET']:,} triangles)...")
    decimated = base_mesh.simplify_quadric_decimation(
        target_number_of_triangles=cfg["DECIMATE_TARGET"]
    )
    decimated.compute_vertex_normals()
    print(f"    Result: {len(decimated.vertices):,} V, {len(decimated.triangles):,} T")

    # ── STEP 5: HC Laplacian smoothing with PINNED features ─────────
    # The ONLY smoothing step. Pinned vertices (mirrors, bumpers) cannot move.
    # Body vertices are smoothed by HC Laplacian (volume-preserving).
    # The Laplacian creates gradual transitions at the boundary automatically.
    print(f"\n[5] HC Laplacian smoothing (pinned features)...")
    smoothed = _smooth_with_pinned_features(
        decimated,
        zones,
        alpha=cfg["HC_ALPHA"],
        beta=cfg["HC_BETA"],
        iterations=cfg["HC_ITERATIONS"],
    )

    # ── STEP 6: Snap features to original Poisson mesh ───────────────
    # From V7: after smoothing, snap mirror/bumper vertices back to the
    # original high-res Poisson mesh for maximum feature fidelity.
    # Blend transition avoids hard edges.
    print(f"\n[6] Snap features to original Poisson mesh...")
    snapped = _snap_features_to_original(
        smoothed,
        base_mesh,
        zones,
        blend_width=cfg["SNAP_BLEND_WIDTH"],
    )

    # ── STEP 7: Spike removal (area-only) ───────────────────────────
    print("\n[7] Spike removal...")
    snapped.compute_triangle_normals()
    tv = np.asarray(snapped.vertices)
    ti = np.asarray(snapped.triangles)
    t0, t1, t2 = tv[ti[:, 0]], tv[ti[:, 1]], tv[ti[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(t1 - t0, t2 - t0), axis=1)
    spike = areas > np.percentile(areas, 99.5)
    print(f"    Removing {spike.sum():,} spike triangles")
    if spike.sum() > 0:
        snapped.remove_triangles_by_mask(spike)
        snapped.remove_unreferenced_vertices()
        snapped.compute_vertex_normals()
    print(f"    After: {len(snapped.vertices):,} V, {len(snapped.triangles):,} T")

    # ── STEP 8: Footprint walls ─────────────────────────────────────
    print("\n[8] Footprint wall extrusion...")
    v_now = np.asarray(snapped.vertices)
    footprint_mask = (
        (v_now[:, 1] > zones["mirror_y_lo"]) &
        (v_now[:, 1] < zones["mirror_y_hi"]) &
        (v_now[:, 2] > cfg["FOOTPRINT_Z_MIN"])
    )
    n_car_verts = len(snapped.vertices)
    walled = FootprintWallExtruder.extrude(
        snapped, z_floor=cfg["Z_FLOOR"], alpha=0.3,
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
    print(f"Decimate={cfg['DECIMATE_TARGET']:,}  "
          f"HC(a={cfg['HC_ALPHA']}, b={cfg['HC_BETA']}, i={cfg['HC_ITERATIONS']})  "
          f"snap_blend={cfg['SNAP_BLEND_WIDTH']}m")
    print(f"Mirror zone Y: [{zones['mirror_y_lo']:.3f}, {zones['mirror_y_hi']:.3f}]")
    print(f"Front/rear zone X: <{zones['front_x']:.3f} / >{zones['rear_x']:.3f}")
    print(f"Roof gap: {has_gap}  coverage={coverage:.3f}")
    print("=" * 65)

    os.makedirs(cfg["OUT_DIR_TUNING"], exist_ok=True)

    # ── STEP 12: Multi-view render ──────────────────────────────────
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
              f"dec={cfg['DECIMATE_TARGET']:,}  "
              f"HC(a={cfg['HC_ALPHA']},b={cfg['HC_BETA']},i={cfg['HC_ITERATIONS']})  "
              f"snap={cfg['SNAP_BLEND_WIDTH']}m  "
              f"boundary={n_boundary}")
    draw.text((W * 2, 8), header, fill=(0, 0, 0), anchor="mt", font=font_title)

    for idx, (img_arr, lbl) in enumerate(zip(images, labels)):
        row, col = idx // 4, idx % 4
        x, y = col * W, row * H + 50
        grid.paste(Image.fromarray(img_arr), (x, y))
        draw.text((x + W // 2, y + 5), lbl, fill=(0, 0, 0), anchor="mt", font=font_label)

    multi_path = os.path.join(cfg["OUT_DIR_TUNING"], f"{car_name}_{cfg['VERSION']}_multi_view_{ts}.png")
    grid.save(multi_path, quality=95)
    print(f"    Saved: {multi_path}")

    # ── STEP 13: Scatter diagnostic PNG ────────────────────────────
    diag_name = f"{car_name}_{cfg['VERSION']}_diagnostic_{ts}.png"
    diag_path = os.path.join(cfg["OUT_DIR_TUNING"], diag_name)

    title = (f"{cfg['VERSION'].upper()}  {car_name}\n"
             f"dec={cfg['DECIMATE_TARGET']:,}  "
             f"HC(a={cfg['HC_ALPHA']},b={cfg['HC_BETA']},i={cfg['HC_ITERATIONS']})  "
             f"snap={cfg['SNAP_BLEND_WIDTH']}m  "
             f"mirror_y=[{zones['mirror_y_lo']:.2f},{zones['mirror_y_hi']:.2f}]  "
             f"roof_gap={has_gap}(cov={coverage:.2f})  boundary={n_boundary}")

    _save_diagnostic(
        stages=[
            ("Cleaned PCD",          cleaned),
            ("After roof patch",     meshing_cloud),
            ("Base mesh (Poisson)",  base_mesh),
            ("HC smoothed + snap",   snapped),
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

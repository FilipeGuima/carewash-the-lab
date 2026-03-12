"""pipeline_v17.py — Multi-car batch pipeline.

Wraps V16's proven approach (HC Laplacian + mirror-only pinning) in a
batch runner that processes every car in pcd-raw/ and produces a JSON
summary + thumbnail grid PNG at the end.

V17 key additions vs V16 (single-car):
  - Batch mode: all 18 cars in one run.
      python pipeline_v17.py
      python pipeline_v17.py --cars 0 5 10   # subset
      python pipeline_v17.py --skip-existing # skip if STL already exists

  - Adaptive cleaning per PCD type:
      * Pre-filtered (gefilterd/geprojecteerd/filtered): skip RANSAC,
        lighter outlier removal — environment already stripped.
      * VGA (coarse sensor): 3 mm voxel to preserve every scan point.
      * Standard: Optuna-tuned params from PICK 10 sessions.

  - Adaptive Poisson depth from cleaned point count:
      * > 200 k pts → depth 9  (full quality, tuned default)
      *  80–200 k pts → depth 8
      * < 80 k pts → depth 7   (small / sparse scans)

  - DBSCAN keeps ALL clusters >= min_cluster_size instead of only the
    largest, so disconnected mirror / bumper segments survive cleaning.

  - CarResult dataclass tracks per-car metrics and paths.

  - Error resilience: one car failing does NOT abort the batch.

  - Summary outputs:
      * JSON metrics file (tuning-results/batch_v17_<ts>.json)
      * Thumbnail grid PNG  (tuning-results/batch_v17_<ts>_grid.png)

Core mesh logic (identical to V16):
  Full-cloud Poisson → Decimate → HC Laplacian (mirrors pinned)
  → Snap mirrors to original Poisson → Spike removal → Walls → Repair

Run from repo root:
    python experiments/filipe/pipeline_v17.py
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
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree, ConvexHull

# ── Path setup ──────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
os.chdir(_HERE)

# ── Config ──────────────────────────────────────────────────────────────────
CONFIG: Dict = dict(
    PCD_DIR="pcd-raw",
    # First-pass subset: one of each car type to check robustness fast.
    # Set to None to run all 18 cars.
    CARS=[10],
    SKIP_EXISTING=False,

    # Roof gap detection
    ROOF_Z_FRACTION=0.12,
    ROOF_COVERAGE_THRESHOLD=0.40,
    ROOF_GRID_RES=0.05,
    ROOF_SPIKE_TRIM_PCT=99.0,
    ROOF_FILL_PCT=97.0,
    ROOF_PATCH_GRID_RES=0.02,

    # ── Speed mode ──────────────────────────────────────────────────
    # FAST=True  → ~30–60s per car  (depth=7, pre-thin, no renders)
    # FAST=False → ~5–10 min per car (depth adaptive, full renders)
    FAST=True,

    # Meshing
    POISSON_SCALE=1.3,
    POISSON_DENSITY_Q=0.002,
    NORMAL_RADIUS=0.05,
    NORMAL_MAX_NN=60,

    # Fast mode overrides: depth=7, pre-thin to 20k pts, Taubin instead of HC
    FAST_POISSON_DEPTH=7,
    FAST_PRE_THIN_VOXEL=0.025,    # uniform downsample before Poisson (~20k pts)
    FAST_TAUBIN_ITERS=5,           # replaces HC Laplacian when FAST=True

    # Full quality settings (used when FAST=False)
    POISSON_DEPTH=9,               # overridden per-car by adaptive logic when FAST=False
    DECIMATE_TARGET=30_000,
    HC_ALPHA=0.1,
    HC_BETA=0.7,
    HC_ITERATIONS=20,

    # Feature zones — ONLY mirrors pinned (V16 approach)
    MIRROR_Y_PCT_LO=10.0,
    MIRROR_Y_PCT_HI=90.0,
    SNAP_BLEND_WIDTH=0.10,

    # Walls
    Z_FLOOR=0.0,
    WALL_HULL_INSET=0.05,
    FOOTPRINT_Z_MIN=0.8,
    STITCH_TOLERANCE=0.15,

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v17",
)

# ── Cleaning parameter sets ──────────────────────────────────────────────────
_CLEAN_STANDARD = dict(
    voxel_size=0.004931, ransac_dist=0.036260, stat_nb=15,
    stat_std=3.302141, rad_nb=6, rad_r=0.049533,
    dbscan_eps=0.082469, dbscan_min=31, dbscan_min_cluster=500,
    dbscan_keep_largest_only=False,   # keep all large clusters
    recovery_radius=0.001007, normal_z_thresh=0.766057,
    normal_filter_z_max=0.347346, floor_band_bin_size=0.5,
    floor_band_width=0.08, floor_band_search_max=0.561989,
    z_min=-0.05, z_max=2.0, max_planes=5, min_plane_pts=5000,
)

_CLEAN_LIGHT = {
    **_CLEAN_STANDARD,
    "max_planes": 0,       # skip RANSAC — environment already stripped
    "stat_std": 4.0,
    "rad_nb": 4,
    "recovery_radius": 0.002,
}

_CLEAN_VGA = {
    **_CLEAN_STANDARD,
    "voxel_size": 0.003,
    "stat_std": 3.5,
}


# ── Data classes ─────────────────────────────────────────────────────────────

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
    roof_gap: bool = False
    roof_coverage: float = 0.0
    mesh_vertices: int = 0
    mesh_triangles: int = 0
    boundary_edges: int = 0
    stl_path: Optional[str] = None
    multi_view_path: Optional[str] = None
    diagnostic_path: Optional[str] = None


# ── Classification helpers ────────────────────────────────────────────────────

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
    """Scale Poisson depth with available point density."""
    if cleaned_pts > 200_000:
        return 9
    if cleaned_pts > 80_000:
        return 8
    return 7


# ── Feature zones ─────────────────────────────────────────────────────────────

def _percentile_feature_zones(pts: np.ndarray, cfg: dict) -> dict:
    """V16 style: only mirrors as feature zones."""
    return dict(
        mirror_y_lo=float(np.percentile(pts[:, 1], cfg["MIRROR_Y_PCT_LO"])),
        mirror_y_hi=float(np.percentile(pts[:, 1], cfg["MIRROR_Y_PCT_HI"])),
        roof_fill_z=float(np.percentile(pts[:, 2], cfg["ROOF_FILL_PCT"])),
        roof_spike_z=float(np.percentile(pts[:, 2], cfg["ROOF_SPIKE_TRIM_PCT"])),
    )


# ── Roof gap helpers ──────────────────────────────────────────────────────────

def _detect_roof_gap(pts: np.ndarray, cfg: dict) -> tuple[bool, float]:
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


def _generate_roof_patch(pts: np.ndarray, fill_z: float,
                         spike_z: float, cfg: dict) -> o3d.geometry.PointCloud:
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
    xs, ys = np.arange(x_lo, x_hi, gr), np.arange(y_lo, y_hi, gr)
    xg, yg = np.meshgrid(xs, ys)
    gpts = np.column_stack([xg.ravel(), yg.ravel()])
    inside = MplPath(coords).contains_points(gpts)
    gpts = gpts[inside]

    xyz = np.column_stack([gpts, np.full(len(gpts), fill_z)])
    norms = np.zeros_like(xyz); norms[:, 2] = 1.0
    pcd = o3d.geometry.PointCloud()
    pcd.points  = o3d.utility.Vector3dVector(xyz)
    pcd.normals = o3d.utility.Vector3dVector(norms)
    return pcd


# ── V16 smoothing & snapping ──────────────────────────────────────────────────

def _o3d_to_trimesh(mesh: o3d.geometry.TriangleMesh):
    import trimesh
    return trimesh.Trimesh(vertices=np.asarray(mesh.vertices),
                           faces=np.asarray(mesh.triangles), process=False)


def _trimesh_to_o3d(tm) -> o3d.geometry.TriangleMesh:
    result = o3d.geometry.TriangleMesh()
    result.vertices  = o3d.utility.Vector3dVector(tm.vertices)
    result.triangles = o3d.utility.Vector3iVector(tm.faces)
    result.compute_vertex_normals()
    return result


def _smooth_with_pinned_mirrors(
    mesh: o3d.geometry.TriangleMesh,
    zones: dict,
    cfg: dict,
) -> o3d.geometry.TriangleMesh:
    """HC Laplacian smoothing — ONLY mirror vertices are pinned.

    Body panels (roof, hood, trunk, sides) are free to smooth into gentle
    hill-like curves. Only Y-extreme vertices (mirrors) stay frozen.
    """
    from trimesh.smoothing import filter_humphrey, laplacian_calculation

    tm = _o3d_to_trimesh(mesh)
    verts = tm.vertices
    mirror = (verts[:, 1] <= zones["mirror_y_lo"]) | (verts[:, 1] >= zones["mirror_y_hi"])
    pinned = np.where(mirror)[0]

    n_total = len(verts)
    n_pin = len(pinned)
    print(f"      Pinned (mirrors): {n_pin:,} ({100*n_pin/n_total:.1f}%)  "
          f"Free: {n_total - n_pin:,} ({100*(n_total-n_pin)/n_total:.1f}%)")

    lap = laplacian_calculation(tm, equal_weight=True, pinned_vertices=pinned)
    filter_humphrey(tm, alpha=cfg["HC_ALPHA"], beta=cfg["HC_BETA"],
                    iterations=cfg["HC_ITERATIONS"], laplacian_operator=lap)
    return _trimesh_to_o3d(tm)


def _snap_mirrors_to_original(
    mesh: o3d.geometry.TriangleMesh,
    base_mesh: o3d.geometry.TriangleMesh,
    zones: dict,
    blend_width: float,
) -> o3d.geometry.TriangleMesh:
    """Snap mirror-zone vertices back to original Poisson positions.

    Uses a linear blend within blend_width of the mirror boundary so there
    is no hard seam between mirror and body panel.
    """
    verts      = np.asarray(mesh.vertices).copy()
    base_verts = np.asarray(base_mesh.vertices)
    tree       = cKDTree(base_verts)

    y_dist_lo = zones["mirror_y_lo"] - verts[:, 1]
    y_dist_hi = verts[:, 1] - zones["mirror_y_hi"]
    feat_dist  = np.maximum(y_dist_lo, y_dist_hi)   # positive inside mirror zone
    blend      = np.clip(feat_dist / blend_width, 0.0, 1.0)

    _, idx      = tree.query(verts, k=1)
    base_pos    = base_verts[idx]
    snap_mask   = blend > 0.0
    verts[snap_mask] = (
        blend[snap_mask, None] * base_pos[snap_mask]
        + (1.0 - blend[snap_mask, None]) * verts[snap_mask]
    )

    n_full = int((blend >= 1.0).sum())
    n_blended = int(snap_mask.sum()) - n_full
    print(f"      Snap: {n_full:,} full  {n_blended:,} blended  "
          f"{len(verts)-snap_mask.sum():,} untouched")

    result = o3d.geometry.TriangleMesh(mesh)
    result.vertices = o3d.utility.Vector3dVector(verts)
    result.compute_vertex_normals()
    return result


# ── Misc helpers ──────────────────────────────────────────────────────────────

def _count_boundary_edges(mesh: o3d.geometry.TriangleMesh) -> int:
    ec: dict = defaultdict(int)
    for tri in np.asarray(mesh.triangles):
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i+1)%3])
            ec[(min(a,b), max(a,b))] += 1
    return sum(1 for c in ec.values() if c == 1)


def _save_diagnostic(stages: list, title: str, save_path: str) -> None:
    n = len(stages)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=10, fontweight="bold")
    for row, (label, geom) in enumerate(stages):
        pts = (np.asarray(geom.points) if isinstance(geom, o3d.geometry.PointCloud)
               else np.asarray(geom.vertices))
        if not len(pts):
            continue
        z = pts[:, 2]
        c = plt.cm.viridis((z - z.min()) / max(z.max() - z.min(), 1e-6))
        axes[row][0].scatter(pts[::4,0], pts[::4,1], c=c[::4], s=0.3, linewidths=0)
        axes[row][0].set_title(f"{label} — Top (XY)", fontsize=8)
        axes[row][0].set_aspect("equal"); axes[row][0].axis("off")
        axes[row][1].scatter(pts[::4,1], pts[::4,2], c=c[::4], s=0.3, linewidths=0)
        axes[row][1].set_title(f"{label} — Side (YZ)", fontsize=8)
        axes[row][1].set_aspect("equal"); axes[row][1].axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"      Diagnostic: {save_path}")


def _render_multiview(mesh: o3d.geometry.TriangleMesh, title: str,
                      save_path: str, W: int = 640, H: int = 480) -> None:
    from PIL import Image, ImageDraw, ImageFont

    rm = copy.deepcopy(mesh)
    rm.compute_vertex_normals()
    if not rm.has_vertex_colors():
        rm.paint_uniform_color([0.7, 0.7, 0.7])
    center = np.asarray(rm.vertices).mean(axis=0)

    VIEWS = [
        ("Front",       [ 0,  1, -0.3], [0, 0, 1]),
        ("Back",        [ 0, -1, -0.3], [0, 0, 1]),
        ("Right",       [ 1,  0, -0.3], [0, 0, 1]),
        ("Left",        [-1,  0, -0.3], [0, 0, 1]),
        ("Top",         [ 0,  0.01,  1], [0, -1, 0]),
        ("Front-Right", [ 0.7,  0.7, -0.3], [0, 0, 1]),
        ("Front-Left",  [-0.7,  0.7, -0.3], [0, 0, 1]),
        ("Bottom",      [ 0,  0.01, -1], [0,  1, 0]),
    ]

    imgs, lbls = [], []
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=W, height=H)
    vis.add_geometry(rm)
    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.mesh_show_back_face = True; opt.light_on = True

    for lbl, fv, uv in VIEWS:
        ctr = vis.get_view_control()
        f = np.array(fv, dtype=float); f /= np.linalg.norm(f)
        ctr.set_front(f); ctr.set_lookat(center)
        ctr.set_up(np.array(uv, dtype=float)); ctr.set_zoom(0.45)
        for _ in range(5):
            vis.poll_events(); vis.update_renderer()
        imgs.append((np.asarray(vis.capture_screen_float_buffer(do_render=True))*255).astype(np.uint8))
        lbls.append(lbl)

    vis.destroy_window()

    grid = Image.new("RGB", (W*4, H*2+60), (255,255,255))
    try:
        ft = ImageFont.truetype("arial.ttf", 22)
        fl = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        ft = fl = ImageFont.load_default()
    draw = ImageDraw.Draw(grid)
    draw.text((W*2, 8), title, fill=(0,0,0), anchor="mt", font=ft)
    for idx, (ia, lb) in enumerate(zip(imgs, lbls)):
        r, c = idx//4, idx%4
        x, y = c*W, r*H+50
        grid.paste(Image.fromarray(ia), (x, y))
        draw.text((x+W//2, y+5), lb, fill=(0,0,0), anchor="mt", font=fl)
    grid.save(save_path, quality=95)
    print(f"      Multi-view: {save_path}")


def _render_thumbnail(mesh: o3d.geometry.TriangleMesh,
                      W: int = 320, H: int = 240) -> np.ndarray:
    rm = copy.deepcopy(mesh)
    rm.compute_vertex_normals()
    if not rm.has_vertex_colors():
        rm.paint_uniform_color([0.65, 0.75, 0.85])
    center = np.asarray(rm.vertices).mean(axis=0)
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=W, height=H)
    vis.add_geometry(rm)
    opt = vis.get_render_option()
    opt.background_color = np.array([0.95, 0.95, 0.95])
    opt.mesh_show_back_face = True; opt.light_on = True
    ctr = vis.get_view_control()
    ctr.set_front(np.array([0.0, 0.01, 1.0])); ctr.set_lookat(center)
    ctr.set_up(np.array([0.0, -1.0, 0.0])); ctr.set_zoom(0.45)
    for _ in range(5):
        vis.poll_events(); vis.update_renderer()
    img = (np.asarray(vis.capture_screen_float_buffer(do_render=True))*255).astype(np.uint8)
    vis.destroy_window()
    return img


# ── Single-car processor ──────────────────────────────────────────────────────

def _process_single_car(pcd_path: str, car_name: str,
                        cfg: dict, ts: str) -> CarResult:
    """Run the full V17 pipeline on one car and return a CarResult."""
    from experiments.filipe.src import CleaningPipeline, PipelineParams
    from experiments.filipe.src import MeshingPipeline, MeshingParams
    from experiments.filipe.src import FootprintWallExtruder, MeshRepairer
    from experiments.filipe.src.mesh_postprocessing import WallStitcher

    result = CarResult(car_name=car_name,
                       pcd_file=os.path.basename(pcd_path), status="failed")

    # ── 0. Load & classify ──────────────────────────────────────────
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

    # ── 1. Clean (adaptive) ─────────────────────────────────────────
    print("  [1] Cleaning...")
    cp = _select_cleaning_params(cls)
    clean_result = CleaningPipeline().run(raw, PipelineParams(**cp))
    cleaned = clean_result.cleaned_cloud
    result.cleaned_pts = len(cleaned.points)
    if result.cleaned_pts < 1000:
        raise ValueError(f"Only {result.cleaned_pts} pts after cleaning.")
    print(f"      Cleaned: {result.cleaned_pts:,} pts "
          f"(removed {result.raw_pts - result.cleaned_pts:,})")
    pts_clean = np.asarray(cleaned.points)

    # ── 2. Feature zones ────────────────────────────────────────────
    print("  [2] Feature zones (mirror-only, V16)...")
    zones = _percentile_feature_zones(pts_clean, cfg)
    print(f"      Mirror Y: [{zones['mirror_y_lo']:.3f}, {zones['mirror_y_hi']:.3f}]  "
          f"Roof fill Z: {zones['roof_fill_z']:.3f}")

    # ── 3. Roof gap detection & patching ────────────────────────────
    print("  [3] Roof gap detection...")
    spike_z    = zones["roof_spike_z"]
    spike_mask = pts_clean[:, 2] <= spike_z
    n_spikes   = int((~spike_mask).sum())
    if n_spikes > 0:
        trimmed = o3d.geometry.PointCloud()
        trimmed.points = o3d.utility.Vector3dVector(pts_clean[spike_mask])
        if cleaned.has_normals():
            trimmed.normals = o3d.utility.Vector3dVector(
                np.asarray(cleaned.normals)[spike_mask])
        print(f"      Trimmed {n_spikes:,} spike pts above Z={spike_z:.3f}m")
    else:
        trimmed = cleaned

    pts_trimmed = np.asarray(trimmed.points)
    has_gap, coverage = _detect_roof_gap(pts_trimmed, cfg)
    result.roof_gap      = has_gap
    result.roof_coverage = coverage
    print(f"      Coverage: {coverage:.3f}  Gap: {has_gap}")

    meshing_cloud = trimmed
    if has_gap:
        fill_z = zones["roof_fill_z"]
        roof_patch = _generate_roof_patch(pts_trimmed, fill_z, spike_z, cfg)
        n_before = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + roof_patch
        print(f"      Patched: {n_before:,} + {len(roof_patch.points):,} "
              f"= {len(meshing_cloud.points):,}")
    else:
        print("      No roof gap.")

    # ── 4. Pre-thin for Poisson (FAST mode only) ────────────────────
    fast = cfg.get("FAST", False)
    if fast:
        voxel = cfg["FAST_PRE_THIN_VOXEL"]
        pre_thinned = meshing_cloud.voxel_down_sample(voxel)
        print(f"  [4] Pre-thin for Poisson: {len(meshing_cloud.points):,} → "
              f"{len(pre_thinned.points):,} pts  (voxel={voxel}m)")
        meshing_cloud = pre_thinned

    # ── 5. Poisson reconstruction ────────────────────────────────────
    depth = cfg["FAST_POISSON_DEPTH"] if fast else _select_poisson_depth(result.cleaned_pts)
    result.poisson_depth = depth
    print(f"  [5] Poisson  depth={depth}  {'FAST' if fast else 'FULL'}  "
          f"({len(meshing_cloud.points):,} pts)...")
    mesh_params = MeshingParams(
        poisson_depth=depth,
        poisson_scale=cfg["POISSON_SCALE"],
        density_quantile=cfg["POISSON_DENSITY_Q"],
        normal_radius=cfg["NORMAL_RADIUS"],
        normal_max_nn=cfg["NORMAL_MAX_NN"],
        bbox_crop_margin=0.02,
        fill_holes=True,
    )
    mesh_result = MeshingPipeline().run(meshing_cloud, mesh_params)
    base_mesh   = mesh_result.mesh
    print(f"      Base: {len(base_mesh.vertices):,} V, {len(base_mesh.triangles):,} T")

    # ── 6. Smooth + snap ─────────────────────────────────────────────
    if fast:
        # Taubin (seconds) instead of HC Laplacian (30s+), skip decimate
        iters = cfg["FAST_TAUBIN_ITERS"]
        print(f"  [6] Taubin smooth ({iters} iters, FAST mode — no decimate)...")
        smoothed = base_mesh.filter_smooth_taubin(
            number_of_iterations=iters, lambda_filter=0.5, mu=-0.53)
        smoothed.compute_vertex_normals()
        snapped = smoothed   # no snap needed: Taubin barely moves mirror vertices
        print(f"      {len(smoothed.vertices):,} V, {len(smoothed.triangles):,} T")
    else:
        # Full quality: decimate → HC Laplacian → snap
        print(f"  [6] Decimate ({cfg['DECIMATE_TARGET']:,} triangles)...")
        decimated = base_mesh.simplify_quadric_decimation(
            target_number_of_triangles=cfg["DECIMATE_TARGET"])
        decimated.compute_vertex_normals()
        print(f"      {len(decimated.vertices):,} V, {len(decimated.triangles):,} T")

        print(f"  [6b] HC Laplacian smooth "
              f"(a={cfg['HC_ALPHA']} b={cfg['HC_BETA']} i={cfg['HC_ITERATIONS']})...")
        smoothed = _smooth_with_pinned_mirrors(decimated, zones, cfg)

        print("  [6c] Snap mirrors to original Poisson...")
        snapped = _snap_mirrors_to_original(smoothed, base_mesh, zones,
                                            cfg["SNAP_BLEND_WIDTH"])

    # ── 8. Spike removal (area-only, V16) ───────────────────────────
    print("  [8] Spike removal...")
    snapped.compute_triangle_normals()
    tv = np.asarray(snapped.vertices)
    ti = np.asarray(snapped.triangles)
    t0, t1, t2 = tv[ti[:,0]], tv[ti[:,1]], tv[ti[:,2]]
    areas = 0.5 * np.linalg.norm(np.cross(t1-t0, t2-t0), axis=1)
    spike = areas > np.percentile(areas, 99.5)
    if spike.sum() > 0:
        snapped.remove_triangles_by_mask(spike)
        snapped.remove_unreferenced_vertices()
        snapped.compute_vertex_normals()
    print(f"      Removed {spike.sum():,} spikes → "
          f"{len(snapped.vertices):,} V, {len(snapped.triangles):,} T")

    # ── 9. Footprint walls ──────────────────────────────────────────
    print("  [9] Footprint walls...")
    v_now = np.asarray(snapped.vertices)
    footprint_mask = (
        (v_now[:,1] > zones["mirror_y_lo"]) &
        (v_now[:,1] < zones["mirror_y_hi"]) &
        (v_now[:,2] > cfg["FOOTPRINT_Z_MIN"])
    )
    n_car = len(snapped.vertices)
    walled = FootprintWallExtruder.extrude(
        snapped, z_floor=cfg["Z_FLOOR"], alpha=0.3,
        contour_resolution=0.02, vertex_mask=footprint_mask,
        hull_inset=cfg["WALL_HULL_INSET"], verbose=True,
    )
    n_contour = (len(walled.vertices) - n_car) // 2

    # ── 10. Wall stitching ──────────────────────────────────────────
    print("  [10] Wall stitching...")
    stitched = WallStitcher.stitch(
        walled, n_car_verts=n_car, n_contour=n_contour,
        snap_tolerance=cfg["STITCH_TOLERANCE"], verbose=True,
    )

    # ── 11. Mesh repair ─────────────────────────────────────────────
    print("  [11] Mesh repair...")
    mesh_final = MeshRepairer.repair(stitched, fill_holes=True,
                                     fix_normals=True, verbose=True)

    result.mesh_vertices  = len(mesh_final.vertices)
    result.mesh_triangles = len(mesh_final.triangles)
    result.boundary_edges = _count_boundary_edges(mesh_final)

    # ── 12. Export STL ──────────────────────────────────────────────
    safe = car_name.replace(" ", "_").replace("/", "-")
    stl_name = f"{safe}_{cfg['VERSION']}_{ts}.stl"
    stl_path = os.path.join(cfg["OUT_DIR_MESHES"], stl_name)
    os.makedirs(cfg["OUT_DIR_MESHES"], exist_ok=True)
    o3d.io.write_triangle_mesh(stl_path, mesh_final, write_ascii=False)
    result.stl_path = stl_path
    print(f"  [12] STL: {stl_path}")
    print(f"       {result.mesh_vertices:,} V  {result.mesh_triangles:,} T  "
          f"boundary={result.boundary_edges}  gap={has_gap}(cov={coverage:.2f})")

    # ── 13. Multi-view render (skipped in FAST mode) ───────────────
    os.makedirs(cfg["OUT_DIR_TUNING"], exist_ok=True)
    if not fast:
        print("  [13] Multi-view render...")
        mv_path = os.path.join(cfg["OUT_DIR_TUNING"],
                               f"{safe}_{cfg['VERSION']}_multi_view_{ts}.png")
        mv_title = (f"{cfg['VERSION'].upper()}  {car_name}  |  "
                    f"depth={depth}  HC(a={cfg['HC_ALPHA']},b={cfg['HC_BETA']},"
                    f"i={cfg['HC_ITERATIONS']})  boundary={result.boundary_edges}  "
                    f"gap={has_gap}(cov={coverage:.2f})")
        _render_multiview(mesh_final, mv_title, mv_path)
        result.multi_view_path = mv_path
    else:
        print("  [13] Multi-view render skipped (FAST mode)")

    # ── 14. Scatter diagnostic ──────────────────────────────────────
    diag_path = os.path.join(cfg["OUT_DIR_TUNING"],
                             f"{safe}_{cfg['VERSION']}_diagnostic_{ts}.png")
    _save_diagnostic(
        stages=[
            ("Cleaned PCD",          cleaned),
            ("After roof patch",     meshing_cloud),
            ("Base mesh (Poisson)",  base_mesh),
            ("HC smoothed + snap",   snapped),
            ("Final (walls+repair)", mesh_final),
        ],
        title=(f"{cfg['VERSION'].upper()}  {car_name}  depth={depth}  "
               f"gap={has_gap}(cov={coverage:.2f})  boundary={result.boundary_edges}"),
        save_path=diag_path,
    )
    result.diagnostic_path = diag_path
    result.status = "success"
    return result


# ── Batch summary ─────────────────────────────────────────────────────────────

def _save_batch_summary(results: List[CarResult], cfg: dict, ts: str) -> None:
    """JSON metrics + thumbnail grid PNG for the full batch run."""
    from PIL import Image, ImageDraw, ImageFont

    os.makedirs(cfg["OUT_DIR_TUNING"], exist_ok=True)

    # JSON
    data = {
        "run_timestamp": ts, "version": cfg["VERSION"],
        "total":   len(results),
        "success": sum(1 for r in results if r.status == "success"),
        "failed":  sum(1 for r in results if r.status == "failed"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "results": [asdict(r) for r in results],
    }
    json_path = os.path.join(cfg["OUT_DIR_TUNING"],
                             f"batch_{cfg['VERSION']}_{ts}.json")
    Path(json_path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  Summary JSON : {json_path}")

    # Thumbnail grid
    COLS = 4
    TW, TH, LH = 320, 240, 55
    good = [r for r in results if r.status == "success" and r.stl_path]
    n    = len(good)
    if n == 0:
        print("  No successful cars to render in grid.")
        return

    rows   = (n + COLS - 1) // COLS
    grid_w = TW * COLS
    grid_h = (TH + LH) * rows + 60
    grid   = Image.new("RGB", (grid_w, grid_h), (245, 245, 245))
    try:
        fh = ImageFont.truetype("arial.ttf", 22)
        fl = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        fh = fl = ImageFont.load_default()

    draw = ImageDraw.Draw(grid)
    draw.text((grid_w // 2, 8),
              f"V17 Batch — {n}/{data['total']} cars succeeded — {ts}",
              fill=(20,20,20), anchor="mt", font=fh)

    for idx, r in enumerate(good):
        row, col = idx // COLS, idx % COLS
        x, y = col * TW, row * (TH + LH) + 55

        try:
            mesh  = o3d.io.read_triangle_mesh(r.stl_path)
            thumb = _render_thumbnail(mesh, W=TW, H=TH)
            grid.paste(Image.fromarray(thumb), (x, y))
        except Exception:
            ph = Image.new("RGB", (TW, TH), (200,200,200))
            ImageDraw.Draw(ph).text((TW//2,TH//2), "render err",
                                    fill=(180,0,0), anchor="mm")
            grid.paste(ph, (x, y))

        lines = [
            r.car_name[:40],
            (f"V={r.mesh_vertices//1000}k T={r.mesh_triangles//1000}k "
             f"bnd={r.boundary_edges}"),
            (f"gap={r.roof_gap}({r.roof_coverage:.2f}) d={r.poisson_depth}"
             + (" pref" if r.is_prefiltered else "")
             + (" VGA"  if r.is_vga else "")),
        ]
        for li, line in enumerate(lines):
            draw.text((x+3, y+TH+3+li*17), line, fill=(30,30,30), font=fl)

    grid_path = os.path.join(cfg["OUT_DIR_TUNING"],
                             f"batch_{cfg['VERSION']}_{ts}_grid.png")
    grid.save(grid_path, quality=95)
    print(f"  Summary grid : {grid_path}")


# ── Batch runner ──────────────────────────────────────────────────────────────

def run_batch(cfg: dict, car_indices: Optional[List[int]] = None) -> List[CarResult]:
    """Process all (or selected) PCD files in PCD_DIR.

    Args:
        cfg:         Full config dict.
        car_indices: Override list of file indices (overrides cfg["CARS"]).

    Returns:
        List of CarResult, one per car attempted.
    """
    pcd_files = sorted(f for f in os.listdir(cfg["PCD_DIR"]) if f.endswith(".pcd"))
    indices   = car_indices or cfg.get("CARS") or list(range(len(pcd_files)))
    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 70)
    print(f"Pipeline {cfg['VERSION'].upper()} — Batch Mode")
    print(f"  {len(indices)} / {len(pcd_files)} cars will be processed   ts={ts}")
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

        # Optional: skip existing STL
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
                  f"boundary={r.boundary_edges}")
        except Exception:
            err = traceback.format_exc()
            print(f"\n  FAILED:\n{err}")
            results.append(CarResult(
                car_name=car_name, pcd_file=fname,
                status="failed", error=err,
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
    ap = argparse.ArgumentParser(description="Pipeline V17 — multi-car batch")
    ap.add_argument("--cars", nargs="*", type=int, default=None,
                    help="Car file indices to process (default: all 18)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip cars whose v17 STL already exists")
    args = ap.parse_args()

    cfg = dict(CONFIG)
    if args.skip_existing:
        cfg["SKIP_EXISTING"] = True

    run_batch(cfg, car_indices=args.cars)

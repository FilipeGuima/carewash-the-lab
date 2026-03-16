"""pipeline_v9_4_speed.py -- Fast version of V9.4 for quick iteration.

Speed optimizations vs V9.4:
  - Poisson depth: 7 (was 8) - ~4x faster meshing
  - Normal neighbors: 20 (was 30) - faster normal estimation
  - Skips Taubin smoothing + feature preservation (user smooths externally)
  - Skips MeshRepairer hole filling
  - Minimal post-processing

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v9_4_speed.py
"""

from __future__ import annotations

import os
import sys
import time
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
)

# Import wall generators from V9.4
from pipeline_v9_4 import (
    _detect_mirrors_and_body_wall,
    _generate_smooth_side_walls,
    _generate_smooth_front_rear_walls,
    _generate_floor_only,
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
CONFIG = dict(
    # Input
    PCD_DIR="pcd-raw",
    PICK=[0],  # list of indices, or None/[] for all cars

    # Roof gap detection
    ROOF_Z_FRACTION=0.12,
    ROOF_COVERAGE_THRESHOLD=0.40,
    ROOF_GRID_RES=0.05,

    # Roof patch
    ROOF_SPIKE_TRIM_PCT=99.0,
    ROOF_FILL_PCT=97.0,
    ROOF_PATCH_GRID_RES=0.03,         # Coarser (was 0.02)

    # Adaptive cloud thinning - AGGRESSIVE
    BODY_VOXEL=0.040,                 # Coarser body (was 0.030)
    FEATURE_VOXEL=0.010,              # Coarser features (was 0.005)
    BUMPER_VOXEL=0.020,               # Coarser bumper (was 0.015)
    TRANSITION_VOXEL=0.020,           # Coarser transition (was 0.015)
    TRANSITION_WIDTH=0.15,

    # Bumper depth-map patch
    BUMPER_PATCH_GRID_RES=0.025,      # Coarser (was 0.015)
    BUMPER_DEPTH_INSET=0.005,

    # Mirror detection
    MIRROR_STRIP_WIDTH=0.20,
    MIRROR_X_BIN_SIZE=0.05,           # Coarser bins (was 0.03)
    MIRROR_PROTRUSION_THRESH=0.10,
    MIRROR_FRONT_X_PCT=45.0,

    # Smooth wall generation - COARSER
    GAP_FILL_Z_RES=0.05,              # 5cm (was 3cm)
    GAP_FILL_X_RES=0.05,              # 5cm (was 3cm)
    WALL_SMOOTH_SIGMA=3.0,            # Less smoothing iterations (was 5.0)
    WALL_OFFSET=0.015,
    WALL_THICKNESS=0.03,              # 3cm wall thickness

    # Front/rear wall
    FRONT_REAR_STRIP_WIDTH=0.15,
    FRONT_REAR_Y_BIN_SIZE=0.05,       # Coarser (was 0.03)

    # Meshing - MAX SPEED
    POISSON_DEPTH=6,                  # Depth 6 is ~4x faster than 7
    POISSON_SCALE=1.3,
    POISSON_DENSITY_Q=0.002,          # Trim more low-density (was 0.001)
    NORMAL_RADIUS=0.06,               # Larger radius, fewer queries
    NORMAL_MAX_NN=15,                 # Fewer neighbors (was 20)

    # Dynamic feature zones
    MIRROR_Y_PCT_LO=12.0,
    MIRROR_Y_PCT_HI=88.0,
    FRONT_REAR_X_PCT=8.0,

    # Z-Curtain (PCD-space)
    Z_FLOOR=0.0,
    CURTAIN_Z_PERCENTILE=10,
    WALL_SPACING=0.03,                # Coarser (was 0.02)
    WALL_CONTOUR_RES=0.04,            # Coarser floor grid (was 0.02)
    WALL_HULL_ALPHA=0.3,
    WALL_HULL_INSET=0.03,
    ARCH_MARGIN=0.10,
    CURTAIN_Z_MIN=0.70,

    # Skip optional steps
    SKIP_BUMPER_PATCH=True,           # Skip bumper patches

    # Watertight repair
    MAKE_WATERTIGHT=True,             # Fill small holes at end

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    VERSION="v9.4-speed",
)


def _make_watertight(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Make mesh watertight by filling holes. Uses PyMeshFix if available, else trimesh."""
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)

    # Try PyMeshFix first (best for watertight)
    try:
        import pymeshfix
        meshfix = pymeshfix.MeshFix(verts, faces)
        meshfix.repair()

        # Get repaired mesh (pyvista PolyData)
        repaired = meshfix.mesh
        verts_fixed = repaired.points
        # pyvista faces are [n, v0, v1, v2, n, v0, v1, v2, ...] format
        faces_pv = repaired.faces.reshape(-1, 4)[:, 1:4]

        result = o3d.geometry.TriangleMesh()
        result.vertices = o3d.utility.Vector3dVector(verts_fixed)
        result.triangles = o3d.utility.Vector3iVector(faces_pv)
        result.compute_vertex_normals()
        print(f"    PyMeshFix: {len(faces)} -> {len(faces_pv)} triangles")
        return result
    except ImportError as e:
        print(f"    PyMeshFix import failed: {e}")
    except Exception as e:
        print(f"    PyMeshFix failed: {e}, trying trimesh...")

    # Fallback to trimesh hole filling
    try:
        import trimesh
        tm = trimesh.Trimesh(vertices=verts, faces=faces)
        trimesh.repair.fill_holes(tm)
        trimesh.repair.fix_normals(tm)

        result = o3d.geometry.TriangleMesh()
        result.vertices = o3d.utility.Vector3dVector(tm.vertices)
        result.triangles = o3d.utility.Vector3iVector(tm.faces)
        result.compute_vertex_normals()
        print(f"    Trimesh fill: {len(faces)} -> {len(tm.faces)} triangles")
        return result
    except ImportError:
        print("    WARNING: No watertight repair (install pymeshfix or trimesh)")
        return mesh


# ── Main pipeline ───────────────────────────────────────────────────────────

def process_single_car(cfg: dict, pcd_path: str, car_name: str) -> o3d.geometry.TriangleMesh:
    """Process a single car PCD file."""
    from experiments.filipe.src import CleaningPipeline, PipelineParams
    from experiments.filipe.src import MeshingPipeline, MeshingParams

    car_start = time.perf_counter()
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"\nProcessing: {car_name}")

    # ── STEP 0: Load & Clean ────────────────────────────────────────
    raw = o3d.io.read_point_cloud(pcd_path)

    # Faster cleaning params - coarser voxel, fewer RANSAC planes
    optimized_params = dict(
        voxel_size=0.008,              # Coarser (was 0.005)
        ransac_dist=0.04,
        stat_nb=10,                    # Fewer neighbors (was 15)
        stat_std=3.3,
        rad_nb=5,                      # Fewer (was 6)
        rad_r=0.05,
        dbscan_eps=0.10,               # Larger clusters (was 0.08)
        dbscan_min=20,                 # Fewer required (was 31)
        recovery_radius=0.001,
        normal_z_thresh=0.77,
        normal_filter_z_max=0.35,
        floor_band_bin_size=0.5,
        floor_band_width=0.08,
        floor_band_search_max=0.56,
        z_min=-0.05, z_max=2.0,
        max_planes=3,                  # Fewer planes (was 5)
        min_plane_pts=5000,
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

    # Bumper patches (optional)
    if not cfg.get("SKIP_BUMPER_PATCH", False):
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

    # Poisson reconstruction (fast settings)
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

    # Skip smoothing - user smooths externally

    # Quick spike removal only
    tv = np.asarray(base_mesh.vertices)
    ti = np.asarray(base_mesh.triangles)
    t0, t1, t2 = tv[ti[:, 0]], tv[ti[:, 1]], tv[ti[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(t1 - t0, t2 - t0), axis=1)
    spike = areas > np.percentile(areas, 99.5)
    if spike.sum() > 0:
        base_mesh.remove_triangles_by_mask(spike)
        base_mesh.remove_unreferenced_vertices()

    # Minimal cleanup
    base_mesh.remove_degenerate_triangles()
    base_mesh.remove_non_manifold_edges()
    base_mesh.compute_vertex_normals()

    # Watertight repair - fill small holes
    if cfg.get("MAKE_WATERTIGHT", True):
        base_mesh = _make_watertight(base_mesh)

    # Export STL
    stl_name = f"{car_name}_{cfg['VERSION']}_{ts}.stl"
    stl_path = os.path.join(cfg["OUT_DIR_MESHES"], stl_name)
    os.makedirs(cfg["OUT_DIR_MESHES"], exist_ok=True)
    o3d.io.write_triangle_mesh(stl_path, base_mesh, write_ascii=False)

    car_elapsed = time.perf_counter() - car_start
    print(f"Done: {stl_path}  ({car_elapsed:.1f}s)")
    return base_mesh


def run_pipeline(cfg: dict) -> list:
    """Run pipeline on selected cars.

    PICK can be:
      - None or []: process all cars
      - [0, 2, 5]: process specific indices
      - [0]: process single car
    """
    pcd_files = sorted([f for f in os.listdir(cfg["PCD_DIR"]) if f.endswith(".pcd")])

    # Determine which cars to process
    pick = cfg.get("PICK")
    if pick is None or len(pick) == 0:
        indices = list(range(len(pcd_files)))
    else:
        indices = pick

    print(f"Processing {len(indices)} car(s): {indices}")

    total_start = time.perf_counter()
    results = []
    for idx in indices:
        if idx >= len(pcd_files):
            print(f"  Skipping index {idx}: out of range (only {len(pcd_files)} files)")
            continue

        pcd_path = os.path.join(cfg["PCD_DIR"], pcd_files[idx])
        car_name = pcd_files[idx].replace(".pcd", "")

        try:
            mesh = process_single_car(cfg, pcd_path, car_name)
            results.append((car_name, mesh))
        except Exception as e:
            print(f"  ERROR processing {car_name}: {e}")
            continue

    total_elapsed = time.perf_counter() - total_start
    print(f"\nCompleted {len(results)}/{len(indices)} cars in {total_elapsed:.1f}s")
    return results


if __name__ == "__main__":
    run_pipeline(CONFIG)

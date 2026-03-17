"""pipeline_v9_4_mirrors_detailed.py -- Main pipeline with mirror detail preservation.

Features:
  - Loads config from pipeline_config.yaml (all parameters overridable)
  - Saves intermediate states for debugging (cleaned PCD, pre-mesh cloud, post-Poisson mesh)
  - After Poisson, mirror vertices are snapped back to original scan positions

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v9_4_mirrors_detailed.py
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime

import numpy as np
import open3d as o3d
import yaml
from scipy.spatial import cKDTree

# ── Path setup ─────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

os.chdir(_HERE)

# ── Import shared functions ────────────────────────────────────────────────
from pipeline_v9_2 import (
    _percentile_feature_zones,
    _adaptive_thin_cloud,
    _detect_roof_gap,
    _generate_roof_patch,
    _generate_curved_bumper_patch,
    _detect_wheel_arch_z_pcd,
    _remove_side_points_below_curtain,
)

from pipeline_v9_4 import (
    _detect_mirrors_and_body_wall,
    _generate_smooth_side_walls,
    _generate_smooth_front_rear_walls,
    _generate_floor_only,
)


# ── Config loading ─────────────────────────────────────────────────────────

def load_config(config_path: str | None = None) -> dict:
    """Load configuration from YAML file.

    Falls back to pipeline_config.yaml next to this script if no path given.
    """
    if config_path is None:
        config_path = os.path.join(_HERE, "pipeline_config.yaml")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    return cfg


# ── Intermediate saving ────────────────────────────────────────────────────

def _should_save(cfg: dict, stage: str) -> bool:
    """Check if a given intermediate stage should be saved."""
    intermediates = cfg.get("save_intermediates", {})
    if not intermediates.get("enabled", False):
        return False
    return intermediates.get("stages", {}).get(stage, False)


def _save_intermediate(
    cfg: dict,
    car_name: str,
    ts: str,
    stage: str,
    geometry: o3d.geometry.PointCloud | o3d.geometry.TriangleMesh,
) -> None:
    """Save an intermediate geometry (point cloud or mesh) to disk."""
    out_dir = cfg.get("save_intermediates", {}).get("output_dir", "pcd-intermediates")
    car_dir = os.path.join(out_dir, car_name, ts)
    os.makedirs(car_dir, exist_ok=True)

    if isinstance(geometry, o3d.geometry.TriangleMesh):
        path = os.path.join(car_dir, f"{stage}.stl")
        o3d.io.write_triangle_mesh(path, geometry, write_ascii=False)
    else:
        path = os.path.join(car_dir, f"{stage}.pcd")
        o3d.io.write_point_cloud(path, geometry, write_ascii=False)

    print(f"    Saved {stage} -> {path}")


# ── Helper functions ───────────────────────────────────────────────────────

def _get_mirror_boxes(
    mirror_info: dict,
    mirror_y_margin: float = 0.05,
    mirror_x_margin: float = 0.10,
    mirror_z_min: float = 0.80,
) -> list:
    """Get bounding boxes for mirror regions."""
    mirror_boxes = []
    for side in ["left", "right"]:
        info = mirror_info.get(side)
        if info is None or not info["mirror_mask"].any():
            continue

        mi = np.where(info["mirror_mask"])[0]
        x_lo = info["x_centers"][mi[0]] - mirror_x_margin
        x_hi = info["x_centers"][mi[-1]] + mirror_x_margin
        y_boundary = info["y_boundary"]

        if side == "left":
            y_lo = y_boundary - 0.30  # mirrors protrude outward
            y_hi = y_boundary + mirror_y_margin
        else:
            y_lo = y_boundary - mirror_y_margin
            y_hi = y_boundary + 0.30

        mirror_boxes.append((x_lo, x_hi, y_lo, y_hi, mirror_z_min, side))
    return mirror_boxes


def _snap_mirror_vertices_to_raw(
    mesh: o3d.geometry.TriangleMesh,
    raw_pts: np.ndarray,
    mirror_boxes: list,
    snap_radius: float = 0.02,
) -> o3d.geometry.TriangleMesh:
    """Snap mesh vertices in mirror regions back to nearest raw scan points."""
    verts = np.asarray(mesh.vertices).copy()

    kdtree = cKDTree(raw_pts)

    in_mirror = np.zeros(len(verts), dtype=bool)
    for (x_lo, x_hi, y_lo, y_hi, z_min, side) in mirror_boxes:
        box_mask = (
            (verts[:, 0] >= x_lo) & (verts[:, 0] <= x_hi) &
            (verts[:, 1] >= y_lo) & (verts[:, 1] <= y_hi) &
            (verts[:, 2] >= z_min)
        )
        in_mirror |= box_mask

    mirror_indices = np.where(in_mirror)[0]
    if len(mirror_indices) == 0:
        print("    No mirror vertices found to snap")
        return mesh

    snapped_count = 0
    for v_idx in mirror_indices:
        dist, nearest_idx = kdtree.query(verts[v_idx])
        if dist < snap_radius:
            verts[v_idx] = raw_pts[nearest_idx]
            snapped_count += 1

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()

    print(f"    Snapped {snapped_count}/{len(mirror_indices)} mirror vertices to raw scan (radius={snap_radius}m)")
    return mesh


def _make_watertight(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Make mesh watertight by filling holes."""
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)

    try:
        import pymeshfix
        meshfix = pymeshfix.MeshFix(verts, faces)
        meshfix.repair()
        repaired = meshfix.mesh
        verts_fixed = repaired.points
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
        print("    WARNING: No watertight repair available")
        return mesh


# ── Main pipeline ──────────────────────────────────────────────────────────

def process_single_car(cfg: dict, pcd_path: str, car_name: str) -> o3d.geometry.TriangleMesh:
    """Process a single car PCD file."""
    from experiments.filipe.src import CleaningPipeline, PipelineParams
    from experiments.filipe.src import MeshingPipeline, MeshingParams

    car_start = time.perf_counter()
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"\nProcessing: {car_name} (mirror-detail mode)")

    # ── STEP 0: Load & Clean ──────────────────────────────────────────
    raw = o3d.io.read_point_cloud(pcd_path)

    cleaning_cfg = cfg.get("cleaning", {})
    pipeline = CleaningPipeline()
    result = pipeline.run(raw, PipelineParams(**cleaning_cfg))
    cleaned = result.cleaned_cloud
    pts_clean = np.asarray(cleaned.points)

    # ── SAVE: after_cleaning ──────────────────────────────────────────
    if _should_save(cfg, "after_cleaning"):
        _save_intermediate(cfg, car_name, ts, "1_after_cleaning", cleaned)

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

    # ── SAVE: pre_mesh_cloud ──────────────────────────────────────────
    if _should_save(cfg, "pre_mesh_cloud"):
        _save_intermediate(cfg, car_name, ts, "2_pre_mesh_cloud", meshing_cloud)

    # Build mesh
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

    # ── SAVE: after_poisson ───────────────────────────────────────────
    if _should_save(cfg, "after_poisson"):
        _save_intermediate(cfg, car_name, ts, "3_after_poisson", base_mesh)

    # ═══ MIRROR PRESERVATION: Snap mirror vertices to raw scan ═══
    mirror_boxes = _get_mirror_boxes(
        mirror_info,
        mirror_y_margin=cfg["MIRROR_Y_MARGIN"],
        mirror_x_margin=cfg["MIRROR_X_MARGIN"],
        mirror_z_min=cfg["MIRROR_Z_MIN"],
    )

    if mirror_boxes:
        base_mesh = _snap_mirror_vertices_to_raw(
            base_mesh,
            raw_pts=pts_clean,
            mirror_boxes=mirror_boxes,
            snap_radius=cfg["MIRROR_SNAP_RADIUS"],
        )

    # ── SAVE: after_mirror_snap ──────────────────────────────────────
    if _should_save(cfg, "after_mirror_snap"):
        _save_intermediate(cfg, car_name, ts, "4_after_mirror_snap", base_mesh)

    # Quick spike removal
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

    # Watertight repair
    if cfg.get("MAKE_WATERTIGHT", True):
        base_mesh = _make_watertight(base_mesh)

    # Export final STL
    stl_name = f"{car_name}_{cfg['VERSION']}_{ts}.stl"
    stl_path = os.path.join(cfg["OUT_DIR_MESHES"], stl_name)
    os.makedirs(cfg["OUT_DIR_MESHES"], exist_ok=True)
    o3d.io.write_triangle_mesh(stl_path, base_mesh, write_ascii=False)

    car_elapsed = time.perf_counter() - car_start
    print(f"Done: {stl_path}  ({car_elapsed:.1f}s)")
    return base_mesh


def run_pipeline(cfg: dict | None = None) -> list:
    """Run pipeline on selected cars.

    If cfg is None, loads from pipeline_config.yaml.

    PICK can be:
      - None or []: process all cars
      - [0, 2, 5]: process specific indices
      - [0]: process single car
      - "latest": process the most recently modified PCD file
    """
    if cfg is None:
        cfg = load_config()

    pcd_dir = cfg["PCD_DIR"]
    pcd_files = sorted([f for f in os.listdir(pcd_dir) if f.endswith(".pcd")])

    pick = cfg.get("PICK")
    if pick == "latest":
        # Find the most recently modified PCD file
        newest = max(pcd_files, key=lambda f: os.path.getmtime(os.path.join(pcd_dir, f)))
        indices = [pcd_files.index(newest)]
        print(f"Latest file: {newest}")
    elif pick is None or (isinstance(pick, list) and len(pick) == 0):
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
    run_pipeline()

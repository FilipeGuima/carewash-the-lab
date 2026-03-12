"""pipeline_v9_3_filling.py -- Mirror-anchored side wall filling.

V9.3 key changes vs V9.2:
  - Detects mirrors from the cleaned PCD (Y-extreme protrusion in front half).
  - Finds the body wall Y at the mirror base (the door panel surface).
  - Creates a 2D Y-depth-map side wall starting at the mirror X position all
    the way to the rear of the car, from roof height down to z=0 -- overlapping
    with the lower curtain/skirt wall for seamless connection.
  - Gaussian-smoothed depth map eliminates EDT artifacts.
  - Mirror X columns are blanked and filled from non-mirror neighbors so the
    wall sits BEHIND the mirror, letting it protrude naturally.

Run from repo root or from experiments/filipe/:
    python experiments/filipe/pipeline_v9_3_filling.py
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
from scipy.interpolate import interp1d
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree, ConvexHull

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
    _generate_wall_and_floor_points,
    _smooth_preserve_features,
    _remove_mirror_floaters,
    _count_boundary_edges,
    _save_diagnostic,
)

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

    # Mirror detection
    MIRROR_STRIP_WIDTH=0.20,          # 20cm strip at each Y extreme
    MIRROR_X_BIN_SIZE=0.03,           # 3cm bins along car length
    MIRROR_PROTRUSION_THRESH=0.10,    # 10cm to count as mirror
    MIRROR_FRONT_X_PCT=45.0,          # only search mirrors in front 45% of X

    # Side wall (mirror -> rear, roof -> floor)
    SIDE_WALL_X_RES=0.02,             # 2cm grid along car length
    SIDE_WALL_Z_RES=0.02,             # 2cm grid along car height
    SIDE_WALL_OFFSET=0.005,           # 5mm outward nudge for Poisson
    SIDE_WALL_SMOOTH_SIGMA=5.0,       # Gaussian smooth sigma (in grid cells)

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
    WALL_SPACING=0.02,
    WALL_CONTOUR_RES=0.02,
    WALL_HULL_ALPHA=0.3,
    WALL_HULL_INSET=0.03,
    ARCH_MARGIN=0.10,
    CURTAIN_Z_MIN=0.70,               # minimum curtain Z fallback

    # Output
    OUT_DIR_MESHES="pcd-meshes",
    OUT_DIR_TUNING="tuning-results",
    VERSION="v9.3",
)


# ── V9.3: Mirror detection ────────────────────────────────────────────────

def _detect_mirrors(
    pts: np.ndarray,
    zones: dict,
    curtain_z: float,
    strip_width: float = 0.20,
    x_bin_size: float = 0.03,
    protrusion_thresh: float = 0.10,
    mirror_front_x_pct: float = 45.0,
) -> dict:
    """Detect mirror protrusions and find the body wall Y at each X bin.

    For each side (left/right):
      1. Sample a 20cm Y strip above curtain_z.
      2. Bin along X.  Measure protrusion per bin.
      3. Only front portion of car can be mirror (avoids wheel arches).
      4. Mirror X bins get body_wall_y interpolated from non-mirror neighbors.

    Returns dict with 'left'/'right' sub-dicts or None.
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

        # Find the rear edge of the mirror (wall starts behind mirror)
        mirror_rear_x = None
        if mirror_mask.any():
            mi = np.where(mirror_mask)[0]
            mirror_rear_x = float(x_edges[mi[-1] + 1])  # rear edge of last mirror bin

        n_m = int(mirror_mask.sum())
        print(f"    Mirror detect {side}: {n_m} mirror bins / {n_bins} total")
        if mirror_rear_x is not None:
            print(f"      Mirror rear edge at X={mirror_rear_x:.3f}m  "
                  f"max protrusion: {protrusion[mirror_mask].max()*100:.1f}cm")

        results[side] = dict(
            body_wall_y=body_wall_y,
            mirror_mask=mirror_mask,
            x_centers=x_centers,
            x_edges=x_edges,
            protrusion=protrusion,
            mirror_rear_x=mirror_rear_x,
        )

    return results


# ── V9.3: Side wall from mirror -> rear, roof -> floor ─────────────────────

def _generate_side_wall_mirror_to_rear(
    pts: np.ndarray,
    mirror_info: dict,
    zones: dict,
    z_floor: float = 0.0,
    z_top: float | None = None,
    x_res: float = 0.02,
    z_res: float = 0.02,
    wall_offset: float = 0.005,
    strip_width: float = 0.20,
    smooth_sigma: float = 5.0,
) -> o3d.geometry.PointCloud:
    """Build a 2D depth-map side wall covering the full side of the car.

    For each side:
      1. Define X range: front -> rear of car.
      2. Define Z range: z_floor -> z_top (roof height).
      3. Build an (X, Z) grid. For each cell, Y = body surface depth from scan.
      4. Mirror X columns are blanked and filled by EDT from neighbors (body depth).
      5. Gaussian smooth the depth map for clean surfaces.
      6. Generate dense point cloud with outward normals.

    The wall overlaps the lower curtain/skirt so there are no gaps.
    Mirror protrusions naturally extend past the body-depth wall.
    """
    if z_top is None:
        z_top = zones.get("roof_fill_z", 1.8)

    all_pts_list = []
    all_nrm_list = []

    for side, is_left in [("left", True), ("right", False)]:
        info = mirror_info.get(side)
        if info is None:
            continue

        y_boundary = zones["mirror_y_lo"] if is_left else zones["mirror_y_hi"]

        # --- X range: full side (front to rear) ---
        x_start = float(np.percentile(pts[:, 0], 2))
        x_end = float(np.percentile(pts[:, 0], 98))

        if x_end - x_start < 0.1:
            print(f"    Side wall {side}: X range too small, skipping")
            continue

        # --- Sample strip points (full height, full X range) ---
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

        # Only points in the wall X range
        x_mask = (pts[:, 0] >= x_start) & (pts[:, 0] <= x_end)
        side_pts = pts[strip_mask & x_mask]

        if len(side_pts) < 50:
            print(f"    Side wall {side}: too few strip points ({len(side_pts)})")
            continue

        # --- Build XZ grid with Y depth ---
        n_x = max(2, int((x_end - x_start) / x_res))
        n_z = max(2, int((z_top - z_floor) / z_res))

        xi = np.clip(((side_pts[:, 0] - x_start) / x_res).astype(int), 0, n_x - 1)
        zi = np.clip(((side_pts[:, 2] - z_floor) / z_res).astype(int), 0, n_z - 1)

        cell_ys = defaultdict(list)
        for i in range(len(side_pts)):
            cell_ys[(xi[i], zi[i])].append(side_pts[i, 1])

        depth_map = np.full((n_x, n_z), np.nan)
        for (cx, cz), ys in cell_ys.items():
            ys_arr = np.array(ys)
            if len(ys_arr) < 3:
                continue
            if is_left:
                depth_map[cx, cz] = np.percentile(ys_arr, 80)
            else:
                depth_map[cx, cz] = np.percentile(ys_arr, 20)

        # --- Blank mirror X columns -> EDT fills from body neighbors ---
        mirror_mask_1d = info["mirror_mask"]
        x_edges_1d = info["x_edges"]
        x_grid_centers = x_start + (np.arange(n_x) + 0.5) * x_res

        mirror_x_2d = np.zeros(n_x, dtype=bool)
        for i in range(len(mirror_mask_1d)):
            if mirror_mask_1d[i]:
                in_bin = (x_grid_centers >= x_edges_1d[i]) & (
                    x_grid_centers < x_edges_1d[i + 1]
                )
                mirror_x_2d |= in_bin

        n_mirror_cols = int(mirror_x_2d.sum())
        for ix in range(n_x):
            if mirror_x_2d[ix]:
                depth_map[ix, :] = np.nan

        # --- EDT fill + Gaussian smooth ---
        valid = ~np.isnan(depth_map)
        n_valid = int(valid.sum())
        if n_valid < 4:
            print(f"    Side wall {side}: too few valid cells ({n_valid})")
            continue

        _, nearest_idx = distance_transform_edt(~valid, return_indices=True)
        depth_filled = depth_map[nearest_idx[0], nearest_idx[1]]
        depth_filled = gaussian_filter(depth_filled, sigma=smooth_sigma)

        # Outward offset
        if is_left:
            depth_filled -= wall_offset
        else:
            depth_filled += wall_offset

        # --- Generate points ---
        xs = x_start + (np.arange(n_x) + 0.5) * x_res
        zs = z_floor + (np.arange(n_z) + 0.5) * z_res
        xg, zg = np.meshgrid(xs, zs, indexing="ij")

        patch_xyz = np.column_stack([xg.ravel(), depth_filled.ravel(), zg.ravel()])
        patch_nrm = np.zeros_like(patch_xyz)
        patch_nrm[:, 1] = -1.0 if is_left else 1.0

        all_pts_list.append(patch_xyz)
        all_nrm_list.append(patch_nrm)

        y_range = depth_filled.max() - depth_filled.min()
        print(f"    Side wall {side}: X=[{x_start:.2f},{x_end:.2f}]  "
              f"grid {n_x}×{n_z} = {len(patch_xyz):,} pts  "
              f"Y range={y_range:.3f}m  valid={n_valid}/{n_x*n_z}  "
              f"mirror_blanked={n_mirror_cols} cols")

    if not all_pts_list:
        print("    WARNING: No side walls generated")
        return o3d.geometry.PointCloud()

    combined_pts = np.vstack(all_pts_list)
    combined_nrm = np.vstack(all_nrm_list)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(combined_pts)
    pcd.normals = o3d.utility.Vector3dVector(combined_nrm)
    print(f"    Total side wall points: {len(combined_pts):,}")
    return pcd


# ── Main pipeline (follows V9.2 structure) ─────────────────────────────────

def run_pipeline(cfg: dict) -> None:
    from experiments.filipe.src import CleaningPipeline, PipelineParams
    from experiments.filipe.src import MeshingPipeline, MeshingParams
    from experiments.filipe.src import MeshRepairer

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    pcd_files = sorted([f for f in os.listdir(cfg["PCD_DIR"]) if f.endswith(".pcd")])
    pcd_path = os.path.join(cfg["PCD_DIR"], pcd_files[cfg["PICK"]])
    car_name = pcd_files[cfg["PICK"]].replace(".pcd", "")

    print("=" * 65)
    print(f"Pipeline {cfg['VERSION'].upper()}  --  {car_name}")
    print("  Mirror-anchored side walls (mirror -> rear, roof -> floor)")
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

    # ── STEP 3: Compute curtain Z from full cleaned PCD ─────────────
    print("\n[3] Computing curtain Z from full cleaned PCD...")
    curtain_z = _detect_wheel_arch_z_pcd(
        pts_clean, zones,
        z_floor=cfg["Z_FLOOR"],
        percentile=cfg["CURTAIN_Z_PERCENTILE"],
        arch_margin=cfg["ARCH_MARGIN"],
    )
    curtain_z = max(curtain_z, cfg["CURTAIN_Z_MIN"])
    print(f"    (clamped min={cfg['CURTAIN_Z_MIN']:.2f}m) -> curtain_z={curtain_z:.3f}m")

    # ── STEP 3a: Detect mirrors from PCD ────────────────────────────
    print("\n[3a] Detecting mirrors from cleaned PCD...")
    mirror_info = _detect_mirrors(
        pts_clean, zones, curtain_z,
        strip_width=cfg["MIRROR_STRIP_WIDTH"],
        x_bin_size=cfg["MIRROR_X_BIN_SIZE"],
        protrusion_thresh=cfg["MIRROR_PROTRUSION_THRESH"],
        mirror_front_x_pct=cfg["MIRROR_FRONT_X_PCT"],
    )

    # ── STEP 3b: Remove side-zone points below curtain Z ───────────
    print("\n[3b] Removing side-zone points below curtain Z...")
    meshing_cloud = _remove_side_points_below_curtain(meshing_cloud, zones, curtain_z)

    # ── STEP 3c: Generate side walls (mirror -> rear, roof -> floor) ──
    print("\n[3c] Generating side walls (mirror -> rear, roof -> floor)...")
    side_wall_pcd = _generate_side_wall_mirror_to_rear(
        pts=pts_clean,
        mirror_info=mirror_info,
        zones=zones,
        z_floor=cfg["Z_FLOOR"],
        z_top=zones["roof_fill_z"],
        x_res=cfg["SIDE_WALL_X_RES"],
        z_res=cfg["SIDE_WALL_Z_RES"],
        wall_offset=cfg["SIDE_WALL_OFFSET"],
        strip_width=cfg["MIRROR_STRIP_WIDTH"],
        smooth_sigma=cfg["SIDE_WALL_SMOOTH_SIGMA"],
    )
    if len(side_wall_pcd.points) > 0:
        n_before = len(meshing_cloud.points)
        meshing_cloud = meshing_cloud + side_wall_pcd
        print(f"    Merged: {n_before:,} + {len(side_wall_pcd.points):,} = {len(meshing_cloud.points):,}")

    # ── STEP 3d: Generate wall + floor points (full perimeter) ──────
    print("\n[3d] Generating perimeter walls + floor...")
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

    # ── STEP 4: Poisson reconstruction ──────────────────────────────
    print("\n[4] Poisson reconstruction (car + side walls + skirt + floor)...")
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
    print(f"    Removed {spike.sum():,} spikes -> {len(smoothed.vertices):,} V, "
          f"{len(smoothed.triangles):,} T")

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
    print(f"Curtain Z: {curtain_z:.3f}m")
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

    multi_path = os.path.join(cfg["OUT_DIR_TUNING"],
                               f"{car_name}_{cfg['VERSION']}_multi_view_{ts}.png")
    grid.save(multi_path, quality=95)
    print(f"    Saved: {multi_path}")

    # Scatter diagnostic
    diag_path = os.path.join(cfg["OUT_DIR_TUNING"],
                              f"{car_name}_{cfg['VERSION']}_diagnostic_{ts}.png")
    _save_diagnostic(
        stages=[
            ("Cleaned PCD", cleaned),
            ("After patches + side walls", meshing_cloud),
            ("Final mesh", mesh_final),
        ],
        title=(f"{cfg['VERSION'].upper()}  {car_name}  curtain_z={curtain_z:.3f}  "
               f"boundary={n_boundary}"),
        save_path=diag_path,
    )

    print(f"\nDone.")
    print(f"  Multi-view : {multi_path}")
    print(f"  Diagnostic : {diag_path}")
    return mesh_final


if __name__ == "__main__":
    run_pipeline(CONFIG)

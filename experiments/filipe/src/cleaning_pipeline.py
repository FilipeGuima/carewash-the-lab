"""Cleaning pipeline extracted from the notebook as a callable class.

Faithfully replicates the 9-step clean-then-recover pipeline from
``experiments/filipe/filipe.ipynb`` (cells 4-11) so it can be driven
programmatically by the hyperparameter tuner.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


# ── Data classes ──────────────────────────────────────────────


@dataclass(frozen=True)
class PipelineParams:
    """All tunable + fixed parameters for the cleaning pipeline."""

    # Tunable hyperparameters
    voxel_size: float = 0.005
    ransac_dist: float = 0.02
    stat_nb: int = 20
    stat_std: float = 2.0
    rad_nb: int = 6
    rad_r: float = 0.03
    dbscan_eps: float = 0.05
    dbscan_min: int = 50
    dbscan_min_cluster: int = 500
    recovery_radius: float = 0.001

    # Normal-based floor filter
    normal_z_thresh: float = 0.85
    normal_filter_z_max: float = 0.5

    # Z-histogram floor band removal
    floor_band_bin_size: float = 0.02
    floor_band_width: float = 0.05
    floor_band_search_max: float = 0.5

    # DBSCAN cluster strategy
    # True  → keep only the single largest cluster (original behaviour,
    #          safe for clean single-object scans).
    # False → keep ALL clusters with >= dbscan_min_cluster points
    #          (better for fragmented scans where mirrors or bumpers
    #          end up in a separate DBSCAN component).
    dbscan_keep_largest_only: bool = True

    # Fixed (geometric / scanner-dependent)
    z_min: float = -0.05
    z_max: float = 2.0
    max_planes: int = 5
    min_plane_pts: int = 5000

    def to_json(self, path: str) -> None:
        """Save parameters to a JSON file."""
        Path(path).write_text(
            json.dumps(asdict(self), indent=2), encoding="utf-8"
        )

    @classmethod
    def from_json(cls, path: str) -> "PipelineParams":
        """Load parameters from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass
class PipelineStepResult:
    """Records the outcome of a single pipeline step."""

    name: str
    points_before: int
    points_after: int

    @property
    def points_removed(self) -> int:
        """Number of points removed in this step."""
        return self.points_before - self.points_after


@dataclass
class PipelineResult:
    """Holds every artifact produced by a pipeline run."""

    raw_cloud: o3d.geometry.PointCloud
    cleaned_cloud: o3d.geometry.PointCloud
    guide_cloud: o3d.geometry.PointCloud
    step_log: List[PipelineStepResult] = field(default_factory=list)
    params: Optional[PipelineParams] = None


# ── Pipeline ──────────────────────────────────────────────────


class CleaningPipeline:
    """Nine-step clean-then-recover pipeline.

    Usage::

        pipeline = CleaningPipeline()
        result = pipeline.run(raw_cloud, PipelineParams(voxel_size=0.004))
    """

    def run(
        self,
        raw_cloud: o3d.geometry.PointCloud,
        params: PipelineParams = PipelineParams(),
    ) -> PipelineResult:
        """Execute the full 9-step pipeline and return the result.

        Args:
            raw_cloud: The original, unmodified point cloud.
            params: Hyperparameters controlling each step.

        Returns:
            A ``PipelineResult`` with cleaned cloud, guide cloud, and step log.
        """
        step_log: List[PipelineStepResult] = []
        pcd = raw_cloud  # alias — raw_cloud stays untouched

        # Step 1 — Voxel downsample → guide cloud
        pcd, step = self._voxel_downsample(pcd, params)
        step_log.append(step)

        # Step 2 — Normal estimation (no point-count change)
        pcd = self._estimate_normals(pcd, params)

        # Step 3 — RANSAC plane removal
        pcd, step = self._ransac_plane_removal(pcd, params)
        step_log.append(step)

        # Step 4 — Normal-based floor filtering
        pcd, step = self._normal_floor_filter(pcd, params)
        step_log.append(step)

        # Step 5 — Z-axis crop
        pcd, step = self._z_crop(pcd, params)
        step_log.append(step)

        # Step 6 — Statistical outlier removal
        pcd, step = self._statistical_outlier_removal(pcd, params)
        step_log.append(step)

        # Step 7 — Radius outlier removal
        pcd, step = self._radius_outlier_removal(pcd, params)
        step_log.append(step)

        # Step 8 — DBSCAN clustering → keep largest
        pcd, step = self._dbscan_clustering(pcd, params)
        step_log.append(step)

        guide_cloud = pcd  # this is the cleaned guide

        # Step 9 — Raw recovery via KDTree
        cleaned, step = self._raw_recovery(raw_cloud, guide_cloud, params)
        step_log.append(step)

        # Step 10 — Post-recovery normal floor filter (fresh normals)
        cleaned = self._estimate_normals(cleaned, params)
        cleaned, step = self._normal_floor_filter(cleaned, params)
        step = PipelineStepResult(
            "Post-recovery floor filter", step.points_before, step.points_after
        )
        step_log.append(step)

        # Step 11 — Z-histogram floor band removal
        cleaned, step = self._floor_band_removal(cleaned, params)
        step_log.append(step)

        return PipelineResult(
            raw_cloud=raw_cloud,
            cleaned_cloud=cleaned,
            guide_cloud=guide_cloud,
            step_log=step_log,
            params=params,
        )

    # ── Individual steps ──────────────────────────────────────

    @staticmethod
    def _voxel_downsample(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Step 1: Voxel downsample to create a coarse guide cloud."""
        before = len(pcd.points)
        pcd_down = pcd.voxel_down_sample(voxel_size=params.voxel_size)
        after = len(pcd_down.points)
        return pcd_down, PipelineStepResult("Voxel downsample", before, after)

    @staticmethod
    def _estimate_normals(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> o3d.geometry.PointCloud:
        """Step 2: Estimate normals (required for RANSAC)."""
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.03, max_nn=30
            )
        )
        return pcd

    @staticmethod
    def _ransac_plane_removal(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Step 3: Iterative RANSAC plane segmentation.

        Removes floor, ceiling, and wall planes.  Stops when a detected
        plane looks like it belongs to the car (horizontal at car height)
        or when the plane is too small.
        """
        before = len(pcd.points)

        for _ in range(params.max_planes):
            if len(pcd.points) < params.min_plane_pts:
                break

            plane_model, inliers = pcd.segment_plane(
                distance_threshold=params.ransac_dist,
                ransac_n=3,
                num_iterations=1000,
            )

            if len(inliers) < params.min_plane_pts:
                break

            a, b, c, d = plane_model
            normal = np.array([a, b, c])
            normal /= np.linalg.norm(normal)
            z_comp = abs(normal[2])

            plane_pts = np.asarray(pcd.select_by_index(inliers).points)
            z_median = float(np.median(plane_pts[:, 2]))

            is_horizontal = z_comp > 0.8
            is_vertical = z_comp < 0.3

            is_floor_or_ceiling = is_horizontal and (
                z_median < 0.3 or z_median > 2.0
            )
            is_wall = is_vertical and len(inliers) > 5000

            if is_floor_or_ceiling or is_wall:
                pcd = pcd.select_by_index(inliers, invert=True)
            else:
                # Plane belongs to the car — stop removing
                break

        after = len(pcd.points)
        return pcd, PipelineStepResult("RANSAC planes", before, after)

    @staticmethod
    def _normal_floor_filter(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Step 4: Remove floor remnants based on surface normal orientation.

        Points with near-vertical normals (|normal_z| > threshold) below a
        height cutoff are classified as floor remnants and removed.  Car body
        panels have outward-facing normals; floor points face straight up.
        """
        before = len(pcd.points)

        if not pcd.has_normals():
            return pcd, PipelineStepResult("Normal floor filter", before, before)

        normals = np.asarray(pcd.normals)
        pts = np.asarray(pcd.points)

        normal_z_abs = np.abs(normals[:, 2])
        is_vertical = normal_z_abs > params.normal_z_thresh
        is_low = pts[:, 2] < params.normal_filter_z_max

        is_floor = is_vertical & is_low
        keep_mask = ~is_floor

        pcd = pcd.select_by_index(np.where(keep_mask)[0])
        after = len(pcd.points)
        return pcd, PipelineStepResult("Normal floor filter", before, after)

    @staticmethod
    def _floor_band_removal(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Remove the floor by detecting the lowest dense band in the Z-histogram.

        Bins the Z-values, finds the first bin from the bottom that has a
        significant number of points (the floor), then removes all points
        within ``floor_band_width`` of that bin.  Uses the lowest peak
        rather than the global maximum so it targets the floor, not the
        car body panels.
        """
        before = len(pcd.points)
        pts = np.asarray(pcd.points)

        if len(pts) == 0:
            return pcd, PipelineStepResult("Floor band removal", before, before)

        z_vals = pts[:, 2]
        z_lo, z_hi = float(z_vals.min()), float(params.floor_band_search_max)

        if z_lo >= z_hi:
            return pcd, PipelineStepResult("Floor band removal", before, before)

        bin_size = params.floor_band_bin_size
        bins = np.arange(z_lo, z_hi + bin_size, bin_size)

        if len(bins) < 2:
            return pcd, PipelineStepResult("Floor band removal", before, before)

        counts, edges = np.histogram(z_vals, bins=bins)

        # Find the first (lowest Z) bin with a meaningful number of points.
        # "Meaningful" = at least 10% of the densest bin's count.
        threshold = counts.max() * 0.10
        floor_idx = None
        for i in range(len(counts)):
            if counts[i] >= threshold:
                floor_idx = i
                break

        if floor_idx is None:
            return pcd, PipelineStepResult("Floor band removal", before, before)

        floor_z = float((edges[floor_idx] + edges[floor_idx + 1]) / 2.0)

        half_w = params.floor_band_width / 2.0
        is_floor = (z_vals >= floor_z - half_w) & (z_vals <= floor_z + half_w)
        keep_mask = ~is_floor

        pcd = pcd.select_by_index(np.where(keep_mask)[0])
        after = len(pcd.points)
        return pcd, PipelineStepResult("Floor band removal", before, after)

    @staticmethod
    def _z_crop(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Step 4: Z-axis cropping."""
        before = len(pcd.points)
        pts = np.asarray(pcd.points)
        z_mask = (pts[:, 2] >= params.z_min) & (pts[:, 2] <= params.z_max)
        pcd = pcd.select_by_index(np.where(z_mask)[0])
        after = len(pcd.points)
        return pcd, PipelineStepResult("Z-crop", before, after)

    @staticmethod
    def _statistical_outlier_removal(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Step 5: Statistical outlier removal."""
        before = len(pcd.points)
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=params.stat_nb, std_ratio=params.stat_std
        )
        after = len(pcd.points)
        return pcd, PipelineStepResult("Statistical outlier", before, after)

    @staticmethod
    def _radius_outlier_removal(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Step 6: Radius outlier removal."""
        before = len(pcd.points)
        pcd, _ = pcd.remove_radius_outlier(
            nb_points=params.rad_nb, radius=params.rad_r
        )
        after = len(pcd.points)
        return pcd, PipelineStepResult("Radius outlier", before, after)

    @staticmethod
    def _dbscan_clustering(
        pcd: o3d.geometry.PointCloud, params: PipelineParams
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Step 7: DBSCAN — keep all clusters above a minimum size.

        Small noise clusters are dropped, but feature-sized clusters
        (mirrors, antennas, etc.) are preserved.
        """
        before = len(pcd.points)
        labels = np.array(
            pcd.cluster_dbscan(
                eps=params.dbscan_eps,
                min_points=params.dbscan_min,
                print_progress=False,
            )
        )

        if labels.max() < 0:
            # All noise — return empty cloud
            pcd = pcd.select_by_index([])
        elif params.dbscan_keep_largest_only:
            # Original behaviour: keep only the single largest cluster
            unique, counts = np.unique(labels[labels >= 0], return_counts=True)
            largest_label = unique[np.argmax(counts)]
            pcd = pcd.select_by_index(np.where(labels == largest_label)[0])
        else:
            # Multi-cluster: keep all clusters >= dbscan_min_cluster points.
            # Better for fragmented scans where features (mirrors, bumpers)
            # form a separate DBSCAN component from the car body.
            unique, counts = np.unique(labels[labels >= 0], return_counts=True)
            keep_labels = unique[counts >= params.dbscan_min_cluster]
            if len(keep_labels) == 0:
                # Fallback: keep the largest even if below threshold
                keep_labels = unique[np.argmax(counts):np.argmax(counts) + 1]
            keep_mask = np.isin(labels, keep_labels)
            pcd = pcd.select_by_index(np.where(keep_mask)[0])

        after = len(pcd.points)
        return pcd, PipelineStepResult("DBSCAN cluster", before, after)

    @staticmethod
    def _raw_recovery(
        raw_cloud: o3d.geometry.PointCloud,
        guide_cloud: o3d.geometry.PointCloud,
        params: PipelineParams,
    ) -> tuple[o3d.geometry.PointCloud, PipelineStepResult]:
        """Step 8: Recover raw-density points near the cleaned guide."""
        guide_pts = np.asarray(guide_cloud.points)
        raw_pts = np.asarray(raw_cloud.points)

        if len(guide_pts) == 0:
            empty = o3d.geometry.PointCloud()
            return empty, PipelineStepResult("Raw recovery", len(raw_pts), 0)

        guide_tree = cKDTree(guide_pts)
        distances, _ = guide_tree.query(raw_pts, k=1)
        keep_mask = distances <= params.recovery_radius
        cleaned = raw_cloud.select_by_index(np.where(keep_mask)[0])

        return cleaned, PipelineStepResult(
            "Raw recovery", len(raw_pts), len(cleaned.points)
        )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.cleaning_pipeline <path_to.pcd>")
        sys.exit(1)

    path = sys.argv[1]
    cloud = o3d.io.read_point_cloud(path)
    print(f"Loaded {len(cloud.points):,} points from {path}")

    pipeline = CleaningPipeline()
    result = pipeline.run(cloud)

    print(f"\n{'Step':<25} {'Before':>10} {'After':>10} {'Removed':>10}")
    print("-" * 58)
    for s in result.step_log:
        print(
            f"{s.name:<25} {s.points_before:>10,} {s.points_after:>10,} "
            f"{s.points_removed:>10,}"
        )
    print(f"\nFinal cleaned cloud: {len(result.cleaned_cloud.points):,} points")

"""Self-referential quality metrics for evaluating point cloud cleaning.

All metrics follow a **lower-is-better** convention so that Optuna can
minimize the composite loss directly.  No ground-truth reference cloud
is needed — each metric measures a geometric property that predicts how
well the cloud will mesh (BPA / Poisson).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


# ── Metric interface ──────────────────────────────────────────


class QualityMetric(ABC):
    """Base class for all point-cloud quality metrics."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short, human-readable identifier."""

    @abstractmethod
    def compute(
        self,
        cleaned: o3d.geometry.PointCloud,
        raw: o3d.geometry.PointCloud,
    ) -> float:
        """Return a scalar score (lower is better).

        Args:
            cleaned: The cleaned/recovered point cloud.
            raw: The original raw point cloud (used by some metrics for
                 reference, e.g. coverage).
        """


# ── Concrete metrics ─────────────────────────────────────────


class SurfaceRoughnessMetric(QualityMetric):
    """Measures local surface smoothness via PCA residuals.

    For a sample of points, fits a local plane to the k-nearest neighbors
    using PCA and measures the RMS distance of neighbors to that plane.
    BPA / Poisson reconstruction needs locally planar surfaces.
    """

    name = "roughness"

    def __init__(self, k: int = 30, sample_size: int = 5000) -> None:
        self._k = k
        self._sample_size = sample_size

    def compute(
        self,
        cleaned: o3d.geometry.PointCloud,
        raw: o3d.geometry.PointCloud,
    ) -> float:
        pts = np.asarray(cleaned.points)
        n = len(pts)
        if n < self._k + 1:
            return 1.0  # degenerate cloud

        rng = np.random.default_rng(42)
        sample_n = min(self._sample_size, n)
        indices = rng.choice(n, sample_n, replace=False)

        tree = cKDTree(pts)
        residuals: List[float] = []

        for idx in indices:
            _, nn_idx = tree.query(pts[idx], k=self._k + 1)
            neighbors = pts[nn_idx]
            centroid = neighbors.mean(axis=0)
            centered = neighbors - centroid
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            normal = vt[2]  # smallest singular value direction
            dists = np.abs(centered @ normal)
            residuals.append(float(np.sqrt(np.mean(dists**2))))

        return float(np.mean(residuals))


class CoverageMetric(QualityMetric):
    """Measures spatial completeness — fraction of occupied voxels lost.

    Voxelizes both the z-filtered raw cloud and the cleaned cloud at a
    coarse resolution, then computes 1 − (cleaned_voxels / raw_voxels).
    Missing voxels predict holes in the mesh.
    """

    name = "coverage"

    def __init__(self, voxel_size: float = 0.02) -> None:
        self._voxel_size = voxel_size

    def compute(
        self,
        cleaned: o3d.geometry.PointCloud,
        raw: o3d.geometry.PointCloud,
    ) -> float:
        raw_pts = np.asarray(raw.points)
        clean_pts = np.asarray(cleaned.points)

        if len(clean_pts) == 0:
            return 1.0

        # Z-filter raw to the same envelope as cleaned
        z_min, z_max = clean_pts[:, 2].min(), clean_pts[:, 2].max()
        z_mask = (raw_pts[:, 2] >= z_min) & (raw_pts[:, 2] <= z_max)
        raw_filtered = raw_pts[z_mask]

        if len(raw_filtered) == 0:
            return 0.0

        def _voxel_keys(pts: np.ndarray) -> set:
            quantized = np.floor(pts / self._voxel_size).astype(np.int64)
            return set(map(tuple, quantized))

        raw_voxels = _voxel_keys(raw_filtered)
        clean_voxels = _voxel_keys(clean_pts)

        if len(raw_voxels) == 0:
            return 0.0

        coverage = len(clean_voxels & raw_voxels) / len(raw_voxels)
        return 1.0 - coverage  # lower is better → 0 = perfect coverage


class DensityUniformityMetric(QualityMetric):
    """Measures evenness of point distribution (coefficient of variation).

    For a sample of points, counts neighbors within a fixed radius and
    computes CV = std / mean of the neighbor counts.  BPA needs uniform
    density for a correct ball radius.
    """

    name = "density_cv"

    def __init__(self, radius: float = 0.02, sample_size: int = 5000) -> None:
        self._radius = radius
        self._sample_size = sample_size

    def compute(
        self,
        cleaned: o3d.geometry.PointCloud,
        raw: o3d.geometry.PointCloud,
    ) -> float:
        pts = np.asarray(cleaned.points)
        n = len(pts)
        if n < 10:
            return 1.0

        rng = np.random.default_rng(42)
        sample_n = min(self._sample_size, n)
        indices = rng.choice(n, sample_n, replace=False)

        tree = cKDTree(pts)
        counts = np.array(
            [len(tree.query_ball_point(pts[i], self._radius)) for i in indices],
            dtype=np.float64,
        )

        mean = counts.mean()
        if mean < 1e-9:
            return 1.0
        return float(counts.std() / mean)


class RetentionPenaltyMetric(QualityMetric):
    """Asymmetric penalty around a target retention ratio.

    Too aggressive cleaning (low ratio) risks losing car surfaces →
    quadratic penalty.  Too lax cleaning (high ratio) keeps noise →
    linear penalty.
    """

    name = "retention"

    def __init__(self, target_ratio: float = 0.20) -> None:
        self._target = target_ratio

    def compute(
        self,
        cleaned: o3d.geometry.PointCloud,
        raw: o3d.geometry.PointCloud,
    ) -> float:
        n_raw = len(raw.points)
        n_clean = len(cleaned.points)

        if n_raw == 0:
            return 1.0

        ratio = n_clean / n_raw
        diff = ratio - self._target

        if diff < 0:
            # Too aggressive — quadratic penalty
            return float(diff**2 * 10.0)
        else:
            # Too lax — linear penalty
            return float(abs(diff) * 0.5)


class ClusterCompactnessMetric(QualityMetric):
    """Measures fragmentation of the cleaned cloud.

    Runs DBSCAN and computes 1 − (largest_cluster / total_non_noise).
    Fragmented clouds produce disconnected mesh patches.
    """

    name = "fragmentation"

    def __init__(self, eps: float = 0.03, min_points: int = 30) -> None:
        self._eps = eps
        self._min_points = min_points

    def compute(
        self,
        cleaned: o3d.geometry.PointCloud,
        raw: o3d.geometry.PointCloud,
    ) -> float:
        n = len(cleaned.points)
        if n < self._min_points:
            return 1.0

        labels = np.array(
            cleaned.cluster_dbscan(
                eps=self._eps,
                min_points=self._min_points,
                print_progress=False,
            )
        )

        non_noise_mask = labels >= 0
        n_non_noise = non_noise_mask.sum()

        if n_non_noise == 0:
            return 1.0

        unique, counts = np.unique(labels[non_noise_mask], return_counts=True)
        largest = int(counts.max())

        return 1.0 - (largest / n_non_noise)


# ── Composite scorer ──────────────────────────────────────────


@dataclass
class MetricWeights:
    """Weights for each metric in the composite loss."""

    roughness: float = 100.0
    coverage: float = 2.0
    density_cv: float = 1.0
    retention: float = 5.0
    fragmentation: float = 1.0



class CompositeScorer:
    """Combines multiple quality metrics into a single loss value.

    Usage::

        scorer = CompositeScorer()
        loss, breakdown = scorer.score(cleaned_cloud, raw_cloud)
    """

    def __init__(
        self,
        weights: MetricWeights = MetricWeights(),
        metrics: List[QualityMetric] | None = None,
    ) -> None:
        self._weights = weights
        self._metrics: List[QualityMetric] = metrics or [
            SurfaceRoughnessMetric(),
            CoverageMetric(),
            DensityUniformityMetric(),
            RetentionPenaltyMetric(),
            ClusterCompactnessMetric(),
        ]

    @property
    def weight_map(self) -> Dict[str, float]:
        """Return metric-name → weight mapping."""
        return {
            "roughness": self._weights.roughness,
            "coverage": self._weights.coverage,
            "density_cv": self._weights.density_cv,
            "retention": self._weights.retention,
            "fragmentation": self._weights.fragmentation,
        }

    def score(
        self,
        cleaned: o3d.geometry.PointCloud,
        raw: o3d.geometry.PointCloud,
    ) -> tuple[float, Dict[str, float]]:
        """Compute the composite loss and per-metric breakdown.

        Args:
            cleaned: The cleaned point cloud.
            raw: The original raw point cloud.

        Returns:
            A tuple of (total_loss, {metric_name: weighted_value}).
        """
        breakdown: Dict[str, float] = {}
        total = 0.0

        for metric in self._metrics:
            raw_value = metric.compute(cleaned, raw)
            weight = self.weight_map.get(metric.name, 1.0)
            weighted = raw_value * weight
            breakdown[metric.name] = weighted
            total += weighted

        return total, breakdown

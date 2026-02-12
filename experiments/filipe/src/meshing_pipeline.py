"""Meshing pipeline — converts cleaned point clouds into triangle meshes.

Implements Stage 2 of the PCD → STL pipeline.  Uses the Strategy pattern
so reconstruction algorithms (Poisson, BPA, Alpha Shapes, …) can be
swapped without touching the pipeline coordinator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import open3d as o3d


# ── Data classes ──────────────────────────────────────────────


@dataclass(frozen=True)
class MeshingParams:
    """All tunable parameters for the meshing pipeline."""

    # Normal estimation
    normal_radius: float = 0.03
    normal_max_nn: int = 30
    orient_normals_k: int = 30

    # Poisson reconstruction
    poisson_depth: int = 9
    poisson_scale: float = 1.1
    poisson_linear_fit: bool = False

    # Density-based trimming (remove bottom N% density vertices)
    density_quantile: float = 0.05

    # Post-processing toggles
    remove_degenerate: bool = True
    remove_non_manifold: bool = True
    smooth_iterations: int = 0

    # Taubin smoothing (volume-preserving, preferred over Laplacian)
    taubin_iterations: int = 0
    taubin_lambda: float = 0.5
    taubin_mu: float = -0.53

    # Quadric decimation (simplifies flat areas, preserves sharp features)
    decimation_target_triangles: int = 0  # 0 = disabled


@dataclass
class MeshingStepResult:
    """Records the outcome of a single meshing step."""

    name: str
    detail: str
    vertices_before: int
    vertices_after: int
    triangles_before: int
    triangles_after: int

    @property
    def vertices_removed(self) -> int:
        """Number of vertices removed in this step."""
        return self.vertices_before - self.vertices_after

    @property
    def triangles_removed(self) -> int:
        """Number of triangles removed in this step."""
        return self.triangles_before - self.triangles_after


@dataclass
class MeshingResult:
    """Holds every artifact produced by a meshing pipeline run."""

    input_cloud: o3d.geometry.PointCloud
    mesh: o3d.t.geometry.TriangleMesh | o3d.geometry.TriangleMesh
    density_values: Optional[np.ndarray] = None
    step_log: List[MeshingStepResult] = field(default_factory=list)
    params: Optional[MeshingParams] = None


# ── Strategy interface ────────────────────────────────────────


class MeshingStrategy(ABC):
    """Base class for all surface-reconstruction strategies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short, human-readable identifier."""

    @abstractmethod
    def reconstruct(
        self,
        cloud: o3d.geometry.PointCloud,
        params: MeshingParams,
    ) -> tuple[o3d.geometry.TriangleMesh, np.ndarray, List[MeshingStepResult]]:
        """Run reconstruction and return (mesh, density_values, step_log).

        Args:
            cloud: Point cloud with estimated and oriented normals.
            params: Meshing parameters.

        Returns:
            A tuple of (mesh, density_array, list_of_step_results).
            ``density_array`` may be empty if the strategy does not
            produce per-vertex density values.
        """


# ── Poisson strategy ─────────────────────────────────────────


class PoissonReconstructionStrategy(MeshingStrategy):
    """Screened Poisson surface reconstruction with density trimming.

    Produces a watertight mesh and then trims low-density vertices
    (extrapolated regions far from the input data) using the per-vertex
    density values returned by the Poisson solver.
    """

    name = "poisson"

    def reconstruct(
        self,
        cloud: o3d.geometry.PointCloud,
        params: MeshingParams,
    ) -> tuple[o3d.geometry.TriangleMesh, np.ndarray, List[MeshingStepResult]]:
        """Run Poisson reconstruction + density trimming."""
        steps: List[MeshingStepResult] = []

        # ── Poisson reconstruction ────────────────────────────
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            cloud,
            depth=params.poisson_depth,
            scale=params.poisson_scale,
            linear_fit=params.poisson_linear_fit,
        )
        density_arr = np.asarray(densities)

        v_after = len(mesh.vertices)
        t_after = len(mesh.triangles)
        steps.append(MeshingStepResult(
            name="Poisson reconstruction",
            detail=f"depth={params.poisson_depth}, scale={params.poisson_scale}",
            vertices_before=len(cloud.points),
            vertices_after=v_after,
            triangles_before=0,
            triangles_after=t_after,
        ))

        # ── Density trimming ──────────────────────────────────
        if params.density_quantile > 0.0 and len(density_arr) > 0:
            v_before = len(mesh.vertices)
            t_before = len(mesh.triangles)

            threshold = np.quantile(density_arr, params.density_quantile)
            vertices_to_remove = density_arr < threshold
            mesh.remove_vertices_by_mask(vertices_to_remove)

            # Update density array to match remaining vertices
            density_arr = density_arr[~vertices_to_remove]

            steps.append(MeshingStepResult(
                name="Density trimming",
                detail=f"quantile={params.density_quantile}, threshold={threshold:.4f}",
                vertices_before=v_before,
                vertices_after=len(mesh.vertices),
                triangles_before=t_before,
                triangles_after=len(mesh.triangles),
            ))

        return mesh, density_arr, steps


# ── Pipeline coordinator ──────────────────────────────────────


class MeshingPipeline:
    """Coordinates normal estimation, reconstruction, and post-processing.

    Usage::

        pipeline = MeshingPipeline()
        result = pipeline.run(cleaned_cloud, MeshingParams(poisson_depth=10))
    """

    def __init__(self, strategy: Optional[MeshingStrategy] = None) -> None:
        self._strategy = strategy or PoissonReconstructionStrategy()

    def run(
        self,
        cloud: o3d.geometry.PointCloud,
        params: MeshingParams = MeshingParams(),
    ) -> MeshingResult:
        """Execute the full meshing pipeline and return the result.

        Args:
            cloud: A cleaned point cloud (output of Stage 1).
            params: Parameters controlling normals, reconstruction, and
                    post-processing.

        Returns:
            A ``MeshingResult`` with the mesh, density values, and step log.

        Raises:
            ValueError: If the input cloud is empty.
        """
        if len(cloud.points) == 0:
            raise ValueError("Input point cloud is empty — nothing to mesh.")

        step_log: List[MeshingStepResult] = []

        # Step 1 — Estimate normals
        cloud = self._estimate_normals(cloud, params)

        # Step 2 — Orient normals consistently
        cloud = self._orient_normals(cloud, params)

        # Step 3 — Reconstruct surface (delegated to strategy)
        mesh, density_arr, strategy_steps = self._strategy.reconstruct(
            cloud, params
        )
        step_log.extend(strategy_steps)

        # Step 4 — Post-processing
        mesh, post_steps = self._post_process(mesh, params)
        step_log.extend(post_steps)

        # Step 5 — Compute vertex normals for shading
        mesh.compute_vertex_normals()

        return MeshingResult(
            input_cloud=cloud,
            mesh=mesh,
            density_values=density_arr,
            step_log=step_log,
            params=params,
        )

    # ── Internal steps ────────────────────────────────────────

    @staticmethod
    def _estimate_normals(
        cloud: o3d.geometry.PointCloud, params: MeshingParams
    ) -> o3d.geometry.PointCloud:
        """Estimate point normals using hybrid KDTree search."""
        cloud.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=params.normal_radius,
                max_nn=params.normal_max_nn,
            )
        )
        return cloud

    @staticmethod
    def _orient_normals(
        cloud: o3d.geometry.PointCloud, params: MeshingParams
    ) -> o3d.geometry.PointCloud:
        """Orient normals consistently via tangent plane propagation."""
        cloud.orient_normals_consistent_tangent_plane(
            k=params.orient_normals_k
        )
        return cloud

    @staticmethod
    def _post_process(
        mesh: o3d.geometry.TriangleMesh, params: MeshingParams
    ) -> tuple[o3d.geometry.TriangleMesh, List[MeshingStepResult]]:
        """Clean up the mesh: remove degenerate triangles, non-manifold edges, smooth."""
        steps: List[MeshingStepResult] = []

        if params.remove_degenerate:
            v_before = len(mesh.vertices)
            t_before = len(mesh.triangles)
            mesh.remove_degenerate_triangles()
            steps.append(MeshingStepResult(
                name="Remove degenerate triangles",
                detail="",
                vertices_before=v_before,
                vertices_after=len(mesh.vertices),
                triangles_before=t_before,
                triangles_after=len(mesh.triangles),
            ))

        if params.remove_non_manifold:
            v_before = len(mesh.vertices)
            t_before = len(mesh.triangles)
            mesh.remove_non_manifold_edges()
            steps.append(MeshingStepResult(
                name="Remove non-manifold edges",
                detail="",
                vertices_before=v_before,
                vertices_after=len(mesh.vertices),
                triangles_before=t_before,
                triangles_after=len(mesh.triangles),
            ))

        if params.taubin_iterations > 0:
            v_before = len(mesh.vertices)
            t_before = len(mesh.triangles)
            mesh = mesh.filter_smooth_taubin(
                number_of_iterations=params.taubin_iterations,
                lambda_filter=params.taubin_lambda,
                mu=params.taubin_mu,
            )
            steps.append(MeshingStepResult(
                name="Taubin smoothing",
                detail=(
                    f"iterations={params.taubin_iterations}, "
                    f"lambda={params.taubin_lambda}, mu={params.taubin_mu}"
                ),
                vertices_before=v_before,
                vertices_after=len(mesh.vertices),
                triangles_before=t_before,
                triangles_after=len(mesh.triangles),
            ))

        if params.smooth_iterations > 0:
            v_before = len(mesh.vertices)
            t_before = len(mesh.triangles)
            mesh = mesh.filter_smooth_laplacian(
                number_of_iterations=params.smooth_iterations
            )
            steps.append(MeshingStepResult(
                name="Laplacian smoothing",
                detail=f"iterations={params.smooth_iterations}",
                vertices_before=v_before,
                vertices_after=len(mesh.vertices),
                triangles_before=t_before,
                triangles_after=len(mesh.triangles),
            ))

        if params.decimation_target_triangles > 0:
            v_before = len(mesh.vertices)
            t_before = len(mesh.triangles)
            mesh = mesh.simplify_quadric_decimation(
                target_number_of_triangles=params.decimation_target_triangles,
            )
            steps.append(MeshingStepResult(
                name="Quadric decimation",
                detail=f"target={params.decimation_target_triangles:,}",
                vertices_before=v_before,
                vertices_after=len(mesh.vertices),
                triangles_before=t_before,
                triangles_after=len(mesh.triangles),
            ))

        return mesh, steps


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m experiments.filipe.src.meshing_pipeline <path_to.pcd>")
        sys.exit(1)

    path = sys.argv[1]
    cloud = o3d.io.read_point_cloud(path)
    print(f"Loaded {len(cloud.points):,} points from {path}")

    pipeline = MeshingPipeline()
    result = pipeline.run(cloud)

    print(f"\n{'Step':<30} {'V Before':>10} {'V After':>10} {'T Before':>10} {'T After':>10}")
    print("-" * 74)
    for s in result.step_log:
        print(
            f"{s.name:<30} {s.vertices_before:>10,} {s.vertices_after:>10,} "
            f"{s.triangles_before:>10,} {s.triangles_after:>10,}"
        )
    print(f"\nFinal mesh: {len(result.mesh.vertices):,} vertices, "
          f"{len(result.mesh.triangles):,} triangles")

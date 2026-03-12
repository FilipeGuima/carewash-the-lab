"""Mesh post-processing — region blending, wall extrusion, and repair.

Provides tools to:
1. Blend between an original and smoothed mesh, preserving detail in
   selected regions (e.g., mirrors).
2. Extrude boundary edges down to a floor plane, creating solid walls
   and an optional bottom cap.
3. Create flat vertical walls from the car's XY footprint (alpha shape).
4. Repair meshes (fill holes, fix normals) using trimesh.
5. Dual-Poisson morphing: blend a detail mesh with a flat mesh using
   displacement-based feature detection.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import open3d as o3d
import trimesh
from matplotlib.path import Path
from scipy.spatial import cKDTree, Delaunay


# ── Data classes ──────────────────────────────────────────────


@dataclass(frozen=True)
class BlendRegion:
    """Axis-aligned bounding box defining a region to preserve.

    Vertices inside this box keep their original (detailed) positions
    when blending between an original and smoothed mesh.  All bounds
    default to +/-infinity so you only need to constrain the axes
    you care about (e.g. ``BlendRegion(y_min=2.9)`` preserves
    everything with Y >= 2.9).
    """

    x_min: float = -float("inf")
    x_max: float = float("inf")
    y_min: float = -float("inf")
    y_max: float = float("inf")
    z_min: float = -float("inf")
    z_max: float = float("inf")


# ── Region blender ───────────────────────────────────────────


class MeshRegionBlender:
    """Blends vertex positions between an original and smoothed mesh.

    Uses distance-weighted interpolation:

    * Vertices **inside** a :class:`BlendRegion` → original positions.
    * Vertices **far away** from every region   → smoothed positions.
    * Transition zone of width *blend_radius*   → smooth interpolation.

    Both meshes **must** share the same topology (vertex count and
    triangle indices) — which is guaranteed when the smoothed mesh
    was produced by an Open3D smoothing filter (they never add or
    remove vertices).
    """

    @staticmethod
    def blend(
        mesh_original: o3d.geometry.TriangleMesh,
        mesh_smooth: o3d.geometry.TriangleMesh,
        regions: List[BlendRegion],
        blend_radius: float = 0.05,
    ) -> o3d.geometry.TriangleMesh:
        """Return a new mesh with blended vertex positions.

        Args:
            mesh_original: The detailed (unsmoothed) mesh.
            mesh_smooth:   The aggressively smoothed copy (same topology).
            regions:       Bounding boxes for areas to preserve.
            blend_radius:  Width in metres of the transition zone around
                           each region.

        Returns:
            A deep copy of *mesh_smooth* whose vertex positions are
            blended with *mesh_original* based on distance to regions.

        Raises:
            ValueError: If the two meshes have different vertex counts.
        """
        verts_orig = np.asarray(mesh_original.vertices)
        verts_smooth = np.asarray(mesh_smooth.vertices)

        if len(verts_orig) != len(verts_smooth):
            raise ValueError(
                f"Vertex count mismatch: original={len(verts_orig)}, "
                f"smoothed={len(verts_smooth)}.  Both meshes must share "
                "the same topology."
            )

        if not regions:
            result = copy.deepcopy(mesh_smooth)
            result.compute_vertex_normals()
            return result

        # Per-vertex minimum distance to any region bounding box.
        # Distance is 0 for points inside the box, positive outside.
        min_dist = np.full(len(verts_orig), float("inf"))

        for r in regions:
            dx = np.maximum(
                0.0,
                np.maximum(r.x_min - verts_orig[:, 0],
                           verts_orig[:, 0] - r.x_max),
            )
            dy = np.maximum(
                0.0,
                np.maximum(r.y_min - verts_orig[:, 1],
                           verts_orig[:, 1] - r.y_max),
            )
            dz = np.maximum(
                0.0,
                np.maximum(r.z_min - verts_orig[:, 2],
                           verts_orig[:, 2] - r.z_max),
            )
            dist = np.sqrt(dx**2 + dy**2 + dz**2)
            min_dist = np.minimum(min_dist, dist)

        # weight: 0.0 → keep original, 1.0 → keep smoothed
        weights = np.clip(
            min_dist / max(blend_radius, 1e-9), 0.0, 1.0,
        )[:, np.newaxis]

        blended = (1.0 - weights) * verts_orig + weights * verts_smooth

        result = copy.deepcopy(mesh_smooth)
        result.vertices = o3d.utility.Vector3dVector(blended)
        result.compute_vertex_normals()
        return result


# ── Morph-target blender ─────────────────────────────────────


class MorphTargetBlender:
    """Displacement-based blend between a detailed and smoothed mesh.

    Instead of manually defining bounding-box regions, this blender
    **automatically detects features** (mirrors, bull bars, antennas, …)
    by measuring per-vertex displacement between the original and a
    heavily-smoothed copy.

    Vertices that moved a lot during smoothing are assumed to be
    protruding features and are kept from the original mesh.  Vertices
    that barely moved are flat body panels / roof and use the smooth
    version.  A soft cosine ramp blends the transition zone.

    Both meshes **must** share the same topology (vertex count and
    triangle indices).
    """

    @staticmethod
    def blend(
        mesh_original: o3d.geometry.TriangleMesh,
        mesh_smooth: o3d.geometry.TriangleMesh,
        displacement_threshold: float = 0.015,
        blend_width: float = 0.010,
    ) -> tuple[o3d.geometry.TriangleMesh, np.ndarray]:
        """Return a blended mesh and the per-vertex displacement map.

        Args:
            mesh_original: The detailed (unsmoothed) mesh.
            mesh_smooth:   Aggressively smoothed copy (same topology).
            displacement_threshold:
                Vertices whose displacement exceeds this value (metres)
                are considered features and keep their original position.
            blend_width:
                Width of the soft transition zone (metres) below the
                threshold.  Vertices with displacement between
                ``threshold - blend_width`` and ``threshold`` get a
                smooth cosine interpolation.

        Returns:
            A tuple of (blended_mesh, displacement_array).
            ``displacement_array`` has shape (N,) with the per-vertex
            Euclidean displacement between original and smooth, useful
            for diagnostics and visualization.

        Raises:
            ValueError: If the two meshes have different vertex counts.
        """
        verts_orig = np.asarray(mesh_original.vertices)
        verts_smooth = np.asarray(mesh_smooth.vertices)

        if len(verts_orig) != len(verts_smooth):
            raise ValueError(
                f"Vertex count mismatch: original={len(verts_orig)}, "
                f"smoothed={len(verts_smooth)}.  Both meshes must share "
                "the same topology."
            )

        # Per-vertex displacement magnitude
        displacement = np.linalg.norm(verts_orig - verts_smooth, axis=1)

        # Blend weight: 0.0 = keep original (feature), 1.0 = keep smooth
        lo = displacement_threshold - blend_width
        hi = displacement_threshold

        weights = np.ones(len(verts_orig))  # default: smooth
        # Above threshold → keep original
        weights[displacement >= hi] = 0.0
        # Transition zone → cosine ramp
        mask = (displacement >= lo) & (displacement < hi)
        if mask.any():
            t = (displacement[mask] - lo) / max(blend_width, 1e-9)
            weights[mask] = 0.5 * (1.0 + np.cos(t * np.pi))

        weights_3d = weights[:, np.newaxis]
        blended = (1.0 - weights_3d) * verts_orig + weights_3d * verts_smooth

        result = copy.deepcopy(mesh_smooth)
        result.vertices = o3d.utility.Vector3dVector(blended)
        result.compute_vertex_normals()

        n_feature = int((displacement >= hi).sum())
        n_transition = int(mask.sum())
        n_smooth = int((displacement < lo).sum())
        print(f"  MorphTargetBlender:")
        print(f"    threshold={displacement_threshold:.4f}m  "
              f"blend_width={blend_width:.4f}m")
        print(f"    Feature verts (kept original): {n_feature:,}")
        print(f"    Transition verts:              {n_transition:,}")
        print(f"    Smooth verts:                  {n_smooth:,}")
        print(f"    Displacement range: [{displacement.min():.5f}, "
              f"{displacement.max():.5f}]")

        return result, displacement


# ── Dual-Poisson morpher ─────────────────────────────────────


@dataclass(frozen=True)
class DualMorphParams:
    """Parameters for dual-Poisson morphing.

    Controls how the flat mesh is generated and how feature detection
    works during the blend.
    """

    # Flat mesh Poisson reconstruction
    flat_depth: int = 7
    flat_scale: float = 1.1
    flat_linear_fit: bool = False

    # Smoothing applied to flat mesh (on closed Poisson BEFORE density trim)
    flat_taubin_iterations: int = 20
    flat_taubin_lambda: float = 0.5
    flat_taubin_mu: float = -0.53

    # Density trimming for flat mesh (should match detail mesh roughly)
    flat_density_quantile: float = 0.005

    # Feature detection thresholds
    displacement_threshold: float = 0.015  # metres — above this = feature
    blend_width: float = 0.010             # metres — cosine ramp width

    # Optional: protect specific Z-bands from flattening
    # (e.g., keep everything above z_feature_min as-is)
    z_feature_min: Optional[float] = None


@dataclass
class DualMorphResult:
    """Output of a dual-Poisson morph operation."""

    mesh: o3d.geometry.TriangleMesh
    displacement: np.ndarray           # per-vertex displacement (on detail mesh)
    n_feature: int                     # verts kept from detail mesh
    n_smooth: int                      # verts taken from flat mesh
    n_transition: int                  # verts in blend zone
    flat_mesh: o3d.geometry.TriangleMesh  # the generated flat mesh (for debug)


class DualPoissonMorpher:
    """Blend a detail mesh with a flat mesh via displacement-based detection.

    Instead of smoothing a single mesh (which collapses boundaries on open
    shells), this approach generates **two separate Poisson reconstructions**
    from the same point cloud:

    * **Detail mesh**: high depth, low density trim — preserves features.
    * **Flat mesh**: low depth + aggressive Taubin smoothing on the
      *closed* Poisson output (before density trimming) — naturally flat
      without boundary artifacts.

    Vertices are blended based on the displacement between the detail mesh
    and the nearest vertex in the flat mesh.  Large displacement = feature
    (mirrors, bumpers) → keep detail.  Small displacement = flat panel
    → use flat mesh.
    """

    @staticmethod
    def generate_flat_mesh(
        cloud: o3d.geometry.PointCloud,
        params: DualMorphParams,
        verbose: bool = True,
    ) -> o3d.geometry.TriangleMesh:
        """Build a flat mesh from the point cloud.

        The key insight: Taubin smoothing is applied to the **closed**
        Poisson output (before any density trimming or cropping), so
        boundary collapse cannot occur.

        Args:
            cloud: Point cloud with estimated normals.
            params: Morph parameters controlling depth, smoothing, etc.
            verbose: Print progress.

        Returns:
            A smoothed, density-trimmed mesh.
        """
        if verbose:
            print("  DualPoissonMorpher — generating flat mesh:")
            print(f"    depth={params.flat_depth}, taubin={params.flat_taubin_iterations}x")

        # Step 1: Poisson reconstruction at lower depth
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            cloud,
            depth=params.flat_depth,
            scale=params.flat_scale,
            linear_fit=params.flat_linear_fit,
        )
        density_arr = np.asarray(densities)

        if verbose:
            print(f"    Poisson output: {len(mesh.vertices):,} V, "
                  f"{len(mesh.triangles):,} T (watertight={mesh.is_watertight()})")

        # Step 2: Taubin smoothing on CLOSED mesh (before trimming!)
        if params.flat_taubin_iterations > 0:
            mesh = mesh.filter_smooth_taubin(
                number_of_iterations=params.flat_taubin_iterations,
                lambda_filter=params.flat_taubin_lambda,
                mu=params.flat_taubin_mu,
            )
            if verbose:
                print(f"    After Taubin: {len(mesh.vertices):,} V "
                      f"(watertight={mesh.is_watertight()})")

        # Step 3: Density trimming
        if params.flat_density_quantile > 0.0 and len(density_arr) > 0:
            threshold = np.quantile(density_arr, params.flat_density_quantile)
            mask = density_arr < threshold
            mesh.remove_vertices_by_mask(mask)
            if verbose:
                print(f"    After density trim (q={params.flat_density_quantile}): "
                      f"{len(mesh.vertices):,} V, {len(mesh.triangles):,} T")

        # Step 4: Bounding-box crop to input cloud's AABB + margin
        # Prevents Poisson extrapolation halo from polluting NN matching
        pts = np.asarray(cloud.points)
        margin = 0.02  # same as detail mesh default
        bb_min = pts.min(axis=0) - margin
        bb_max = pts.max(axis=0) + margin
        verts = np.asarray(mesh.vertices)
        outside = np.any(verts < bb_min, axis=1) | np.any(verts > bb_max, axis=1)
        if outside.any():
            mesh.remove_vertices_by_mask(outside)
            if verbose:
                print(f"    After bbox crop (margin={margin}m): "
                      f"{len(mesh.vertices):,} V, {len(mesh.triangles):,} T "
                      f"(removed {outside.sum():,})")

        mesh.compute_vertex_normals()
        return mesh

    @staticmethod
    def morph(
        detail_mesh: o3d.geometry.TriangleMesh,
        flat_mesh: o3d.geometry.TriangleMesh,
        params: DualMorphParams,
        verbose: bool = True,
    ) -> DualMorphResult:
        """Blend detail and flat meshes using displacement-based detection.

        For each vertex in the detail mesh, finds the nearest vertex in
        the flat mesh and measures displacement.  High displacement
        vertices (features) keep their detail-mesh position; low
        displacement vertices use the flat-mesh position.

        Args:
            detail_mesh: The high-detail Poisson mesh.
            flat_mesh: The smoothed low-detail mesh.
            params: Morph parameters.
            verbose: Print stats.

        Returns:
            A ``DualMorphResult`` with the blended mesh and diagnostics.
        """
        verts_detail = np.asarray(detail_mesh.vertices)
        verts_flat = np.asarray(flat_mesh.vertices)

        if verbose:
            print(f"  DualPoissonMorpher — morphing:")
            print(f"    Detail: {len(verts_detail):,} V")
            print(f"    Flat:   {len(verts_flat):,} V")

        # Build KDTree of flat mesh vertices
        tree = cKDTree(verts_flat)
        distances, indices = tree.query(verts_detail, k=1)

        # distances[i] = displacement between detail vertex i and its
        # nearest flat vertex
        displacement = distances

        # Blend weights: 0.0 = keep detail (feature), 1.0 = use flat
        lo = params.displacement_threshold - params.blend_width
        hi = params.displacement_threshold

        weights = np.ones(len(verts_detail))  # default: use flat
        # Above threshold → keep detail (feature)
        weights[displacement >= hi] = 0.0
        # Transition zone → cosine ramp
        transition_mask = (displacement >= lo) & (displacement < hi)
        if transition_mask.any():
            t = (displacement[transition_mask] - lo) / max(params.blend_width, 1e-9)
            weights[transition_mask] = 0.5 * (1.0 + np.cos(t * np.pi))

        # Optional: force-keep everything above z_feature_min as detail
        if params.z_feature_min is not None:
            above_z = verts_detail[:, 2] >= params.z_feature_min
            weights[above_z] = 0.0
            if verbose:
                print(f"    z_feature_min={params.z_feature_min:.3f}: "
                      f"forced {above_z.sum():,} verts to detail")

        # Nearest-flat positions for each detail vertex
        flat_positions = verts_flat[indices]

        weights_3d = weights[:, np.newaxis]
        blended = (1.0 - weights_3d) * verts_detail + weights_3d * flat_positions

        # Build result mesh (same topology as detail mesh)
        result_mesh = copy.deepcopy(detail_mesh)
        result_mesh.vertices = o3d.utility.Vector3dVector(blended)
        result_mesh.compute_vertex_normals()

        n_feature = int((displacement >= hi).sum())
        n_transition = int(transition_mask.sum())
        n_smooth = int((displacement < lo).sum())

        if verbose:
            print(f"    threshold={params.displacement_threshold:.4f}m, "
                  f"blend_width={params.blend_width:.4f}m")
            print(f"    Feature verts (kept detail):   {n_feature:,}")
            print(f"    Transition verts:              {n_transition:,}")
            print(f"    Smooth verts (use flat):       {n_smooth:,}")
            print(f"    Displacement range: [{displacement.min():.5f}, "
                  f"{displacement.max():.5f}]")
            print(f"    Displacement median: {np.median(displacement):.5f}, "
                  f"p95: {np.percentile(displacement, 95):.5f}")

        return DualMorphResult(
            mesh=result_mesh,
            displacement=displacement,
            n_feature=n_feature,
            n_smooth=n_smooth,
            n_transition=n_transition,
            flat_mesh=flat_mesh,
        )

    @staticmethod
    def run(
        cloud: o3d.geometry.PointCloud,
        detail_mesh: o3d.geometry.TriangleMesh,
        params: DualMorphParams = DualMorphParams(),
        verbose: bool = True,
    ) -> DualMorphResult:
        """Convenience method: generate flat mesh + morph in one call.

        Args:
            cloud: Point cloud with normals (same cloud used for detail mesh).
            detail_mesh: The high-detail Poisson mesh.
            params: All morphing parameters.
            verbose: Print progress.

        Returns:
            A ``DualMorphResult``.
        """
        flat_mesh = DualPoissonMorpher.generate_flat_mesh(
            cloud, params, verbose=verbose,
        )
        return DualPoissonMorpher.morph(
            detail_mesh, flat_mesh, params, verbose=verbose,
        )


# ── Wall extruder ────────────────────────────────────────────


class MeshWallExtruder:
    """Extrudes the open boundary of a mesh down to a floor plane.

    Creates vertical wall quads from every boundary edge and
    optionally closes the bottom with a triangulated cap, turning
    an open shell into a closed solid.
    """

    @staticmethod
    def extrude(
        mesh: o3d.geometry.TriangleMesh,
        z_floor: float = 0.0,
        cap_bottom: bool = True,
    ) -> o3d.geometry.TriangleMesh:
        """Extrude boundary edges down to *z_floor*.

        Args:
            mesh:       Open shell mesh (e.g. Poisson output after
                        density trimming).
            z_floor:    Z-coordinate of the ground plane.
            cap_bottom: If ``True``, triangulate and close the bottom.

        Returns:
            A new mesh with vertical walls (and optional cap) appended.

        Raises:
            ValueError: If the mesh has no boundary edges.
        """
        verts = np.asarray(mesh.vertices).copy()
        tris = np.asarray(mesh.triangles).copy()

        # ── 1. Find boundary edges with their directed winding ────
        edge_count: dict[tuple[int, int], int] = defaultdict(int)
        edge_directed: dict[tuple[int, int], tuple[int, int]] = {}

        for tri in tris:
            for i in range(3):
                v0, v1 = int(tri[i]), int(tri[(i + 1) % 3])
                key = (min(v0, v1), max(v0, v1))
                edge_count[key] += 1
                if edge_count[key] == 1:
                    # Store the directed edge from the first (only)
                    # triangle that owns this boundary edge.
                    edge_directed[key] = (v0, v1)

        boundary = {
            k: edge_directed[k]
            for k, c in edge_count.items()
            if c == 1
        }

        if not boundary:
            raise ValueError(
                "Mesh has no boundary edges — it is already closed."
            )

        # ── 2. Create floor vertices ──────────────────────────────
        bnd_vert_set: set[int] = set()
        for v0, v1 in boundary.values():
            bnd_vert_set.update((v0, v1))

        bnd_verts = sorted(bnd_vert_set)
        n_orig = len(verts)
        floor_map: dict[int, int] = {}
        floor_pos: list[list[float]] = []

        for i, v_idx in enumerate(bnd_verts):
            floor_map[v_idx] = n_orig + i
            floor_pos.append(
                [verts[v_idx][0], verts[v_idx][1], z_floor]
            )

        # ── 3. Wall triangles (reversed winding → outward normals) ─
        wall_tris: list[list[int]] = []
        for v0, v1 in boundary.values():
            f0, f1 = floor_map[v0], floor_map[v1]
            wall_tris.append([v1, v0, f0])
            wall_tris.append([v1, f0, f1])

        # ── 4. Assemble ──────────────────────────────────────────
        new_verts = np.vstack([verts, np.asarray(floor_pos)])
        new_tris = np.vstack([tris, np.asarray(wall_tris)])

        # ── 5. Bottom cap ─────────────────────────────────────────
        if cap_bottom:
            cap = MeshWallExtruder._triangulate_cap(
                boundary, floor_map, new_verts,
            )
            if len(cap) > 0:
                new_tris = np.vstack([new_tris, cap])

        result = o3d.geometry.TriangleMesh()
        result.vertices = o3d.utility.Vector3dVector(new_verts)
        result.triangles = o3d.utility.Vector3iVector(new_tris)
        result.compute_vertex_normals()
        return result

    # ── Private helpers ───────────────────────────────────────

    @staticmethod
    def _walk_boundary_loops(
        boundary: dict[tuple[int, int], tuple[int, int]],
    ) -> List[List[int]]:
        """Order boundary vertices into closed loops.

        Args:
            boundary: Mapping of canonical edge keys to directed
                      ``(v0, v1)`` pairs for every boundary edge.

        Returns:
            A list of vertex-index loops (each loop has >= 3 vertices).
        """
        adj: dict[int, set[int]] = defaultdict(set)
        for v0, v1 in boundary.values():
            adj[v0].add(v1)
            adj[v1].add(v0)

        visited: set[int] = set()
        loops: List[List[int]] = []

        for start in sorted(adj):
            if start in visited:
                continue
            loop: List[int] = []
            current = start
            prev = -1
            while current not in visited:
                visited.add(current)
                loop.append(current)
                neighbors = adj[current] - {prev}
                if not neighbors:
                    break
                prev = current
                current = neighbors.pop()
            if len(loop) >= 3:
                loops.append(loop)

        return loops

    @staticmethod
    def _triangulate_cap(
        boundary: dict[tuple[int, int], tuple[int, int]],
        floor_map: dict[int, int],
        all_verts: np.ndarray,
    ) -> np.ndarray:
        """Triangulate the bottom cap using Delaunay + polygon filter.

        Uses the largest boundary loop as the outer contour, runs a 2-D
        Delaunay triangulation on the XY projection, and keeps only
        triangles whose centroid falls inside the boundary polygon.
        Winding is set so normals face downward (−Z).

        Returns:
            An (M, 3) int32 array of triangle vertex indices, or an
            empty (0, 3) array if triangulation fails.
        """
        loops = MeshWallExtruder._walk_boundary_loops(boundary)
        if not loops:
            return np.empty((0, 3), dtype=np.int32)

        main_loop = max(loops, key=len)
        floor_idx = [floor_map[v] for v in main_loop]
        pts_2d = all_verts[floor_idx, :2]

        if len(pts_2d) < 3:
            return np.empty((0, 3), dtype=np.int32)

        delaunay = Delaunay(pts_2d)
        poly_path = Path(pts_2d)

        cap_tris: list[list[int]] = []
        for simplex in delaunay.simplices:
            centroid = pts_2d[simplex].mean(axis=0)
            if not poly_path.contains_point(centroid):
                continue

            i0 = floor_idx[simplex[0]]
            i1 = floor_idx[simplex[1]]
            i2 = floor_idx[simplex[2]]

            # Ensure normals face downward (−Z).
            e1 = all_verts[i1] - all_verts[i0]
            e2 = all_verts[i2] - all_verts[i0]
            nz = e1[0] * e2[1] - e1[1] * e2[0]

            if nz > 0:
                cap_tris.append([i0, i2, i1])  # flip winding
            else:
                cap_tris.append([i0, i1, i2])

        if not cap_tris:
            return np.empty((0, 3), dtype=np.int32)

        return np.asarray(cap_tris, dtype=np.int32)


# ── Mesh repair (trimesh) ────────────────────────────────────


def _o3d_to_trimesh(mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    """Convert an Open3D mesh to a trimesh.Trimesh."""
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices),
        faces=np.asarray(mesh.triangles),
        process=False,
    )


def _trimesh_to_o3d(mesh: trimesh.Trimesh) -> o3d.geometry.TriangleMesh:
    """Convert a trimesh.Trimesh back to Open3D."""
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
    o3d_mesh.compute_vertex_normals()
    return o3d_mesh


class MeshRepairer:
    """Fill holes and fix normals using trimesh.

    Converts the Open3D mesh to trimesh, applies repair operations,
    and converts back.
    """

    @staticmethod
    def repair(
        mesh: o3d.geometry.TriangleMesh,
        fill_holes: bool = True,
        fix_normals: bool = True,
        verbose: bool = True,
    ) -> o3d.geometry.TriangleMesh:
        """Repair an Open3D mesh using trimesh.

        Args:
            mesh:        The mesh to repair.
            fill_holes:  Fill all boundary holes.
            fix_normals: Fix winding and make normals consistent.
            verbose:     Print repair stats.

        Returns:
            A repaired Open3D mesh.
        """
        tm = _o3d_to_trimesh(mesh)

        v_before = len(tm.vertices)
        f_before = len(tm.faces)
        watertight_before = tm.is_watertight

        if fill_holes:
            trimesh.repair.fill_holes(tm)

        if fix_normals:
            trimesh.repair.fix_normals(tm)
            trimesh.repair.fix_winding(tm)

        if verbose:
            print(f"  MeshRepairer:")
            print(f"    Before: {v_before:,} V, {f_before:,} F, "
                  f"watertight={watertight_before}")
            print(f"    After:  {len(tm.vertices):,} V, {len(tm.faces):,} F, "
                  f"watertight={tm.is_watertight}")

        return _trimesh_to_o3d(tm)


# ── Footprint wall extruder ──────────────────────────────────


class FootprintWallExtruder:
    """Create flat vertical walls from the car's XY footprint.

    Instead of relying on fragmented boundary edges, this class:
    1. Projects all mesh vertices onto the XY plane.
    2. Computes a 2D alpha shape (concave hull) of the footprint.
    3. Extrudes that contour as flat vertical walls from z_floor to
       the mesh surface.
    4. Caps the bottom with a triangulated floor.

    This produces clean, solid walls regardless of holes in the mesh.
    """

    @staticmethod
    def extrude(
        mesh: o3d.geometry.TriangleMesh,
        z_floor: float = 0.0,
        alpha: float = 0.3,
        contour_resolution: float = 0.02,
        vertex_mask: Optional[np.ndarray] = None,
        hull_inset: float = 0.0,
        uniform_z_top: Optional[float] = None,
        verbose: bool = True,
    ) -> o3d.geometry.TriangleMesh:
        """Extrude flat walls from the XY footprint down to z_floor.

        Args:
            mesh:       The car mesh (top shell).
            z_floor:    Z-coordinate of the ground plane.
            alpha:      Alpha value for the concave hull. Smaller = tighter
                        fit. Larger = smoother contour.
            contour_resolution:
                        Resample the contour so wall vertices are spaced
                        at most this far apart (metres). Finer = smoother
                        walls but more triangles.
            vertex_mask:
                        Optional boolean array (length = num vertices).
                        If provided, only vertices where mask is True are
                        used for the footprint hull.  This lets you exclude
                        mirror/feature vertices so walls follow the car
                        body and mirrors protrude beyond the walls.
            hull_inset:
                        Shrink the hull inward by this distance (metres)
                        using a negative Shapely buffer.  Helps ensure
                        walls sit inside protruding features even when the
                        Poisson reconstruction has a slight halo.
            uniform_z_top:
                        If provided, ALL wall-top vertices use this single
                        Z value instead of per-point MAX Z lookup. Produces
                        perfectly straight, horizontal wall tops (e.g. for
                        a Z-curtain from the car's lowest point to floor).
            verbose:    Print stats.

        Returns:
            A new mesh with the original surface + vertical walls + floor cap.
        """
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)

        # ── 1. Get 2D footprint via alpha shape ──────────────────
        # Select which vertices contribute to the footprint
        if vertex_mask is not None:
            pts_2d = verts[vertex_mask, :2]
            if verbose:
                print(f"  FootprintWallExtruder: using {pts_2d.shape[0]:,} / "
                      f"{len(verts):,} verts for footprint (mask applied)")
        else:
            pts_2d = verts[:, :2]

        from shapely.geometry import MultiPoint

        mp = MultiPoint(pts_2d)
        # concave_hull with ratio: 0=tight, 1=convex
        try:
            footprint = mp.convex_hull  # start with convex as fallback
            # Try concave hull (needs shapely >= 2.0)
            if hasattr(mp, 'buffer'):
                from shapely import concave_hull
                footprint = concave_hull(mp, ratio=alpha)
        except Exception:
            footprint = mp.convex_hull

        # Optionally shrink the hull inward
        if hull_inset > 0:
            shrunk = footprint.buffer(-hull_inset)
            if not shrunk.is_empty and shrunk.area > 0:
                footprint = shrunk
                if verbose:
                    print(f"    Hull inset: {hull_inset:.3f}m applied")

        # Extract the exterior contour coordinates
        contour = np.array(footprint.exterior.coords)[:-1]  # remove closing duplicate

        if verbose:
            if vertex_mask is None:
                print(f"  FootprintWallExtruder:")
            print(f"    Footprint: {len(contour)} contour points")

        # ── 2. Resample contour for uniform spacing ──────────────
        if contour_resolution > 0:
            resampled = []
            for i in range(len(contour)):
                p0 = contour[i]
                p1 = contour[(i + 1) % len(contour)]
                seg_len = np.linalg.norm(p1 - p0)
                n_pts = max(1, int(np.ceil(seg_len / contour_resolution)))
                for j in range(n_pts):
                    t = j / n_pts
                    resampled.append(p0 + t * (p1 - p0))
            contour = np.array(resampled)

        if verbose:
            print(f"    Resampled: {len(contour)} contour points "
                  f"(resolution={contour_resolution}m)")

        n_contour = len(contour)

        # ── 3. For each contour point, find the Z at the mesh surface ─
        from scipy.spatial import cKDTree

        if uniform_z_top is not None:
            z_top = np.full(n_contour, uniform_z_top)
            if verbose:
                print(f"    Uniform z_top: {uniform_z_top:.3f}m (curtain mode)")
        else:
            #    Use the max Z of nearby mesh vertices
            tree = cKDTree(verts[:, :2])
            z_top = np.full(n_contour, z_floor)
            for i, pt in enumerate(contour):
                # Find vertices within a small radius
                idx = tree.query_ball_point(pt, r=0.1)
                if idx:
                    z_top[i] = verts[idx, 2].max()
                else:
                    # Fallback: nearest vertex
                    _, nearest = tree.query(pt, k=1)
                    z_top[i] = verts[nearest, 2]

        # ── 4. Build wall mesh ───────────────────────────────────
        n_orig_verts = len(verts)
        wall_verts_top = np.column_stack([contour, z_top])
        wall_verts_bot = np.column_stack([contour,
                                          np.full(n_contour, z_floor)])

        # Top ring: indices n_orig_verts .. n_orig_verts + n_contour - 1
        # Bot ring: indices n_orig_verts + n_contour .. n_orig_verts + 2*n_contour - 1
        top_offset = n_orig_verts
        bot_offset = n_orig_verts + n_contour

        wall_tris = []
        for i in range(n_contour):
            j = (i + 1) % n_contour
            t0 = top_offset + i
            t1 = top_offset + j
            b0 = bot_offset + i
            b1 = bot_offset + j
            # Two triangles per quad (outward-facing normals)
            wall_tris.append([t0, b0, t1])
            wall_tris.append([t1, b0, b1])

        # ── 5. Bottom cap ────────────────────────────────────────
        cap_pts_2d = contour
        cap_delaunay = Delaunay(cap_pts_2d)
        poly_path = Path(cap_pts_2d)

        cap_tris = []
        for simplex in cap_delaunay.simplices:
            centroid = cap_pts_2d[simplex].mean(axis=0)
            if not poly_path.contains_point(centroid):
                continue
            i0 = bot_offset + simplex[0]
            i1 = bot_offset + simplex[1]
            i2 = bot_offset + simplex[2]
            # Normals face downward (-Z)
            cap_tris.append([i0, i2, i1])

        # ── 6. Assemble ─────────────────────────────────────────
        all_verts = np.vstack([verts, wall_verts_top, wall_verts_bot])
        all_tris = np.vstack([
            tris,
            np.array(wall_tris, dtype=np.int32),
            np.array(cap_tris, dtype=np.int32) if cap_tris
            else np.empty((0, 3), dtype=np.int32),
        ])

        result = o3d.geometry.TriangleMesh()
        result.vertices = o3d.utility.Vector3dVector(all_verts)
        result.triangles = o3d.utility.Vector3iVector(all_tris)
        result.compute_vertex_normals()

        if verbose:
            print(f"    Wall triangles: {len(wall_tris):,}")
            print(f"    Cap triangles:  {len(cap_tris):,}")
            print(f"    Result: {len(all_verts):,} V, {len(all_tris):,} T")

        return result


# ── Wall stitcher ────────────────────────────────────────────


class WallStitcher:
    """Topologically connect footprint walls to the car surface mesh.

    The :class:`FootprintWallExtruder` creates wall vertices that are
    geometrically close to, but topologically disconnected from, the car
    surface mesh.  This class snaps each wall-top vertex to its nearest
    car-surface vertex (within a tolerance), replacing the wall vertex
    index in all triangles.  This merges the two meshes into a single
    connected component, enabling trimesh to close remaining gaps.
    """

    @staticmethod
    def stitch(
        mesh: o3d.geometry.TriangleMesh,
        n_car_verts: int,
        n_contour: int,
        snap_tolerance: float = 0.05,
        verbose: bool = True,
    ) -> o3d.geometry.TriangleMesh:
        """Snap wall-top vertices to car surface vertices.

        The mesh layout from :class:`FootprintWallExtruder` is:

        * Indices ``[0, n_car_verts)`` — car surface vertices.
        * Indices ``[n_car_verts, n_car_verts + n_contour)`` — wall-top
          ring (at the car's boundary Z height).
        * Indices ``[n_car_verts + n_contour, ...)`` — wall-bottom ring
          (at z_floor) and cap vertices.

        For each wall-top vertex, we find the nearest car-surface vertex
        and, if within *snap_tolerance*, replace every occurrence of the
        wall-top index in the triangle array with the car-surface index.

        Args:
            mesh:            Combined mesh (car + walls + cap).
            n_car_verts:     Number of car surface vertices (before walls
                             were appended).
            n_contour:       Number of contour points in the wall ring.
            snap_tolerance:  Maximum distance (metres) to snap.
            verbose:         Print stats.

        Returns:
            A new mesh with stitched topology.
        """
        verts = np.asarray(mesh.vertices).copy()
        tris = np.asarray(mesh.triangles).copy()

        car_verts = verts[:n_car_verts]
        wall_top_start = n_car_verts
        wall_top_end = n_car_verts + n_contour

        # Build KDTree of car surface vertices
        tree = cKDTree(car_verts)

        # For each wall-top vertex, find nearest car vertex
        wall_top_verts = verts[wall_top_start:wall_top_end]
        distances, nearest_car_idx = tree.query(wall_top_verts, k=1)

        # Build replacement map: wall_top_index → car_index
        n_snapped = 0
        remap = {}
        for i in range(n_contour):
            wall_idx = wall_top_start + i
            if distances[i] <= snap_tolerance:
                remap[wall_idx] = nearest_car_idx[i]
                n_snapped += 1

        if verbose:
            print(f"  WallStitcher:")
            print(f"    Wall-top vertices: {n_contour:,}")
            print(f"    Snapped: {n_snapped:,} / {n_contour:,} "
                  f"(tolerance={snap_tolerance:.3f}m)")
            print(f"    Distance range: [{distances.min():.4f}, "
                  f"{distances.max():.4f}]m")
            if n_snapped < n_contour:
                print(f"    WARNING: {n_contour - n_snapped} wall-top verts "
                      f"had no car vertex within tolerance")

        # Apply remapping to triangle indices
        n_remapped_tris = 0
        for i in range(len(tris)):
            changed = False
            for j in range(3):
                old_idx = int(tris[i, j])
                if old_idx in remap:
                    tris[i, j] = remap[old_idx]
                    changed = True
            if changed:
                n_remapped_tris += 1

        if verbose:
            print(f"    Triangles remapped: {n_remapped_tris:,}")

        result = o3d.geometry.TriangleMesh()
        result.vertices = o3d.utility.Vector3dVector(verts)
        result.triangles = o3d.utility.Vector3iVector(tris)

        # Remove degenerate triangles created by snapping
        result.remove_degenerate_triangles()
        result.remove_duplicated_triangles()
        result.remove_unreferenced_vertices()
        result.compute_vertex_normals()

        if verbose:
            print(f"    After cleanup: {len(result.vertices):,} V, "
                  f"{len(result.triangles):,} T")

        return result

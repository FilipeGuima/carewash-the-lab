"""Mesh post-processing — region blending and wall extrusion.

Provides tools to:
1. Blend between an original and smoothed mesh, preserving detail in
   selected regions (e.g., mirrors).
2. Extrude boundary edges down to a floor plane, creating solid walls
   and an optional bottom cap.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass
from typing import List

import numpy as np
import open3d as o3d
from matplotlib.path import Path
from scipy.spatial import Delaunay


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

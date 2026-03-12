"""
PCD Exploration and Diagnostic Tool
====================================
"""

import open3d as o3d
import numpy as np
from config_loader import load_config
import time
import math
import os

import random

config = load_config('config.yaml')

# ==============================
# LOAD CONFIG VALUES
# ==============================

VOXEL_SIZE = config.get("data_quality", "voxel_size")

NORMAL_RADIUS = config.get("advanced", "normal_radius")
NORMAL_MAX_NEIGHBORS = config.get("advanced", "normal_max_neighbors")

POISSON_DEPTH = config.get("mesh_generation", "poisson_depth")
FILL_HOLES_DIAMETER = config.get("mesh_generation", "fill_holes_diameter")
MESH_SMOOTHING_ITERATIONS = config.get("mesh_generation", "mesh_smoothing_iterations")

SHOW_VISUALIZATIONS = config.get("visualization", "show_visualizations")

SCALING_FACTOR = config.get("physical_constraints", "scale_factor")

PCD_LOAD_LOCATION = config.get("file_paths", "pcd_load_location")
CLEANED_PCD_LOCATION = config.get("file_paths", "cleaned_pcd_location")
STL_SAVE_LOCATION = config.get("file_paths", "stl_save_location")

CURTAIN_SLICE_THICKNESS = config.get("curtain", "detection_height")
CURTAIN_LAYERS = config.get("curtain", "layers")

def categorize_points(pcd, points):
    """Categorize all points - KEEPS FULL CAR BODY"""

    car = []

    voxel_size = config.get('data_quality', 'voxel_size')
    outlier_neighbors = config.get('noise_detection', 'outlier_neighbors')
    outlier_std_ratio = config.get('noise_detection', 'outlier_std_ratio')
    cluster_epsilon = config.get('noise_detection', 'cluster_epsilon')
    cluster_min_points = config.get('noise_detection', 'cluster_min_points')

    pcd_ds = pcd.voxel_down_sample(voxel_size=voxel_size)

    z_values = points[:, 2]

    remaining = pcd_ds
    horizontal_planes = []

    for i in range(5):
        plane_model, inliers = remaining.segment_plane(
            distance_threshold=0.03, ransac_n=3, num_iterations=5000
        )
        if len(inliers) < 0.05 * len(pcd_ds.points):
            break

        a, b, c, d = plane_model
        normal = np.array([a, b, c])

        if abs(normal[2]) > 0.9:
            plane_pts = np.asarray(remaining.select_by_index(inliers).points)
            z_mean = np.mean(plane_pts[:, 2])
            points_below_ratio = np.sum(z_values < z_mean) / len(z_values)

            horizontal_planes.append({
                'z': z_mean,
                'normal_z': normal[2],
                'points_below_ratio': points_below_ratio
            })

        remaining = remaining.select_by_index(inliers, invert=True)

    floor_z = None
    upward_planes = [p for p in horizontal_planes if p['normal_z'] > 0]
    floor_candidates = [p for p in upward_planes if p['points_below_ratio'] < 0.10]
    if floor_candidates:
        floor_z = min(floor_candidates, key=lambda p: p['z'])['z']

    # Identify ceiling
    ceiling_z = None
    downward_planes = [p for p in horizontal_planes if p['normal_z'] < 0]
    ceiling_candidates = [p for p in downward_planes if p['points_below_ratio'] > 0.90]
    if ceiling_candidates:
        ceiling_z = max(ceiling_candidates, key=lambda p: p['z'])['z']

    print("\nCategorizing individual points...")
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()
    x_range = x_max - x_min
    y_range = y_max - y_min
    x_margin = x_range * 0.05
    y_margin = y_range * 0.05

    for i, (x, y, z) in enumerate(points):
        is_floor = floor_z is not None and z - floor_z < 0.10
        is_ceiling = ceiling_z is not None and ceiling_z - z < 0.10
        near_edge = (
                x < x_min + x_margin or x > x_max - x_margin or
                y < y_min + y_margin or y > y_max - y_margin
        )

        if not (is_floor or is_ceiling or near_edge):
            car.append(i)

    if len(car) > 0:
        print("\nDetecting statistical outliers...")
        car_pcd = pcd.select_by_index(car)
        _, inliers = car_pcd.remove_statistical_outlier(
            nb_neighbors=outlier_neighbors, std_ratio=outlier_std_ratio
        )

        car = [car[i] for i in inliers]

    # Cluster detection
    if len(car) > 0:
        print("\nDetecting isolated point clusters...")
        car_pcd = pcd.select_by_index(car)
        labels = np.array(car_pcd.cluster_dbscan(eps=cluster_epsilon, min_points=cluster_min_points))

        if labels.size > 0 and np.any(labels >= 0):
            largest_label = np.argmax(np.bincount(labels[labels >= 0]))
            car = [car[i] for i, l in enumerate(labels) if l == largest_label]

    return car

def detect_wheel_curtain_height(pcd, car_indices):
    """
    Detect wheel top height for INFORMATION ONLY - does NOT cut.
    Logs where curtain would be if we were cutting.
    """
    print("\nEstimating curtain height...")

    if len(car_indices) == 0:
        print("⚠ No car body data")
        return None

    car_pcd = pcd.select_by_index(car_indices)
    car_points = np.asarray(car_pcd.points)
    aabb = car_pcd.get_axis_aligned_bounding_box()
    extent = aabb.get_extent()
    center = aabb.get_center()

    # Wheels
    wheel_mask = ((car_points[:, 2] < center[2] - extent[2] * 0.1) &
                  (abs(car_points[:, 1] - center[1]) > extent[1] * 0.3))

    wheels = np.where(wheel_mask)[0]

    if len(wheels) > 0:
        wheel_indices = wheels
        wheel_points = car_points[wheel_indices]

        # Find HIGHEST Z point in wheel area
        wheel_top_z = np.max(wheel_points[:, 2])
        safety_margin = 0.05
        curtain_z = wheel_top_z + safety_margin
    else:
        z_min = np.min(car_points[:, 2])
        z_max = np.max(car_points[:, 2])
        curtain_z = z_min + (z_max - z_min) * 0.20

    return curtain_z

def add_curtain_below_car(pcd,
                          slice_z=0.3,
                          slice_thickness=0.02,
                          bottom_z=0.0,
                          n_layers=10):
    print("\nAdding curtain below...")

    # 1) Get points as numpy
    pts = np.asarray(pcd.points)  # (N, 3)

    # 2) Select points in a horizontal slice around slice_z
    z = pts[:, 2]
    mask = (z > slice_z - slice_thickness / 2.0) & (z < slice_z + slice_thickness / 2.0)
    slice_pts = pts[mask]
    if slice_pts.shape[0] == 0:
        print("\nNo points found in the specified z slice.")
        return pcd

    # 3) Build layers from slice_z down to bottom_z
    #    If n_layers == 1, just one curtain at bottom_z.
    if n_layers > 1:
        layer_zs = np.linspace(slice_z, bottom_z, n_layers, endpoint=True)[1:]
    else:
        layer_zs = np.array([bottom_z])

    curtain_pts_list = []
    for z_layer in layer_zs:
        layer = slice_pts.copy()
        layer[:, 2] = z_layer
        curtain_pts_list.append(layer)

    curtain_pts = np.vstack(curtain_pts_list)

    # 4) Create a new point cloud for the curtain
    curtain_pcd = o3d.geometry.PointCloud()
    curtain_pcd.points = o3d.utility.Vector3dVector(curtain_pts)

    # Optionally copy colors from slice points (if they exist and lengths match)
    if pcd.has_colors():
        colors = np.asarray(pcd.colors)[mask]
        curtain_colors_list = []
        for _ in layer_zs:
            curtain_colors_list.append(colors)
        curtain_colors = np.vstack(curtain_colors_list)
        curtain_pcd.colors = o3d.utility.Vector3dVector(curtain_colors)

    # 5) Merge original pcd and curtain
    combined = pcd + curtain_pcd  # PointCloud has + operator to merge clouds.[web:3][web:7]
    return combined

def remove_interior_points(pcd, point_size=100):
    print("\nRemoving interior points...")

    points = np.asarray(pcd.points)
    n_points = len(points)

    min_bound = pcd.get_min_bound()
    max_bound = pcd.get_max_bound()
    center = pcd.get_center()

    # Expand bounding box slightly so cameras sit outside object
    expand = (max_bound - min_bound) * 0.5
    min_bound -= expand
    max_bound += expand

    # Generate camera locations
    cameras = []
    for x in [min_bound[0], max_bound[0]]:
        for y in [min_bound[1], max_bound[1]]:
            cameras.append([x, y, max_bound[2]])

    for x in [min_bound[0], max_bound[0]]:
        cameras.append([x, center[1], max_bound[2]])
    for y in [min_bound[1], max_bound[1]]:
        cameras.append([center[0], y, max_bound[2]])

    diameter = np.linalg.norm(max_bound - min_bound)
    radius = diameter * point_size

    visibility_count = np.zeros(n_points)

    # Run HPR from each camera
    for cam in cameras:
        _, visible_idx = pcd.hidden_point_removal(cam, radius)
        visibility_count[visible_idx] += 1

    # Keep points visible from at least 2 cameras
    threshold = 1
    keep_idx = np.where(visibility_count >= threshold)[0]

    shell_pcd = pcd.select_by_index(keep_idx)

    return shell_pcd

def add_normals(pcd, radius, max_nn):
    print("\nAdding normals...")

    # Your car point cloud 'pcd'
    interior_pt = np.mean(np.asarray(pcd.points), axis=0)  # Car center of mass

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius,  # increase radius
            max_nn=max_nn
        )
    )

    # Orient away from interior point
    normals = np.asarray(pcd.normals)
    points = np.asarray(pcd.points)

    outward_dirs = points - interior_pt
    outward_dirs /= np.linalg.norm(outward_dirs, axis=1)[:, np.newaxis]

    dot_prods = np.sum(normals * outward_dirs, axis=1)
    flip_mask = dot_prods < 0
    normals[flip_mask] *= -1

    # Reapply normals
    pcd.normals = o3d.utility.Vector3dVector(normals)

    return pcd

def generate_poisson_mesh(pcd, depth = 9, scale = 1.0):
    print("\nGenerating poisson mesh...")

    with o3d.utility.VerbosityContextManager(
            o3d.utility.VerbosityLevel.Debug) as cm:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth, scale=scale
        )

    return mesh, densities

def fill_holes(legacy_mesh, hole_size=0.1):
    print("\nFilling holes...")

    # Assume you start from a legacy mesh
    legacy_mesh.remove_duplicated_vertices()
    legacy_mesh.remove_degenerate_triangles()
    legacy_mesh.remove_unreferenced_vertices()

    # Convert to tensor mesh
    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(legacy_mesh)

    # Fill holes up to a certain radius (tune hole_size to your scale)
    tmesh_filled = tmesh.fill_holes(hole_size=hole_size)

    # Back to legacy
    mesh_filled = tmesh_filled.to_legacy()

    return mesh_filled


def smoothen_mesh(mesh, smoothing_factor = 3):
    print("\nSmoothing mesh...")

    mesh = mesh.filter_smooth_simple(number_of_iterations=smoothing_factor)
    mesh.compute_vertex_normals()
    return mesh

def intersect_edge(p1, p2, z_cut):
    t = (z_cut - p1[2]) / (p2[2] - p1[2])
    return p1 + t * (p2 - p1)

def slice_mesh_at_z(mesh, z_cut=0.0):
    print("\nSlicing mesh...")

    mesh.compute_vertex_normals()

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    new_vertices = vertices.tolist()
    new_triangles = []

    for tri in triangles:
        pts = vertices[tri]
        above_mask = pts[:, 2] >= z_cut

        if np.all(above_mask):
            new_triangles.append(tri.tolist())
            continue

        if not np.any(above_mask):
            continue

        kept_pts = pts[above_mask]
        removed_pts = pts[~above_mask]
        kept_idx = tri[above_mask]

        # Case 1: one vertex above
        if len(kept_pts) == 1:
            p0 = kept_pts[0]
            p1 = intersect_edge(p0, removed_pts[0], z_cut)
            p2 = intersect_edge(p0, removed_pts[1], z_cut)

            i0 = int(kept_idx[0])
            i1 = len(new_vertices)
            i2 = len(new_vertices) + 1

            new_vertices.append(p1.tolist())
            new_vertices.append(p2.tolist())

            new_triangles.append([i0, i1, i2])

        # Case 2: two vertices above
        elif len(kept_pts) == 2:
            p0, p1 = kept_pts
            p2 = removed_pts[0]

            i0, i1 = map(int, kept_idx)

            ip0 = intersect_edge(p0, p2, z_cut)
            ip1 = intersect_edge(p1, p2, z_cut)

            i2 = len(new_vertices)
            i3 = len(new_vertices) + 1

            new_vertices.append(ip0.tolist())
            new_vertices.append(ip1.tolist())

            new_triangles.append([i0, i1, i2])
            new_triangles.append([i1, i3, i2])

    if len(new_vertices) == 0 or len(new_triangles) == 0:
        raise ValueError("Resulting mesh is empty. Check z_cut value.")

    new_vertices = np.asarray(new_vertices, dtype=np.float64)
    new_triangles = np.asarray(new_triangles, dtype=np.int32)

    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(new_vertices)
    new_mesh.triangles = o3d.utility.Vector3iVector(new_triangles)

    new_mesh.remove_duplicated_vertices()
    new_mesh.remove_degenerate_triangles()
    new_mesh.remove_unreferenced_vertices()
    new_mesh.compute_vertex_normals()

    return new_mesh

def scale_mesh(mesh, scale_factor):
    print("\nScaling mesh...")

    mesh_scaled = mesh.scale(scale=scale_factor, center=[0,0,0])
    return mesh_scaled


def main():
    # get radom file
    if not os.path.exists(PCD_LOAD_LOCATION):
        print("\033[31mInvalid input path: {}".format(PCD_LOAD_LOCATION))
        exit (1)

    obj = os.scandir(PCD_LOAD_LOCATION)
    pcds = []
    for entry in obj:
        if entry.is_file():
            pcds.append(entry.name)

    if len(pcds) == 0:
        print("\033[31mNo pcds found in {}".format(PCD_LOAD_LOCATION))
        exit (1)

    file_name = pcds[math.floor(random.random() * len(pcds))][0: -4]

    start_time = time.time()
    full_input_path = (
            PCD_LOAD_LOCATION
            + file_name
            + ".pcd"
    )
    full_pcd_path = (
            CLEANED_PCD_LOCATION
            + file_name
            + "_cleaned_"
            + str(math.floor(start_time))
            + ".pcd"
    )
    full_stl_path = (
            STL_SAVE_LOCATION
            + file_name
            + "_meshed_"
            + str(math.floor(start_time))
            + ".stl"
    )

    if not os.path.exists(CLEANED_PCD_LOCATION):
        print("\033[33mWarning: Cleaned PCD folder does not exist, creating ... \033[0m\n{}".format(CLEANED_PCD_LOCATION))
        os.makedirs(CLEANED_PCD_LOCATION)
    if not os.path.exists(STL_SAVE_LOCATION):
        print("\033[33mWarning: Generated STL folder does not exist, creating ... \033[0m\n{}".format(CLEANED_PCD_LOCATION))
        os.makedirs(STL_SAVE_LOCATION)

    print("\nLoading point cloud from: {}".format(full_input_path))

    pcd = o3d.io.read_point_cloud(full_input_path)
    points = np.asarray(pcd.points)

    car = categorize_points(pcd, points)

    curtain_z = detect_wheel_curtain_height(pcd, car)

    cleaned_pcd = pcd.select_by_index(car)

    o3d.io.write_point_cloud(full_pcd_path, cleaned_pcd)

    cleaned_pcd = add_curtain_below_car(
        cleaned_pcd,
        slice_z=curtain_z,  # from wheel detection program
        slice_thickness=CURTAIN_SLICE_THICKNESS,
        bottom_z=0.0,
        n_layers=CURTAIN_LAYERS
    )

    cleaned_pcd = remove_interior_points(cleaned_pcd)

    cleaned_pcd = add_normals(
        cleaned_pcd,
        radius=NORMAL_RADIUS,
        max_nn=NORMAL_MAX_NEIGHBORS
    )

    if VOXEL_SIZE > 0:
        cleaned_pcd = cleaned_pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)

    mesh, densities = generate_poisson_mesh(
        cleaned_pcd,
        depth=POISSON_DEPTH
    )

    mesh = fill_holes(
        mesh,
        hole_size=FILL_HOLES_DIAMETER
    )

    mesh = smoothen_mesh(
        mesh,
        smoothing_factor=MESH_SMOOTHING_ITERATIONS
    )

    mesh = slice_mesh_at_z(mesh, z_cut=0.0)

    mesh = scale_mesh(mesh, scale_factor=SCALING_FACTOR)

    o3d.io.write_triangle_mesh(full_stl_path, mesh)

    print("\n" + "=" * 40)
    print(" COMPLETE - FULL CAR PRESERVED")
    print("=" * 40)
    print()
    print(f"{time.time() - start_time} seconds elapsed.")

    if SHOW_VISUALIZATIONS:
        o3d.visualization.draw_geometries([pcd])
        o3d.visualization.draw_geometries([cleaned_pcd])
        o3d.visualization.draw_geometries([mesh], mesh_show_back_face=True)

if __name__ == "__main__":
    main()
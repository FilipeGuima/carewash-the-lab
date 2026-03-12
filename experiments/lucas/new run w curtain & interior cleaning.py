import open3d as o3d
import numpy as np

import time
import math

import config as Config  #customer-configurable settings

def add_curtain_below_car(pcd,
                          slice_z=0.3,
                          slice_thickness=0.02,
                          bottom_z=0.0,
                          n_layers=10):
    # 1) Get points as numpy
    pts = np.asarray(pcd.points)  # (N, 3)

    # 2) Select points in a horizontal slice around slice_z
    z = pts[:, 2]
    mask = (z > slice_z - slice_thickness / 2.0) & (z < slice_z + slice_thickness / 2.0)
    slice_pts = pts[mask]
    if slice_pts.shape[0] == 0:
        print("No points found in the specified z slice.")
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

def remove_interior_points(pcd, pointsize=100):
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
    radius = diameter * 100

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
    with o3d.utility.VerbosityContextManager(
            o3d.utility.VerbosityLevel.Debug) as cm:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth, scale=scale
        )

    return mesh, densities

def fill_holes(legacy_mesh, hole_size=0.1):
    # Assume you start from a legacy mesh
    legacy_mesh.remove_duplicated_vertices()
    legacy_mesh.remove_degenerate_triangles()
    legacy_mesh.remove_unreferenced_vertices()

    # Convert to tensor mesh
    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(legacy_mesh)

    # Fill holes up to a certain radius (tune hole_size to your scale)
    tmesh_filled = tmesh.fill_holes(hole_size=hole_size)

    # Back to legacy if you want
    mesh_filled = tmesh_filled.to_legacy()

    return mesh_filled


def smoothen_mesh(mesh, smoothing_factor = 3):
    mesh = mesh.filter_smooth_simple(number_of_iterations=smoothing_factor)
    mesh.compute_vertex_normals()
    return mesh

def intersect_edge(p1, p2, z_cut):
    t = (z_cut - p1[2]) / (p2[2] - p1[2])
    return p1 + t * (p2 - p1)

def slice_mesh_at_z(mesh, z_cut=0.0):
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
    mesh_scaled = mesh.scale(scale_factor, center=[0,0,0])
    return mesh_scaled

starting = time.time()

file_name = "Amarok met schuim VGA_cleaned_20260211_174422"

pcd_directory = Config.CLEANED_PCD_LOCATION
full_pcd_path = pcd_directory + file_name + ".pcd"
cleaned_pcd = o3d.io.read_point_cloud(full_pcd_path)

# slice_z needs to be gathered from rufina's wheel detection program
cleaned_pcd = add_curtain_below_car(cleaned_pcd, slice_z=0.85, slice_thickness=Config.CURTAIN_CAR_DETECTION_HEIGHT, bottom_z=0.0, n_layers=Config.CURTAIN_LAYERS)
cleaned_pcd = remove_interior_points(cleaned_pcd)
cleaned_pcd = add_normals(cleaned_pcd, radius=Config.NORMAL_RADIUS, max_nn=Config.NORMAL_MAX_NEIGHBORS)
if Config.VOXEL_SIZE > 0: cleaned_pcd = cleaned_pcd.voxel_down_sample(voxel_size=Config.VOXEL_SIZE)
mesh, densities = generate_poisson_mesh(cleaned_pcd, depth=Config.POISSON_DEPTH)
mesh = fill_holes(mesh, hole_size=Config.FILL_HOLES_RADIUS)
mesh = smoothen_mesh(mesh, smoothing_factor=Config.MESH_SMOOTHING_ITERATIONS)
mesh = slice_mesh_at_z(mesh, z_cut=0.0)

if Config.SHOW_VISUALIZATIONS: o3d.visualization.draw_geometries([mesh], mesh_show_back_face=True)

mesh = scale_mesh(mesh, scale_factor=Config.SCALING_FACTOR)

full_stl_path = Config.STL_SAVE_LOCATION + file_name + "_meshed_" + str(math.floor(time.time())) + ".stl"

o3d.io.write_triangle_mesh(full_stl_path, mesh)

print(str(time.time()-starting)+" seconds elapsed.")


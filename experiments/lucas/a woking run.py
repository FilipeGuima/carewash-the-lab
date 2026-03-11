import open3d as o3d
import numpy as np

import config as Config  #customer-configurable settings

def remove_below_z(pcd, slice_z, include_equal=True):
    points = np.asarray(pcd.points)
    if include_equal:
        mask = points[:, 2] >= slice_z
    else:
        mask = points[:, 2] > slice_z

    # Filter points
    new_points = points[mask]

    # If you have colors and/or normals, filter them too
    if pcd.has_colors():
        colors = np.asarray(pcd.colors)[mask]
    else:
        colors = None
    if pcd.has_normals():
        normals = np.asarray(pcd.normals)[mask]
    else:
        normals = None

    # Create new pcd (safer than in-place reassignment if you track sizes)
    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = o3d.utility.Vector3dVector(new_points)
    if colors is not None:
        new_pcd.colors = o3d.utility.Vector3dVector(colors)
    if normals is not None:
        new_pcd.normals = o3d.utility.Vector3dVector(normals)

    return new_pcd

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

def add_normals(pcd, radius, max_nn):
    # Your car point cloud 'pcd'
    interior_pt = np.mean(np.asarray(pcd.points), axis=0)  # Car center of mass

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.1,  # increase radius
            max_nn=50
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

    pcd.normals = o3d.utility.Vector3dVector(normals)

    return pcd

def generate_poisson_mesh(pcd, depth = 8, scale = 1.0):
    with o3d.utility.VerbosityContextManager(
            o3d.utility.VerbosityLevel.Debug) as cm:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth, scale=scale
        )

    return mesh, densities

def smoothen_mesh(mesh, smoothing_factor = 5):
    mesh = mesh.filter_smooth_simple(number_of_iterations=smoothing_factor)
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

pcd_path = "output/cleaned_pcd/GEFUSEERD_2026-02-21_16-20-19-new_cleaned_20260225_150422.pcd"
# pcd_path = Config.CLEANED_PCD_LOCATION

pcd = o3d.io.read_point_cloud(pcd_path)

pcd = remove_below_z(pcd, slice_z=Config.CURTAIN_HEIGHT-Config.CURTAIN_CAR_DETECTION_HEIGHT, include_equal=True)

pcd = add_curtain_below_car(pcd, slice_z=Config.CURTAIN_HEIGHT, slice_thickness=Config.CURTAIN_CAR_DETECTION_HEIGHT, n_layers=Config.CURTAIN_LAYERS)

pcd = pcd.voxel_down_sample(voxel_size=Config.VOXEL_SIZE)

pcd = add_normals(pcd, radius=Config.NORMAL_RADIUS ,max_nn=Config.NORMAL_MAX_NEIGHBORS)

mesh, densities = generate_poisson_mesh(pcd, depth = Config.POISSON_DEPTH, scale = 1.0)

mesh = smoothen_mesh(mesh)

mesh = slice_mesh_at_z(mesh, z_cut=0.0)

if Config.SHOW_VISUALIZATIONS:
    o3d.visualization.draw_geometries([mesh], mesh_show_back_face=True)

stl_path = Config.STL_SAVE_LOCATION + "file.stl"

o3d.io.write_triangle_mesh(stl_path, mesh)
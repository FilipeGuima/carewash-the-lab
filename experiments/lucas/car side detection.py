import open3d as o3d
import numpy as np

import config as Config  #customer-configurable settings

def extract_paint_sides_only(pcd):
    """SIMPLE: Extract side planes → paint red → show with original"""

    # Estimate normals first
    pcd.estimate_normals()

    # Downsample for faster plane detection
    pcd_down = pcd.voxel_down_sample(0.01)

    # Find vertical side planes (left/right car sides)
    side_clouds = []
    temp_pcd = pcd_down

    print("Finding side planes...")
    for i in range(6):
        if len(temp_pcd.points) < 100:
            break

        # RANSAC plane detection
        plane_model, inliers = temp_pcd.segment_plane(
            distance_threshold=0.015,
            ransac_n=3,
            num_iterations=500
        )
        [a, b, c, d] = plane_model

        # VERTICAL PLANES ONLY (small Y-normal component = car sides)
        if abs(b) < 0.25:  # Tune this threshold
            print(f"  Side plane {i}: Y-normal = {b:.3f}")

            # Extract full-resolution side points
            side_pcd = pcd.select_by_index(inliers)
            side_pcd.paint_uniform_color([1, 0, 0])  # RED

            side_clouds.append(side_pcd)

        # Remove plane points for next iteration
        temp_pcd = temp_pcd.select_by_index(inliers, invert=True)

    # Original cloud stays normal color
    pcd.paint_uniform_color([0.7, 0.7, 0.7])  # Gray

    # Display: original gray + red sides highlighted
    if side_clouds:
        o3d.visualization.draw_geometries(
            [pcd] + side_clouds,
            window_name="SIDES HIGHLIGHTED (Red)"
        )
        print(f"✅ Found {len(side_clouds)} side planes painted RED")
    else:
        o3d.visualization.draw_geometries([pcd])
        print("No side planes found - adjust threshold")

    return side_clouds

def add_normals_fancy(pcd):
    # pcd is an open3d.geometry.PointCloud
    distances = pcd.compute_nearest_neighbor_distance()  # list/array of per‑point NN distances
    avg_dist = np.mean(distances)

    print("Average NN distance:", avg_dist)

    # Your car point cloud 'pcd'
    interior_pt = np.mean(np.asarray(pcd.points), axis=0)  # Car center of mass

    # Estimate normals
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=avg_dist * 2, max_nn=30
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

def my_extract_sides(pcd):
    assert (pcd.has_normals())

    # using all defaults
    oboxes = pcd.detect_planar_patches(
            normal_variance_threshold_deg=35,    # Strict normals (flat panels)
            coplanarity_deg=70,                  # Allow slight panel warp
            outlier_ratio=0.6,                   # Ignore 60% outliers
            min_plane_edge_length=0.1,           # Planes >10cm
            min_num_points=200,                  # 200+ points per panel
            search_param=o3d.geometry.KDTreeSearchParamKNN(knn=50)  # Larger neighborhood
    )

    print("Detected {} patches".format(len(oboxes)))

    # oboxes = np.

    geometries = []
    for obox in oboxes:
        mesh = o3d.geometry.TriangleMesh.create_from_oriented_bounding_box(obox, scale=[1, 1, 0.0001])
        mesh.paint_uniform_color(obox.color)
        geometries.append(mesh)
        geometries.append(obox)
    geometries.append(pcd)

    o3d.visualization.draw_geometries(geometries)

def get_top_y_planes_from_patches(pcd):
    """Using detect_planar_patches → extract 2 planes with highest Y-factor"""

    # MUST have normals first
    if not pcd.has_normals():
        pcd.estimate_normals()

    # Detect ALL planar patches
    print("Detecting planar patches...")
    patches = pcd.detect_planar_patches(
        normal_variance_threshold_deg=35,
        coplanarity_deg=70,
        outlier_ratio=0.5,
        min_plane_edge_length=0.1,
        min_num_points=200,
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=50)
    )

    print(f"Found {len(patches)} total patches")

    # Extract plane models from OrientedBoundingBoxes
    plane_info = []
    for i, patch in enumerate(patches):
        # Get plane normal from patch rotation matrix (3rd column = Z-axis of OBB)
        R = patch.R  # 3x3 rotation matrix
        normal = R[:, 2]  # 3rd column = plane normal

        # Plane equation: normal · (x - center) = 0
        center = patch.center
        a, b, c = normal
        d = -np.dot(normal, center)
        model = [a, b, c, d]

        # Y-factor = |b|
        plane_info.append({
            'patch': patch,
            'model': model,
            'y_factor': abs(b),
            'index': i
        })

    # SORT by highest |b| (Y-factor)
    plane_info.sort(key=lambda x: x['y_factor'], reverse=True)

    # TOP 2 planes
    top_planes = plane_info[:2]

    print("\nTop 2 planes by Y-factor:")
    for i, info in enumerate(top_planes):
        print(f"  {i + 1}. |b|={info['y_factor']:.3f} (patch {info['index']})")

    # Visualize top 2 patches
    pcd.paint_uniform_color([0.7, 0.7, 0.7])  # Gray original

    top_patch_meshes = []
    for info in top_planes:
        # Create thin mesh from OBB to visualize plane
        mesh = o3d.geometry.TriangleMesh.create_from_oriented_bounding_box(
            info['patch'], scale=[1, 1, 0.001])
        mesh.paint_uniform_color([1, 0, 0])  # Red
        top_patch_meshes.append(mesh)

    o3d.visualization.draw_geometries([pcd] + top_patch_meshes,
                                      window_name="Top 2 Y-Factor Planes")

    return top_planes


def cut_pcd_by_top_patches(pcd):
    """FIXED: Use actual plane models to segment"""

    # Get top 2 plane MODELS from patches
    top_planes = get_top_y_planes_from_patches(pcd)

    # PLANE 1: Use the ACTUAL plane model [a,b,c,d]
    plane1_model = top_planes[0]['model']  # [a,b,c,d]
    plane1_inliers_array, _ = pcd.segment_plane(
        distance_threshold=0.015,
        ransac_n=3,
        num_iterations=500,
        plane_model=plane1_model  # ← PASS THE PLANE MODEL HERE
    )
    plane1_inliers = plane1_inliers_array.tolist()
    plane1_pcd = pcd.select_by_index(plane1_inliers)
    plane1_pcd.paint_uniform_color([1, 0, 0])

    # PLANE 2: Same for second plane
    plane2_model = top_planes[1]['model']
    plane2_inliers_array, _ = pcd.segment_plane(
        distance_threshold=0.015,
        ransac_n=3,
        num_iterations=500,
        plane_model=plane2_model  # ← PASS THE PLANE MODEL
    )
    plane2_inliers = plane2_inliers_array.tolist()
    plane2_pcd = pcd.select_by_index(plane2_inliers)
    plane2_pcd.paint_uniform_color([0, 1, 0])

    # REST: Remove both sets of indices
    all_plane_inds_array = np.unique(np.concatenate([plane1_inliers_array, plane2_inliers_array]))
    rest_inds = np.setdiff1d(np.arange(len(pcd.points)), all_plane_inds_array)
    rest_pcd = pcd.select_by_index(rest_inds.tolist())
    rest_pcd.paint_uniform_color([0, 0, 1])

    return plane1_pcd, plane2_pcd, rest_pcd


def point_side_of_plane(point, a, b, c, d):
    """
    Determine if point is LEFT (-), RIGHT (+), or ON (0) the plane ax+by+cz+d=0

    Args:
        point: [x, y, z] coordinates
        a, b, c, d: plane equation coefficients

    Returns:
        side: -1 (left), 0 (on plane), +1 (right)
        distance: signed distance to plane
    """
    x, y, z = point

    # Plane equation value
    plane_value = a * x + b * y + c * z + d

    if abs(plane_value) < 1e-6:  # On plane (tolerance)
        return 0, 0.0
    elif plane_value > 0:
        return 1, plane_value  # Right side (positive)
    else:
        return -1, plane_value  # Left side (negative)

def classify_all_points(points, a, b, c, d):
    """
    Classify entire point cloud: left / on-plane / right
    """
    points = np.asarray(points)

    # Vectorized computation
    plane_values = (a * points[:, 0] +
                    b * points[:, 1] +
                    c * points[:, 2] + d)

    # Classify
    left_mask = plane_values < -1e-6
    on_plane_mask = np.abs(plane_values) < 1e-6
    right_mask = plane_values > 1e-6

    print(f"Left:  {np.sum(left_mask)} points")
    print(f"On plane: {np.sum(on_plane_mask)} points")
    print(f"Right: {np.sum(right_mask)} points")

    return left_mask, on_plane_mask, right_mask, plane_values

def clean(dirty_pcd):
    print("\nDetecting statistical outliers in car region...")

    _, inliers = dirty_pcd.remove_statistical_outlier(
        nb_neighbors=Config.OUTLIER_NEIGHBORS,
        std_ratio=Config.OUTLIER_STD_RATIO
    )

    return dirty_pcd.select_by_index(inliers)

def estimate_normals (pcd):
    # pcd is an open3d.geometry.PointCloud
    distances = pcd.compute_nearest_neighbor_distance()  # list/array of per‑point NN distances
    avg_dist = np.mean(distances)

    print("Average NN distance:", avg_dist)

    # Your car point cloud 'pcd'
    interior_pt = np.mean(np.asarray(pcd.points), axis=0)  # Car center of mass

    # Estimate normals
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=avg_dist * 2, max_nn=30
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

    # Verify
    o3d.visualization.draw_geometries([pcd], point_show_normal=True)

    return pcd

pcd_path = "output/cleaned_pcd/GEFUSEERD_2026-02-21_16-20-19-new_cleaned_20260225_150422.pcd"

pcd = o3d.io.read_point_cloud(pcd_path)

# JUST RUN THIS:
# sides = extract_paint_sides_only(pcd)

pcd = add_normals_fancy(pcd)
my_extract_sides(pcd)

# RUN:
# top_sides = get_top_y_planes_from_patches(pcd)

# RUN:
# plane1, plane2, rest = cut_pcd_by_top_patches(pcd)


# USAGE:
# Single point
top_planes = get_top_y_planes_from_patches(pcd)
right_plane_model = top_planes[0]['model']  # [a,b,c,d]
left_plane_model = top_planes[1]['model']  # [a,b,c,d]

# pcd = estimate_normals(pcd)

# All points in pcd
middle_right_mask, on_right_mask, right_mask, right_distances = classify_all_points(pcd.points,
                                                                                    a=right_plane_model[0], b=right_plane_model[1], c=right_plane_model[2], d=right_plane_model[3])
middle_left_mask, on_left_mask, left_mask, left_distances = classify_all_points(pcd.points,
                                                                                a=left_plane_model[0], b=left_plane_model[1], c=left_plane_model[2], d=left_plane_model[3])

right_pcd = pcd.select_by_index(np.where(right_mask)[0].tolist())
right_pcd.paint_uniform_color([1, 0, 0])
middle_pcd = pcd.select_by_index(np.where(middle_right_mask & middle_left_mask)[0].tolist())
middle_pcd.paint_uniform_color([0, 1, 0])
left_pcd = pcd.select_by_index(np.where(left_mask)[0].tolist())
left_pcd.paint_uniform_color([0, 0, 1])

old = [right_pcd, middle_pcd, left_pcd]

o3d.visualization.draw_geometries([right_pcd])
right_pcd = clean(right_pcd)
o3d.visualization.draw_geometries([right_pcd])

o3d.visualization.draw_geometries([left_pcd])
left_pcd = clean(left_pcd)
o3d.visualization.draw_geometries([left_pcd])

o3d.visualization.draw_geometries(old)
o3d.visualization.draw_geometries([right_pcd, middle_pcd, left_pcd])

# Extract point clouds
# middle_pcd = pcd.select_by_index(np.where(middle_right_mask)[0].tolist())
# right_pcd = pcd.select_by_index(np.where(right_mask)[0].tolist())
# on_plane_pcd = pcd.select_by_index(np.where(on_right_mask)[0].tolist())

semi_downsample = right_pcd + middle_pcd + left_pcd

# semi_downsample = estimate_normals(semi_downsample)

o3d.io.write_point_cloud("output/cleaned_pcd/side_filtered.pcd", semi_downsample.voxel_down_sample(voxel_size=0.05))
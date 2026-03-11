import open3d as o3d
import numpy as np

pcd_path = "output/cleaned_pcd/Amarok met schuim VGA_cleaned_20260211_174422.pcd"

pcd = o3d.io.read_point_cloud(pcd_path)

def add_normals_nice(pcd):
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

def project_points_to_plane(points, plane_model):
    """MANUAL plane projection (replacement for missing project_to_plane)"""
    a, b, c, d = plane_model
    normal = np.array([a, b, c])
    normal = normal / np.linalg.norm(normal)

    pts = np.asarray(points)
    dist = np.dot(pts, normal) + d
    projected_pts = pts - dist[:, np.newaxis] * normal
    return projected_pts


def complete_car_processing_pipeline(pcd):
    """
    FIXED PIPELINE: Side ID → Mirror cleaning → Curtain → Final assembly
    """
    print("🔄 Preprocessing...")

    pcd_down = pcd.voxel_down_sample(0.005)

    # ==================== 1. EXTRACT SIDE PLANES ====================
    print("🔍 Extracting side planes...")
    side_data = []
    pcd_temp = pcd_down

    for i in range(8):
        if len(pcd_temp.points) < 200: break

        model, inliers = pcd_temp.segment_plane(0.01, 3, 1000)
        [a, b, c, d] = model

        # VERTICAL SIDES ONLY (small Y-normal)
        if abs(b) < 0.3:
            side_pcd = pcd.select_by_index(inliers)
            side_data.append({'model': model, 'pcd': side_pcd})
            print(f"  Side plane {len(side_data)}: normal Y={b:.3f}")

        pcd_temp = pcd_temp.select_by_index(inliers, invert=True)

    # ==================== 2. CLEAN SIDES → MIRRORS ONLY ====================
    print("✨ Cleaning sides...")
    clean_mirror_meshes = []

    for side in side_data:
        # *** FIXED: Manual plane projection ***
        side_pts = np.asarray(side['pcd'].points)
        projected_pts = project_points_to_plane(side_pts, side['model'])
        flat_side_pcd = o3d.geometry.PointCloud()
        flat_side_pcd.points = o3d.utility.Vector3dVector(projected_pts)

        # Outlier removal → kills everything but mirrors
        clean_side, _ = flat_side_pcd.remove_statistical_outlier(30, 1.5)

        # Cluster → get mirror cluster
        labels = np.array(clean_side.cluster_dbscan(eps=0.03, min_points=50))
        if len(np.unique(labels)) > 2:
            cluster_sizes = np.bincount(labels[labels >= 0])
            largest_nonzero = np.argmax(cluster_sizes[1:]) + 1
            mirror_mask = labels == largest_nonzero
            mirrors_only = clean_side.select_by_index(np.where(mirror_mask)[0])
        else:
            mirrors_only = clean_side

        mirrors_only.estimate_normals()

        # Mirror mesh
        mirror_mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            mirrors_only, depth=8)
        clean_mirror_meshes.append(mirror_mesh)

    # ==================== 3. CURTAIN FROM SIDE SILHOUETTES ====================
    print("🎭 Generating curtain...")
    curtain_mesh = create_curtain_from_side_planes(side_data)

    # ==================== 4. FINAL CAR + VISUALIZATION ====================
    print("🏗️ Final assembly...")

    pcd = add_normals_nice(pcd)

    full_car_mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=10)

    # Color code
    full_car_mesh.paint_uniform_color([0.7, 0.7, 0.7])  # Gray car
    curtain_mesh.paint_uniform_color([0, 0, 1])  # Blue curtain
    for mirror in clean_mirror_meshes:
        mirror.paint_uniform_color([1, 0, 0])  # Red mirrors

    scene = [full_car_mesh, curtain_mesh] + clean_mirror_meshes
    o3d.visualization.draw_geometries(scene, window_name="✅ FIXED PIPELINE")

    print(f"✅ SUCCESS! {len(clean_mirror_meshes)} mirrors + curtain + full car")
    return full_car_mesh, curtain_mesh, clean_mirror_meshes


def create_curtain_from_side_planes(side_data, ground_z=-0.5):
    """Simple curtain: convex hull of all side points extruded to ground"""
    all_side_pts = []
    for side in side_data:
        pts = np.asarray(side['pcd'].points)
        all_side_pts.append(pts)

    combined_pts = np.vstack(all_side_pts)
    silhouette = o3d.geometry.PointCloud()
    silhouette.points = o3d.utility.Vector3dVector(combined_pts)

    silhouette = add_normals_nice(silhouette)

    # Convex hull → curtain silhouette
    silhouette_hull, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(silhouette, depth=7)

    # Extrude to ground (simple version)
    pts = np.asarray(silhouette_hull.sample_points_uniformly(100).points)
    bottom_pts = pts.copy()
    bottom_pts[:, 2] = ground_z

    bottom_hull = o3d.geometry.PointCloud()
    bottom_hull.points = o3d.utility.Vector3dVector(bottom_pts)

    bottom_hull.estimate_normals()

    curtain = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(bottom_hull)[0]

    curtain.compute_vertex_normals()
    return curtain


import open3d as o3d
import numpy as np


def get_planes_highest_y_factor(pcd):
    """Extract ALL planes, then sort by |b| (Y-factor) and take top 2"""

    pcd.estimate_normals()
    pcd_down = pcd.voxel_down_sample(0.01)

    all_planes = []

    # Extract planes iteratively
    temp_pcd = pcd_down
    for i in range(10):  # Max 10 planes
        if len(temp_pcd.points) < 100:
            break

        model, inliers = temp_pcd.segment_plane(0.015, 3, 1000)
        [a, b, c, d] = model

        # Store plane with its Y-factor (|b|)
        all_planes.append({
            'model': model,
            'inliers': inliers,
            'y_factor': abs(b),  # |b| = strength of Y-normal component
            'index': i
        })

        temp_pcd = temp_pcd.select_by_index(inliers, invert=True)

    # SORT by highest Y-factor (largest |b|)
    all_planes.sort(key=lambda x: x['y_factor'], reverse=True)

    # Take TOP 2
    top_planes = all_planes[:2]

    print("All planes sorted by Y-factor (|b|):")
    for i, plane in enumerate(all_planes[:5]):  # Show top 5
        print(f"  {i + 1}. |b|={plane['y_factor']:.3f} (plane {plane['index']})")

    # Extract point clouds for top 2 planes
    top_plane_clouds = []
    for plane in top_planes:
        side_pcd = pcd.select_by_index(plane['inliers'])
        side_pcd.paint_uniform_color([1, 0, 0])  # Red
        top_plane_clouds.append(side_pcd)

    # Visualize
    pcd.paint_uniform_color([0.7, 0.7, 0.7])  # Gray original
    o3d.visualization.draw_geometries(top_plane_clouds,
                                      window_name="Top 2 Y-Factor Planes (RED)")

    return top_plane_clouds, top_planes

# RUN:
sides, plane_info = get_planes_highest_y_factor(pcd)
# 🔥 JUST RUN THIS:
# full_car, curtain, mirrors = complete_car_processing_pipeline(pcd)
# o3d.io.write_triangle_mesh("final_car.obj", full_car)
# o3d.io.write_triangle_mesh("curtain.obj", curtain)
# print("💾 Saved!")

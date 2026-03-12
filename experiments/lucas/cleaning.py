"""
Heavily cut down version of Rufina's cleaning tool
====================================
"""

import open3d as o3d
import numpy as np
from config_loader import load_config
import time
import math

config = load_config('config.yaml')

def categorize_points(pcd, points):
    """Categorize all points - KEEPS FULL CAR BODY"""
    print("\n" + "=" * 60)
    print("CATEGORIZING POINT CLOUD DATA")
    print("=" * 60)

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

def main():
    start_time = time.time()

    file_name = "Amarok met schuim VGA"
    input_file = config.get('file_paths', 'pcd_load_location') + file_name + ".pcd"

    pcd = o3d.io.read_point_cloud(input_file)
    points = np.asarray(pcd.points)

    car = categorize_points(pcd, points)

    curtain_z = detect_wheel_curtain_height(pcd, car)

    cleaned_pcd = pcd.select_by_index(car)

    full_stl_path = config.get('file_paths', 'cleaned_pcd_location') + file_name + "_meshed_" + str(math.floor(time.time())) + ".pcd"

    o3d.io.write_point_cloud(full_stl_path, cleaned_pcd)

    print(curtain_z)

    print("\n" + "=" * 40)
    print(" COMPLETE - FULL CAR PRESERVED")
    print("=" * 40)

    print(str(time.time() - start_time) + " seconds")

    o3d.visualization.draw_geometries([cleaned_pcd])


if __name__ == "__main__":
    main()
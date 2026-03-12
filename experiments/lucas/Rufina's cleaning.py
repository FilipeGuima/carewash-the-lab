"""
PCD Exploration and Diagnostic Tool
====================================
"""

import open3d as o3d
import numpy as np
from datetime import datetime
from config_loader import load_config
import time

config = load_config('config.yaml')


def load_point_cloud(filepath):
    """Load and display basic statistics about the point cloud"""
    print("\n" + "=" * 60)
    print("LOADING POINT CLOUD DATA")
    print("=" * 60)

    pcd = o3d.io.read_point_cloud(filepath)
    points = np.asarray(pcd.points)

    print(f"File: {filepath}")
    print(f"Total points: {len(points):,}")
    print(f"Bounding box:")
    print(f"   X: {points[:, 0].min():.3f} to {points[:, 0].max():.3f} m")
    print(f"   Y: {points[:, 1].min():.3f} to {points[:, 1].max():.3f} m")
    print(f"   Z: {points[:, 2].min():.3f} to {points[:, 2].max():.3f} m")

    return pcd, points


def categorize_points(pcd, points):
    """Categorize all points - KEEPS FULL CAR BODY"""
    print("\n" + "=" * 60)
    print("CATEGORIZING POINT CLOUD DATA")
    print("=" * 60)

    categories = {
        'floor': [],
        'ceiling': [],
        'side_walls': [],
        'car_body': [],  # INCLUDES wheels and undercarriage
        'statistical_noise': [],
        'isolated_points': [],
        'below_curtain': [],
    }

    voxel_size = config.get('data_quality', 'voxel_size')
    curtain_height = config.get('physical_constraints', 'curtain_height')
    outlier_neighbors = config.get('noise_detection', 'outlier_neighbors')
    outlier_std_ratio = config.get('noise_detection', 'outlier_std_ratio')
    cluster_epsilon = config.get('noise_detection', 'cluster_epsilon')
    cluster_min_points = config.get('noise_detection', 'cluster_min_points')

    pcd_ds = pcd.voxel_down_sample(voxel_size=voxel_size)
    pcd_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=50))

    z_values = points[:, 2]

    print("\n Detecting horizontal planes (floor/ceiling)...")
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
                'points_below_ratio': points_below_ratio,
                'num_points': len(inliers)
            })
            print(f"   Plane at z={z_mean:.3f}m, {points_below_ratio * 100:.1f}% points below")

        remaining = remaining.select_by_index(inliers, invert=True)

    floor_z = None
    upward_planes = [p for p in horizontal_planes if p['normal_z'] > 0]
    floor_candidates = [p for p in upward_planes if p['points_below_ratio'] < 0.10]
    if floor_candidates:
        floor_z = min(floor_candidates, key=lambda p: p['z'])['z']
        print(f"✓ Floor identified at z={floor_z:.3f}m")

    # Identify ceiling
    ceiling_z = None
    downward_planes = [p for p in horizontal_planes if p['normal_z'] < 0]
    ceiling_candidates = [p for p in downward_planes if p['points_below_ratio'] > 0.90]
    if ceiling_candidates:
        ceiling_z = max(ceiling_candidates, key=lambda p: p['z'])['z']
        print(f"✓ Ceiling identified at z={ceiling_z:.3f}m")

    print("\nCategorizing individual points...")
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()
    x_range = x_max - x_min
    y_range = y_max - y_min
    x_margin = x_range * 0.05
    y_margin = y_range * 0.05

    print(f"   Side wall margins: X ±{x_margin:.2f}m, Y ±{y_margin:.2f}m")

    for i, pt in enumerate(points):
        x, y, z = pt

        if floor_z is not None and abs(z - floor_z) < 0.10:
            categories['floor'].append(i)
        elif ceiling_z is not None and abs(z - ceiling_z) < 0.10:
            categories['ceiling'].append(i)
        elif floor_z is not None and z < floor_z + curtain_height:
            categories['below_curtain'].append(i)
        elif (x < x_min + x_margin or x > x_max - x_margin or
              y < y_min + y_margin or y > y_max - y_margin):
            categories['side_walls'].append(i)
        else:
            categories['car_body'].append(i)

    if len(categories['car_body']) > 0:
        print("\nDetecting statistical outliers...")
        car_pcd = pcd.select_by_index(categories['car_body'])
        _, inliers = car_pcd.remove_statistical_outlier(
            nb_neighbors=outlier_neighbors, std_ratio=outlier_std_ratio
        )

        inlier_set = set(inliers)
        for idx, car_idx in enumerate(categories['car_body']):
            if idx not in inlier_set:
                categories['statistical_noise'].append(car_idx)
        categories['car_body'] = [categories['car_body'][i] for i in inliers]

    # Cluster detection
    if len(categories['car_body']) > 0:
        print("\nDetecting isolated point clusters...")
        car_pcd = pcd.select_by_index(categories['car_body'])
        labels = np.array(car_pcd.cluster_dbscan(eps=cluster_epsilon, min_points=cluster_min_points))

        if labels.size > 0 and np.any(labels >= 0):
            largest_label = np.argmax(np.bincount(labels[labels >= 0]))
            for idx, label in enumerate(labels):
                if label != largest_label and label >= 0:
                    categories['isolated_points'].append(categories['car_body'][idx])
            categories['car_body'] = [categories['car_body'][i] for i, l in enumerate(labels) if l == largest_label]

    # Summary
    print("\n" + "=" * 60)
    print("CATEGORIZATION SUMMARY")
    print("=" * 60)
    total = len(points)
    print(f"\nVALID CAR DATA (with wheels & undercarriage):")
    print(f"   Car body: {len(categories['car_body']):,} points ({len(categories['car_body']) / total * 100:.1f}%)")
    print(f"\nNOISE (will be removed):")
    print(f"   Floor: {len(categories['floor']):,} points")
    print(f"   Ceiling: {len(categories['ceiling']):,} points")
    print(f"   Side walls: {len(categories['side_walls']):,} points")
    print(f"   Below curtain: {len(categories['below_curtain']):,} points")
    print(f"   Statistical outliers: {len(categories['statistical_noise']):,} points")
    print(f"   Isolated clusters: {len(categories['isolated_points']):,} points")

    return categories


def detect_wheel_curtain_height(pcd, car_indices, features):
    """
    Detect wheel top height for INFORMATION ONLY - does NOT cut.
    Logs where curtain would be if we were cutting.
    """
    print("\n" + "=" * 60)
    print("DETECTING WHEEL TOP HEIGHT (INFO ONLY)")
    print("=" * 60)

    if len(car_indices) == 0:
        print("⚠ No car body data")
        return None, None

    car_pcd = pcd.select_by_index(car_indices)
    car_points = np.asarray(car_pcd.points)

    curtain_z = None
    wheel_info = {}

    if 'wheels' in features and len(features['wheels']) > 0:
        wheel_indices = features['wheels']
        wheel_points = car_points[wheel_indices]

        # Find HIGHEST Z point in wheel area
        wheel_top_z = np.max(wheel_points[:, 2])
        safety_margin = 0.05
        curtain_z = wheel_top_z + safety_margin

        print(f"   Wheel top detected at: {wheel_top_z:.3f}m")
        print(f"   Curtain would be at: {curtain_z:.3f}m (with {safety_margin * 100:.0f}cm margin)")

        wheel_info = {
            'wheel_top_z': wheel_top_z,
            'curtain_z': curtain_z,
            'wheel_points': len(wheel_points)
        }
    else:
        z_min = np.min(car_points[:, 2])
        z_max = np.max(car_points[:, 2])
        curtain_z = z_min + (z_max - z_min) * 0.20
        print(f"  ⚠ No wheels detected")
        print(f"    Curtain would be at: {curtain_z:.3f}m (estimated 20% of height)")
        wheel_info = {
            'wheel_top_z': None,
            'curtain_z': curtain_z,
            'wheel_points': 0
        }

    return curtain_z, wheel_info


def detect_car_features(pcd, car_indices):
    """Detect car features for visualization only"""
    print("\n" + "=" * 60)
    print("DETECTING CAR FEATURES")
    print("=" * 60)

    if len(car_indices) == 0:
        print(" No car body data")
        return {}, None

    car_pcd = pcd.select_by_index(car_indices)
    points = np.asarray(car_pcd.points)
    aabb = car_pcd.get_axis_aligned_bounding_box()
    extent = aabb.get_extent()
    center = aabb.get_center()

    features = {}

    # Wheels
    wheel_mask = ((points[:, 2] < center[2] - extent[2] * 0.1) &
                  (abs(points[:, 1] - center[1]) > extent[1] * 0.3))

    features['wheels'] = np.where(wheel_mask)[0]
    print(f"   Wheels: {len(features['wheels'])} points")

    # Mirrors
    y_threshold = extent[1] * 0.30
    mirror_z_low = center[2] - extent[2] * 0.05
    mirror_z_high = center[2] + extent[2] * 0.25
    mirror_mask = ((points[:, 2] > mirror_z_low) & (points[:, 2] < mirror_z_high) &
                   (abs(points[:, 1] - center[1]) > y_threshold))
    features['mirrors'] = np.where(mirror_mask)[0]
    print(f"   Mirrors: {len(features['mirrors'])} points")

    # Roof
    roof_mask = points[:, 2] > center[2] + extent[2] * 0.3
    features['roof'] = np.where(roof_mask)[0]
    print(f"   Roof: {len(features['roof'])} points")

    # Extremes
    front_mask = points[:, 0] > center[0] + extent[0] * 0.32
    rear_mask = points[:, 0] < center[0] - extent[0] * 0.41
    features['front_extreme'] = np.where(front_mask)[0]
    features['rear_extreme'] = np.where(rear_mask)[0]
    print(f"   Front: {len(features['front_extreme'])} points")
    print(f"   Rear: {len(features['rear_extreme'])} points")

    return features, aabb


def measure_car_dimensions(pcd, car_indices):
    """Measure FULL car dimensions (with wheels & undercarriage)"""
    print("\n" + "=" * 60)
    print("CAR DIMENSIONS (FULL CAR)")
    print("=" * 60)

    if len(car_indices) == 0:
        print("No data")
        return None, None

    max_length = config.get('physical_constraints', 'max_car_length')
    max_width = config.get('physical_constraints', 'max_car_width')
    max_height = config.get('physical_constraints', 'max_car_height')

    car_pcd = pcd.select_by_index(car_indices)
    aabb = car_pcd.get_axis_aligned_bounding_box()
    extent = aabb.get_extent()
    length, width, height = extent[0], extent[1], extent[2]

    print(f"\n Measured:")
    print(f"   Length: {length:.3f}m ({length * 100:.1f}cm)")
    print(f"   Width: {width:.3f}m ({width * 100:.1f}cm)")
    print(f"   Height: {height:.3f}m ({height * 100:.1f}cm)")

    print(f"\n Validation:")
    print(f"   Length: {'✓ OK' if length <= max_length else '✗ EXCEEDS'}")
    print(f"   Width: {'✓ OK' if width <= max_width else '✗ EXCEEDS'}")
    print(f"   Height: {'✓ OK' if height <= max_height else '✗ EXCEEDS'}")

    return {
        'length': length,
        'width': width,
        'height': height,
        'within_limits': (length <= max_length and width <= max_width and height <= max_height)
    }, aabb


def visualize_categorized_data(pcd, categories, features):
    """Visualize with color coding"""
    print("\n" + "=" * 60)
    print("VISUALIZATION")
    print("=" * 60)

    points = np.asarray(pcd.points)
    colors = np.zeros((len(points), 3))
    colors[:] = [0.5, 0.5, 0.5]

    if len(categories['car_body']) > 0:
        colors[categories['car_body']] = [0, 1, 0]
    if len(categories['floor']) > 0:
        colors[categories['floor']] = [1, 0, 0]
    if len(categories['ceiling']) > 0:
        colors[categories['ceiling']] = [0, 0, 1]
    if len(categories['side_walls']) > 0:
        colors[categories['side_walls']] = [1, 1, 0]
    if len(categories['statistical_noise']) > 0:
        colors[categories['statistical_noise']] = [1, 0, 1]
    if len(categories['isolated_points']) > 0:
        colors[categories['isolated_points']] = [0, 0, 0]
    if len(categories['below_curtain']) > 0:
        colors[categories['below_curtain']] = [1, 0.5, 0]

    pcd.colors = o3d.utility.Vector3dVector(colors)

    print("\n🎨 Colors:")
    print("   🟢 Green = Car body (FULL CAR - wheels & undercarriage kept)")
    print("   🔴 Red = Floor")
    print("   🔵 Blue = Ceiling")
    print("   🟡 Yellow = Walls")

    o3d.visualization.draw_geometries([pcd], window_name="Full Car - No Cutting")

    if categories['car_body'] and features:
        print("\nFeature view...")
        car_pcd = pcd.select_by_index(categories['car_body'])
        car_colors = np.array([[0.7, 0.7, 0.7]] * len(categories['car_body']))

        if 'wheels' in features and len(features['wheels']) > 0:
            car_colors[features['wheels']] = [0, 1, 0]
        if 'mirrors' in features and len(features['mirrors']) > 0:
            car_colors[features['mirrors']] = [1, 0, 0]
        if 'roof' in features and len(features['roof']) > 0:
            car_colors[features['roof']] = [0, 0, 1]

        car_pcd.colors = o3d.utility.Vector3dVector(car_colors)
        o3d.visualization.draw_geometries([car_pcd], window_name="Features")


def generate_report(filepath, categories, features, points, dimensions, curtain_z, wheel_info):
    """Generate report with wheel detection info"""
    report = []
    report.append("=" * 70)
    report.append("DIAGNOSTIC REPORT - FULL CAR (NO CUTTING)")
    report.append("=" * 70)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"File: {filepath}")
    report.append("")
    report.append(f"Total points: {len(points):,}")
    report.append(f"Car body (with wheels & undercarriage): {len(categories['car_body']):,}")
    report.append("")

    if dimensions:
        report.append("DIMENSIONS (FULL CAR):")
        report.append(f"  Length: {dimensions['length']:.3f}m")
        report.append(f"  Width: {dimensions['width']:.3f}m")
        report.append(f"  Height: {dimensions['height']:.3f}m")
        report.append("")

    if wheel_info:
        report.append("WHEEL DETECTION (INFO ONLY - NOT USED FOR CUTTING):")
        if wheel_info.get('wheel_top_z'):
            report.append(f"  Wheel top detected at: {wheel_info['wheel_top_z']:.3f}m")
            report.append(f"  Curtain would be at: {wheel_info['curtain_z']:.3f}m")
        else:
            report.append(f"  No wheels detected")
            report.append(f"  Estimated curtain: {wheel_info['curtain_z']:.3f}m")
        report.append(f"  NOTE: Car saved with full undercarriage intact")
        report.append("")

    report.append("=" * 70)

    report_text = "\n".join(report)
    print("\n" + report_text)
    return report_text


def save_files(pcd, categories, report_text, input_filepath):
    """Save outputs"""
    import os
    from pathlib import Path

    print("\n" + "=" * 60)
    print("SAVING")
    print("=" * 60)

    cleaned_dir = os.path.abspath(config.get('file_paths', 'cleaned_pcd_location'))
    report_dir = os.path.abspath(config.get('file_paths', 'report_save_location'))
    os.makedirs(cleaned_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_name = Path(input_filepath).stem

    cleaned_path = None
    if len(categories['car_body']) > 0:
        cleaned_pcd = pcd.select_by_index(categories['car_body'])
        cleaned_filename = f"{base_name}_FULL_CAR_{timestamp}.pcd"
        cleaned_path = os.path.join(cleaned_dir, cleaned_filename)
        o3d.io.write_point_cloud(cleaned_path, cleaned_pcd)
        print(f"\nSaved: {cleaned_path}")
        print(f"   Points: {len(categories['car_body']):,} (FULL CAR)")

    report_filename = f"{base_name}_report_{timestamp}.txt"
    report_path = os.path.join(report_dir, report_filename)
    with open(report_path, 'w') as f:
        f.write(report_text)
    print(f" Report: {report_path}")

    return cleaned_path, report_path


def main():
    starting = time.time()
    input_file = "./output/cleaned_pcd/Amarok met schuim VGA.pcd"

    pcd, points = load_point_cloud(input_file)

    o3d.visualization.draw_geometries([pcd], window_name="Original")

    categories = categorize_points(pcd, points)
    features, aabb = detect_car_features(pcd, categories['car_body'])

    curtain_z, wheel_info = detect_wheel_curtain_height(pcd, categories['car_body'], features)

    dimensions, _ = measure_car_dimensions(pcd, categories['car_body'])
    visualize_categorized_data(pcd, categories, features)
    report = generate_report(input_file, categories, features, points, dimensions, curtain_z, wheel_info)
    cleaned_path, report_path = save_files(pcd, categories, report, input_file)

    print("\n" + "=" * 70)
    print(" COMPLETE - FULL CAR PRESERVED (wheels & undercarriage kept)")
    print("=" * 70)
    if cleaned_path:
        print(f" Output: {cleaned_path}")
    print("=" * 70)

    print(str(time.time() - starting) + " seconds elapsed.")

if __name__ == "__main__":
    main()
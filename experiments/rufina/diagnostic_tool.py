"""
PCD Exploration and Diagnostic Tool
====================================
This script analyzes raw point cloud data and provides visual feedback about:
- What parts of the car are detected
- What constitutes "noise" vs "valid data"
- Data quality metrics for customer review

Before running the full conversion pipeline, this helps customers understand
what the system sees and what will be filtered.
"""

import open3d as o3d
import numpy as np
from datetime import datetime
from config_loader import load_config

config = load_config('config.yaml')


# ============================================
# LOAD POINT CLOUD
# ============================================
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
    print(
        f"   X: {points[:, 0].min():.3f} to {points[:, 0].max():.3f} m (range: {points[:, 0].max() - points[:, 0].min():.3f} m)")
    print(
        f"   Y: {points[:, 1].min():.3f} to {points[:, 1].max():.3f} m (range: {points[:, 1].max() - points[:, 1].min():.3f} m)")
    print(
        f"   Z: {points[:, 2].min():.3f} to {points[:, 2].max():.3f} m (range: {points[:, 2].max() - points[:, 2].min():.3f} m)")

    return pcd, points


# ============================================
# CATEGORIZE POINT CLOUD DATA
# ============================================
def categorize_points(pcd, points):
    """
    Categorize all points into:
    - Floor (ground plane)
    - Ceiling (roof of scanning area)
    - Side walls
    - Car body (valid data)
    - Noise (statistical outliers)
    - Unknown/Ambiguous
    """
    print("\n" + "=" * 60)
    print("CATEGORIZING POINT CLOUD DATA")
    print("=" * 60)

    categories = {
        'floor': [],
        'ceiling': [],
        'side_walls': [],
        'car_body': [],
        'statistical_noise': [],
        'isolated_points': [],
        'below_curtain': [],
    }

    # Get configuration values
    voxel_size = config.get('data_quality', 'voxel_size')
    curtain_height = config.get('physical_constraints', 'curtain_height')
    outlier_neighbors = config.get('noise_detection', 'outlier_neighbors')
    outlier_std_ratio = config.get('noise_detection', 'outlier_std_ratio')
    cluster_epsilon = config.get('noise_detection', 'cluster_epsilon')
    cluster_min_points = config.get('noise_detection', 'cluster_min_points')

    # Downsample for plane detection
    pcd_ds = pcd.voxel_down_sample(voxel_size=voxel_size)
    pcd_ds.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=50)
    )

    z_values = points[:, 2]

    # ------------------------
    # 1. DETECT FLOOR & CEILING
    # ------------------------
    print("\n Detecting horizontal planes (floor/ceiling)...")

    remaining = pcd_ds
    horizontal_planes = []

    for i in range(5):
        plane_model, inliers = remaining.segment_plane(
            distance_threshold=0.03,
            ransac_n=3,
            num_iterations=5000
        )

        if len(inliers) < 0.05 * len(pcd_ds.points):
            break

        a, b, c, d = plane_model
        normal = np.array([a, b, c])

        if abs(normal[2]) > 0.9:  # Horizontal plane
            plane_pts = np.asarray(remaining.select_by_index(inliers).points)
            z_mean = np.mean(plane_pts[:, 2])
            points_below_ratio = np.sum(z_values < z_mean) / len(z_values)

            horizontal_planes.append({
                'z': z_mean,
                'normal_z': normal[2],
                'points_below_ratio': points_below_ratio,
                'num_points': len(inliers)
            })

            print(
                f"   Plane at z={z_mean:.3f}m, {points_below_ratio * 100:.1f}% points below, normal_z={normal[2]:.3f}")

        remaining = remaining.select_by_index(inliers, invert=True)

    # Identify floor (upward normal, <10% points below)
    floor_z = None
    upward_planes = [p for p in horizontal_planes if p['normal_z'] > 0]
    floor_candidates = [p for p in upward_planes if p['points_below_ratio'] < 0.10]
    if floor_candidates:
        floor_z = min(floor_candidates, key=lambda p: p['z'])['z']
        print(f"✓ Floor identified at z={floor_z:.3f}m")

    # Identify ceiling (downward normal, >90% points below)
    ceiling_z = None
    downward_planes = [p for p in horizontal_planes if p['normal_z'] < 0]
    ceiling_candidates = [p for p in downward_planes if p['points_below_ratio'] > 0.90]
    if ceiling_candidates:
        ceiling_z = max(ceiling_candidates, key=lambda p: p['z'])['z']
        print(f"✓ Ceiling identified at z={ceiling_z:.3f}m")

    # ------------------------
    # 2. CATEGORIZE EACH POINT
    # ------------------------
    print("\nCategorizing individual points...")

    # Compute dynamic side-wall margins based on scan extent
    # Use a larger fraction so room walls far from the car are caught
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()
    x_range = x_max - x_min
    y_range = y_max - y_min

    # Anything within 5% of the scan boundary on X or Y is a wall/background
    x_margin = x_range * 0.05  # ~45cm for a 9m-long scan
    y_margin = y_range * 0.05  # ~26cm for a 5.2m-wide scan

    print(f"   Side wall margins: X ±{x_margin:.2f}m, Y ±{y_margin:.2f}m from scan edges")

    for i, pt in enumerate(points):
        x, y, z = pt

        # Floor - check FIRST (within 10cm of detected floor plane)
        if floor_z is not None and abs(z - floor_z) < 0.10:
            categories['floor'].append(i)

        # Ceiling - check SECOND (within 10cm of detected ceiling plane)
        elif ceiling_z is not None and abs(z - ceiling_z) < 0.10:
            categories['ceiling'].append(i)

        # Below curtain height (but NOT floor itself)
        elif floor_z is not None and z < floor_z + curtain_height:
            categories['below_curtain'].append(i)

        # Side walls - dynamic margin catches background/room walls
        elif (x < x_min + x_margin or x > x_max - x_margin or
              y < y_min + y_margin or y > y_max - y_margin):
            categories['side_walls'].append(i)

        # Potential car body
        else:
            categories['car_body'].append(i)

    # ------------------------
    # 3. DETECT STATISTICAL OUTLIERS (noise in "car body")
    # ------------------------
    if len(categories['car_body']) > 0:
        print("\nDetecting statistical outliers in car region...")
        car_pcd = pcd.select_by_index(categories['car_body'])

        _, inliers = car_pcd.remove_statistical_outlier(
            nb_neighbors=outlier_neighbors,
            std_ratio=outlier_std_ratio
        )

        inlier_set = set(inliers)
        for idx, car_idx in enumerate(categories['car_body']):
            if idx not in inlier_set:
                categories['statistical_noise'].append(car_idx)

        # Remove noise from car_body
        categories['car_body'] = [categories['car_body'][i] for i in inliers]

    # ------------------------
    # 4. DETECT ISOLATED CLUSTERS
    # ------------------------
    if len(categories['car_body']) > 0:
        print("\nDetecting isolated point clusters...")
        car_pcd = pcd.select_by_index(categories['car_body'])
        labels = np.array(car_pcd.cluster_dbscan(
            eps=cluster_epsilon,
            min_points=cluster_min_points
        ))

        if labels.size > 0 and np.any(labels >= 0):
            largest_label = np.argmax(np.bincount(labels[labels >= 0]))

            for idx, label in enumerate(labels):
                if label != largest_label and label >= 0:
                    categories['isolated_points'].append(categories['car_body'][idx])


            # Keep only main cluster in car_body
            categories['car_body'] = [categories['car_body'][i] for i, l in enumerate(labels) if l == largest_label]

    # ------------------------
    # 5. PRINT SUMMARY
    # ------------------------
    print("\n" + "=" * 60)
    print("CATEGORIZATION SUMMARY")
    print("=" * 60)

    total = len(points)

    print(f"\nVALID CAR DATA:")
    print(f"   Car body: {len(categories['car_body']):,} points ({len(categories['car_body']) / total * 100:.1f}%)")

    print(f"\nNOISE (will be removed):")
    print(f"   Floor: {len(categories['floor']):,} points ({len(categories['floor']) / total * 100:.1f}%)")
    print(f"   Ceiling: {len(categories['ceiling']):,} points ({len(categories['ceiling']) / total * 100:.1f}%)")
    print(
        f"   Side walls: {len(categories['side_walls']):,} points ({len(categories['side_walls']) / total * 100:.1f}%)")
    print(
        f"   Below curtain: {len(categories['below_curtain']):,} points ({len(categories['below_curtain']) / total * 100:.1f}%)")
    print(
        f"   Statistical outliers: {len(categories['statistical_noise']):,} points ({len(categories['statistical_noise']) / total * 100:.1f}%)")
    print(
        f"   Isolated clusters: {len(categories['isolated_points']):,} points ({len(categories['isolated_points']) / total * 100:.1f}%)")

    noise_total = (len(categories['floor']) + len(categories['ceiling']) +
                   len(categories['side_walls']) + len(categories['below_curtain']) +
                   len(categories['statistical_noise']) + len(categories['isolated_points']))

    print(f"\nTOTALS:")
    print(f"   Valid data: {len(categories['car_body']):,} ({len(categories['car_body']) / total * 100:.1f}%)")
    print(f"   Noise/invalid: {noise_total:,} ({noise_total / total * 100:.1f}%)")

    return categories


# ============================================
# DETECT CAR FEATURES
# ============================================
def detect_car_features(pcd, car_indices):
    """
    Attempt to identify important car features:
    - Mirrors
    - Wheels
    - Roof rack/mounting points
    - Bull bars
    - Tow bars
    """
    print("\n" + "=" * 60)
    print("DETECTING CRITICAL CAR FEATURES")
    print("=" * 60)

    if len(car_indices) == 0:
        print("⚠ No car body data available for feature detection")
        return {}, None

    car_pcd = pcd.select_by_index(car_indices)
    points = np.asarray(car_pcd.points)

    # Get car bounding box
    aabb = car_pcd.get_axis_aligned_bounding_box()
    extent = aabb.get_extent()
    center = aabb.get_center()

    features = {}

    # Heuristic feature detection based on position
    print("\nSearching for features based on typical locations...")

    # Wheels (low Z, at sides)
    wheel_mask = (
            (points[:, 2] < center[2] - extent[2] * 0.1) &  # Lower portion
            (abs(points[:, 1] - center[1]) > extent[1] * 0.3)  # At sides
    )
    features['wheels'] = np.where(wheel_mask)[0]
    print(f"   Wheels: {len(features['wheels'])} points detected")

    # Mirrors: small protrusions at the very outermost Y edges of the car,
    # at roughly door-handle height (not too low, not roof level)
    # Use top 8% of Y-extent on each side to isolate just the protruding mirror tip
    y_outer_threshold = extent[1] * 0.30  # only the outermost 8% of car width
    mirror_z_low = center[2] - extent[2] * 0.05  # roughly hood/door-handle height
    mirror_z_high = center[2] + extent[2] * 0.25  # below roof line

    mirror_mask = (
            (points[:, 2] > mirror_z_low) &
            (points[:, 2] < mirror_z_high) &
            (abs(points[:, 1] - center[1]) > y_outer_threshold)
    )
    features['mirrors'] = np.where(mirror_mask)[0]
    print(f"   Mirrors: {len(features['mirrors'])} points detected")

    # Roof features (high Z) - top 25% of car height
    roof_mask = points[:, 2] > center[2] + extent[2] * 0.3
    features['roof'] = np.where(roof_mask)[0]
    print(f"   Roof area: {len(features['roof'])} points detected")

    # Front/rear extremes (bull bar, tow bar candidates)
    # Use outer 15% of X-extent on each end
    front_mask = points[:, 0] > center[0] + extent[0] * 0.32
    rear_mask = points[:, 0] < center[0] - extent[0] * 0.41

    features['front_extreme'] = np.where(front_mask)[0]
    features['rear_extreme'] = np.where(rear_mask)[0]
    print(f"   Front extreme: {len(features['front_extreme'])} points (possible bull bar)")
    print(f"   Rear extreme: {len(features['rear_extreme'])} points (possible tow bar)")

    return features, aabb


# ============================================
# MEASURE CAR DIMENSIONS
# ============================================
def measure_car_dimensions(pcd, car_indices):
    """
    Measure the cleaned car dimensions
    """
    print("\n" + "=" * 60)
    print("CAR DIMENSIONS (CLEANED DATA)")
    print("=" * 60)

    if len(car_indices) == 0:
        print("⚠ No car body data available for measurement")
        return None, None

    # Get configuration values
    max_car_length = config.get('physical_constraints', 'max_car_length')
    max_car_width = config.get('physical_constraints', 'max_car_width')
    max_car_height = config.get('physical_constraints', 'max_car_height')

    car_pcd = pcd.select_by_index(car_indices)

    # Compute axis-aligned bounding box
    aabb = car_pcd.get_axis_aligned_bounding_box()

    # Get dimensions
    extent = aabb.get_extent()
    length = extent[0]  # car front-back (X)
    width = extent[1]  # car left-right (Y)
    height = extent[2]  # vertical (Z)

    print(f"\n Measured Dimensions:")
    print(f"   Length (X): {length:.3f} m ({length * 100:.1f} cm)")
    print(f"   Width (Y):  {width:.3f} m ({width * 100:.1f} cm)")
    print(f"   Height (Z): {height:.3f} m ({height * 100:.1f} cm)")

    print(f"\n⚖️  Validation Against Limits:")

    if length <= max_car_length:
        print(f"   ✓ Length OK ({length:.2f}m <= {max_car_length}m)")
    else:
        print(f"   ✗ Length EXCEEDS limit ({length:.2f}m > {max_car_length}m)")

    if width <= max_car_width:
        print(f"   ✓ Width OK ({width:.2f}m <= {max_car_width}m)")
    else:
        print(f"   ✗ Width EXCEEDS limit ({width:.2f}m > {max_car_width}m)")

    if height <= max_car_height:
        print(f"   ✓ Height OK ({height:.2f}m <= {max_car_height}m)")
    else:
        print(f"   ✗ Height EXCEEDS limit ({height:.2f}m > {max_car_height}m)")

    dimensions = {
        'length': length,
        'width': width,
        'height': height,
        'within_limits': (length <= max_car_length and
                          width <= max_car_width and
                          height <= max_car_height)
    }

    return dimensions, aabb


# ============================================
# VISUALIZE CATEGORIES
# ============================================
def visualize_categorized_data(pcd, categories, features):
    """
    Create color-coded visualization showing:
    - Green: Valid car body
    - Red: Floor
    - Blue: Ceiling
    - Yellow: Side walls
    - Magenta: Statistical noise
    - Purple: Isolated points
    - Orange: Below curtain
    """
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATION")
    print("=" * 60)

    points = np.asarray(pcd.points)
    colors = np.zeros((len(points), 3))

    # Default: gray
    colors[:] = [0.5, 0.5, 0.5]

    # Apply category colors
    if len(categories['car_body']) > 0:
        colors[categories['car_body']] = [0, 1, 0]  # Green
    if len(categories['floor']) > 0:
        colors[categories['floor']] = [1, 0, 0]  # Red
    if len(categories['ceiling']) > 0:
        colors[categories['ceiling']] = [0, 0, 1]  # Blue
    if len(categories['side_walls']) > 0:
        colors[categories['side_walls']] = [1, 1, 0]  # Yellow
    if len(categories['statistical_noise']) > 0:
        colors[categories['statistical_noise']] = [1, 0, 1]  # Magenta
    if len(categories['isolated_points']) > 0:
        colors[categories['isolated_points']] = [0, 0, 0]  # Black
    if len(categories['below_curtain']) > 0:
        colors[categories['below_curtain']] = [1, 0.5, 0]  # Orange

    pcd.colors = o3d.utility.Vector3dVector(colors)

    print("\n🎨 Color Legend:")
    print("   🟢 Green = Valid car body (will be kept)")
    print("   🔴 Red = Floor (will be removed)")
    print("   🔵 Blue = Ceiling (will be removed)")
    print("   🟡 Yellow = Side walls (will be removed)")
    print("   🟠 Orange = Below curtain (will be removed)")
    print("   🟣 Magenta = Statistical noise (will be removed)")
    print("   ⚫ Black = isolated clusters (will be removed)")

    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Data Quality Analysis - Color Coded"
    )

    if categories['car_body'] and features:
        print("\nCreating feature-highlighted view...")

        car_pcd = pcd.select_by_index(categories['car_body'])
        car_colors = np.array([[0.7, 0.7, 0.7]] * len(categories['car_body']))  # Gray base

        if 'wheels' in features and len(features['wheels']) > 0:
            car_colors[features['wheels']] = [0, 1, 0]  # Green wheels
        if 'mirrors' in features and len(features['mirrors']) > 0:
            car_colors[features['mirrors']] = [1, 0, 0]  # Red mirrors
        if 'roof' in features and len(features['roof']) > 0:
            car_colors[features['roof']] = [0, 0, 1]  # Blue roof
        if 'front_extreme' in features and len(features['front_extreme']) > 0:
            car_colors[features['front_extreme']] = [1, 1, 0]  # Yellow front
        if 'rear_extreme' in features and len(features['rear_extreme']) > 0:
            car_colors[features['rear_extreme']] = [1, 0, 1]  # Magenta rear

        car_pcd.colors = o3d.utility.Vector3dVector(car_colors)

        print("   🟢 Green = Wheels")
        print("   🔴 Red = Mirrors")
        print("   🔵 Blue = Roof area")
        print("   🟡 Yellow = Front extreme (bull bar)")
        print("   🟣 Magenta = Rear extreme (tow bar)")

        o3d.visualization.draw_geometries(
            [car_pcd],
            window_name="Car Features Highlighted"
        )


# ============================================
# GENERATE REPORT
# ============================================
def generate_report(filepath, categories, features, points, dimensions):
    """Generate a text report for the customer"""

    # Get configuration values
    max_car_length = config.get('physical_constraints', 'max_car_length')
    max_car_width = config.get('physical_constraints', 'max_car_width')
    max_car_height = config.get('physical_constraints', 'max_car_height')
    curtain_height = config.get('physical_constraints', 'curtain_height')
    min_points_remaining = config.get('data_quality', 'min_points_remaining')

    report = []
    report.append("=" * 70)
    report.append("POINT CLOUD DIAGNOSTIC REPORT")
    report.append("=" * 70)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Source file: {filepath}")
    report.append("")

    report.append("CONFIGURATION SETTINGS:")
    report.append(f"  Max car length: {max_car_length}m")
    report.append(f"  Max car width: {max_car_width}m")
    report.append(f"  Max car height: {max_car_height}m")
    report.append(f"  Curtain height: {curtain_height}m")
    report.append("")

    total = len(points)

    report.append("DATA QUALITY BREAKDOWN:")
    report.append(f"  Total points scanned: {total:,}")
    report.append(
        f"  Valid car data: {len(categories['car_body']):,} ({len(categories['car_body']) / total * 100:.1f}%)")
    report.append("")

    report.append("NOISE IDENTIFIED AND REMOVED:")
    report.append(f"  • Floor surface: {len(categories['floor']):,} points")
    report.append(f"  • Ceiling surface(detected as statistical outliers): {len(categories['ceiling']):,} points")
    report.append(f"  • Side walls: {len(categories['side_walls']):,} points")
    report.append(f"  • Below-curtain area: {len(categories['below_curtain']):,} points")
    report.append(f"  • Statistical outliers*: {len(categories['statistical_noise']):,} points")
    report.append(f"  • Isolated point clusters**: {len(categories['isolated_points']):,} points")
    report.append("")

    report.append("*Statistical outliers = Points that are significantly distant from their neighbors")
    report.append("**Isolated clusters = Small groups of points disconnected from the main car body")
    report.append("")

    report.append("CAR FEATURES DETECTED:")
    for feature_name, indices in features.items():
        report.append(f"  • {feature_name.replace('_', ' ').title()}: {len(indices)} points")
    report.append("")

    # Add dimensions to report
    if dimensions:
        report.append("MEASURED CAR DIMENSIONS (AFTER CLEANING):")
        report.append(f"  Length: {dimensions['length']:.3f}m ({dimensions['length'] * 100:.1f}cm)")
        report.append(f"  Width:  {dimensions['width']:.3f}m ({dimensions['width'] * 100:.1f}cm)")
        report.append(f"  Height: {dimensions['height']:.3f}m ({dimensions['height'] * 100:.1f}cm)")
        report.append("")

    report.append("VALIDATION CHECKS:")
    if len(categories['car_body']) >= min_points_remaining:
        report.append(
            f"  ✓ Sufficient points remaining ({len(categories['car_body']):,} >= {min_points_remaining:,})")
    else:
        report.append(
            f"  ✗ WARNING: Too few points remaining ({len(categories['car_body']):,} < {min_points_remaining:,})")

    if dimensions:
        if dimensions['within_limits']:
            report.append(f"  ✓ Car dimensions within configured limits")
        else:
            report.append(f"  ✗ WARNING: Car exceeds one or more dimensional limits")

    report.append("")
    report.append("=" * 70)

    report_text = "\n".join(report)
    print("\n" + report_text)

    return report_text


# ============================================
# SAVE FILES
# ============================================
def save_files(pcd, categories, report_text, input_filepath):
    """Save cleaned point cloud and diagnostic report"""
    import os
    from pathlib import Path

    print("\n" + "=" * 60)
    print("SAVING FILES")
    print("=" * 60)

    # Get configuration values
    cleaned_dir = os.path.abspath(config.get('file_paths', 'cleaned_pcd_location'))
    report_dir = os.path.abspath(config.get('file_paths', 'report_save_location'))

    # Create output directories if they don't exist
    os.makedirs(cleaned_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    print(f"\n Output directories:")
    print(f"   Cleaned PCD: {cleaned_dir}")
    print(f"   Reports: {report_dir}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_name = Path(input_filepath).stem

    cleaned_path = None
    if len(categories['car_body']) > 0:
        cleaned_pcd = pcd.select_by_index(categories['car_body'])
        cleaned_filename = f"{base_name}_cleaned_{timestamp}.pcd"
        cleaned_path = os.path.join(cleaned_dir, cleaned_filename)

        o3d.io.write_point_cloud(cleaned_path, cleaned_pcd)

        print(f"\n Cleaned point cloud saved:")
        print(f"   {cleaned_path}")
        print(f"   Points: {len(categories['car_body']):,}")
        total_points = len(np.asarray(pcd.points))
        print(f"   Reduction: {(1 - len(categories['car_body']) / total_points) * 100:.1f}% removed")
    else:
        print("\n⚠ No car body points to save!")

    # Save diagnostic report
    report_filename = f"{base_name}_diagnostic_{timestamp}.txt"
    report_path = os.path.join(report_dir, report_filename)

    with open(report_path, 'w') as f:
        f.write(report_text)
    print(f"\n Diagnostic report saved:")
    print(f"   {report_path}")

    return cleaned_path, report_path


# ============================================
# MAIN EXECUTION
# ============================================
def main():
    input_file = "Example machine folder/1 .pcd Raw - fused/GEFUSEERD_2026-02-21_16-20-19-new.pcd"

    pcd, points = load_point_cloud(input_file)

    print("\nDisplaying original point cloud...")
    o3d.visualization.draw_geometries([pcd], window_name="Original Raw Data")

    categories = categorize_points(pcd, points)

    features, aabb = detect_car_features(pcd, categories['car_body'])

    dimensions, _ = measure_car_dimensions(pcd, categories['car_body'])

    visualize_categorized_data(pcd, categories, features)

    report = generate_report(input_file, categories, features, points, dimensions)

    cleaned_path, report_path = save_files(pcd, categories, report, input_file)

    print("\n" + "=" * 70)
    print("DIAGNOSTIC ANALYSIS COMPLETE!")
    print("=" * 70)

    if cleaned_path:
        print(f"\n Cleaned point cloud ready:")
        print(f"   {cleaned_path}")
        print(f"\n Diagnostic report:")
        print(f"   {report_path}")
        print(f"\n Next steps:")
        print(f"   1. Review the cleaned .pcd file in your viewer")
        print(f"   2. Read the diagnostic report for quality assessment")
        print(f"   3. If satisfied, proceed to STL mesh generation")
        print(f"   4. If not satisfied, adjust config.yaml and re-run")
    else:
        print(f"\n WARNING: No valid car data was extracted!")
        print(f"   Check the diagnostic report for details:")
        print(f"   {report_path}")
        print(f"\n Troubleshooting:")
        print(f"   - Review config.yaml settings")
        print(f"   - Check if scan captured the car properly")
        print(f"   - Try adjusting noise filtering parameters")

    print("=" * 70)


if __name__ == "__main__":
    main()
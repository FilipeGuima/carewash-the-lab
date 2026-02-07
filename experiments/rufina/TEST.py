import open3d as o3d
import numpy as np

# -------------------------------
# ---- Load PCD file -------------
# -------------------------------
pcd = o3d.io.read_point_cloud(
    "../rufina/Example machine folder/1 .pcd Raw - fused/GEFUSEERD_2026-01-31_13-02-03 - windscreen wiper.pcd"
)

print("Original points:", len(pcd.points))
o3d.visualization.draw_geometries([pcd], window_name="Original Point Cloud")

# -------------------------------
# ---- ROBUST FLOOR DETECTION ---
# -------------------------------

pcd_ds = pcd.voxel_down_sample(voxel_size=0.04)
pcd_ds.estimate_normals(
    o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=50)
)

points_full = np.asarray(pcd.points)

# Analyze Z distribution to understand the scene
z_values = points_full[:, 2]
z_min, z_max = np.min(z_values), np.max(z_values)
z_range = z_max - z_min

print(f"Z-axis range: {z_min:.3f} to {z_max:.3f} (range: {z_range:.3f}m)")

# Create histogram to find dense regions
hist, bin_edges = np.histogram(z_values, bins=50)
dense_regions = []
for i in range(len(hist)):
    if hist[i] > len(points_full) * 0.02:  # Dense region has >2% of points
        z_center = (bin_edges[i] + bin_edges[i + 1]) / 2
        dense_regions.append(z_center)

print(f"Dense Z regions: {[f'{z:.3f}' for z in dense_regions]}")

remaining = pcd_ds
best_floor = None
best_floor_z = None

min_plane_ratio = 0.05  # 5% of points must belong to floor

# Find horizontal planes (both floor and ceiling)
horizontal_planes = []

for i in range(5):  # Try to find multiple horizontal planes
    plane_model, inliers = remaining.segment_plane(
        distance_threshold=0.03,
        ransac_n=3,
        num_iterations=5000
    )

    if len(inliers) < min_plane_ratio * len(pcd_ds.points):
        break

    a, b, c, d = plane_model
    normal = np.array([a, b, c])

    # Check if plane is horizontal (normal points up or down)
    if abs(normal[2]) > 0.9:
        plane_pts = np.asarray(remaining.select_by_index(inliers).points)
        z_mean = np.mean(plane_pts[:, 2])

        # Calculate what percentage of total points are BELOW this plane
        points_below_ratio = np.sum(z_values < z_mean) / len(z_values)

        horizontal_planes.append({
            'model': plane_model,
            'z': z_mean,
            'num_points': len(inliers),
            'normal_z': normal[2],
            'points_below_ratio': points_below_ratio
        })

        print(f"Found horizontal plane at z={z_mean:.3f}, normal_z={normal[2]:.3f}, "
              f"points={len(inliers)}, {points_below_ratio * 100:.1f}% points below")

    remaining = remaining.select_by_index(inliers, invert=True)

# Select floor: horizontal plane with upward normal that has 0-5% of points below it
if horizontal_planes:
    # Filter for upward-pointing normals
    upward_planes = [p for p in horizontal_planes if p['normal_z'] > 0]

    if upward_planes:
        # Floor should have very few points below it (0-10%)
        floor_candidates = [p for p in upward_planes if p['points_below_ratio'] < 0.10]

        if floor_candidates:
            # Among valid candidates, pick the lowest one
            best_floor = min(floor_candidates, key=lambda p: p['z'])
            best_floor_z = best_floor['z']
            print(f"✓ Floor selected at z={best_floor_z:.3f} "
                  f"({best_floor['points_below_ratio'] * 100:.1f}% points below)")
        else:
            print(" No valid floor candidate (all planes have >10% points below)")
    else:
        print("No upward-pointing horizontal plane found")

# -------------------------------
# ---- FLOOR & CEILING REMOVAL ---
# -------------------------------

if best_floor is not None:
    # Remove floor (everything below floor + margin)
    floor_threshold = best_floor_z + 0.05

    # Also remove ceiling if detected (find highest horizontal plane)
    downward_planes = [p for p in horizontal_planes if p['normal_z'] < 0]
    ceiling_threshold = None

    if downward_planes:
        # Ceiling should have very few points above it
        ceiling_candidates = [p for p in downward_planes if p['points_below_ratio'] > 0.90]
        if ceiling_candidates:
            best_ceiling = max(ceiling_candidates, key=lambda p: p['z'])
            ceiling_threshold = best_ceiling['z'] - 0.05
            print(f"✓ Ceiling detected at z={best_ceiling['z']:.3f}")

    #make sure we're not removing too much
    if ceiling_threshold is not None:
        mask = (points_full[:, 2] > floor_threshold) & (points_full[:, 2] < ceiling_threshold)
    else:
        mask = points_full[:, 2] > floor_threshold

    retained_ratio = np.sum(mask) / len(points_full)

    if retained_ratio < 0.10:  # If we're removing >90% of points, something is wrong
        print(f"WARNING: Floor/ceiling removal would keep only {retained_ratio * 100:.1f}% of points")
        print("Skipping floor/ceiling removal - thresholds seem incorrect")
        pcd_no_floor = pcd
    else:
        if ceiling_threshold is not None:
            print(f"Removing floor (below {floor_threshold:.3f}) and ceiling (above {ceiling_threshold:.3f})")
        else:
            print(f"Removing floor (below {floor_threshold:.3f})")

        pcd_no_floor = pcd.select_by_index(np.where(mask)[0])
        print(f"Points after floor/ceiling removal: {len(pcd_no_floor.points)} ({retained_ratio * 100:.1f}% retained)")

else:
    print("No floor detected — skipping floor removal")
    pcd_no_floor = pcd

# -------------------------------
# ---- NOISE REMOVAL -------------
# -------------------------------
clean_pcd, _ = pcd_no_floor.remove_statistical_outlier(
    nb_neighbors=20,
    std_ratio=2.0
)

clean_pcd, _ = clean_pcd.remove_radius_outlier(
    nb_points=15,
    radius=0.05
)

print("Points after noise removal:", len(clean_pcd.points))

# -------------------------------
# ---- CLUSTERING (MAIN OBJECT) --
# -------------------------------
labels = np.array(clean_pcd.cluster_dbscan(eps=0.1, min_points=50))

if labels.size > 0 and np.any(labels >= 0):
    largest_label = np.argmax(np.bincount(labels[labels >= 0]))
    mask = labels == largest_label

    cluster_points = np.asarray(clean_pcd.points)[mask]
    cluster_pcd = o3d.geometry.PointCloud()
    cluster_pcd.points = o3d.utility.Vector3dVector(cluster_points)

    print("Points after keeping main cluster:", len(cluster_pcd.points))
else:
    cluster_pcd = clean_pcd
    print("No clustering applied")

o3d.visualization.draw_geometries([cluster_pcd], window_name="Main Car Cluster")

# -------------------------------
# ---- SAVE CLEANED CLOUD --------
# -------------------------------
save_path = "../rufina/GEFUSEERD_cleaned.pcd"
o3d.io.write_point_cloud(save_path, cluster_pcd)
print(f"✓ Saved cleaned cloud as {save_path}")

# -------------------------------
# ---- HIGHLIGHT CAR PARTS -------
# -------------------------------
points = np.asarray(cluster_pcd.points)

car_parts = {
    "windshield": {'x': [0.5, 1.5], 'y': [-0.8, 0.8], 'z': [1.0, 1.4]},
    "left_wheel": {'x': [0.3, 0.7], 'y': [0.9, 1.3], 'z': [0.2, 0.5]},
    "right_wheel": {'x': [0.3, 0.7], 'y': [-1.3, -0.9], 'z': [0.2, 0.5]},
    "mirrors": {'x': [1.0, 1.2], 'y': [-0.9, 0.9], 'z': [1.0, 1.2]},
}

highlight_pcds = []

for part, b in car_parts.items():
    mask = (
            (points[:, 0] >= b['x'][0]) & (points[:, 0] <= b['x'][1]) &
            (points[:, 1] >= b['y'][0]) & (points[:, 1] <= b['y'][1]) &
            (points[:, 2] >= b['z'][0]) & (points[:, 2] <= b['z'][1])
    )

    part_points = points[mask]
    if len(part_points) == 0:
        continue

    pcd_part = o3d.geometry.PointCloud()
    pcd_part.points = o3d.utility.Vector3dVector(part_points)

    if part == "windshield":
        pcd_part.paint_uniform_color([1, 0, 0])
    elif "wheel" in part:
        pcd_part.paint_uniform_color([0, 1, 0])
    elif part == "mirrors":
        pcd_part.paint_uniform_color([0, 0, 1])

    highlight_pcds.append(pcd_part)

# -------------------------------
# ---- FINAL VISUALIZATION -------
# -------------------------------
o3d.visualization.draw_geometries(
    [cluster_pcd, *highlight_pcds],
    window_name="Cleaned + Highlighted Car Parts"
)
import open3d as o3d
import numpy as np


def paint_points_by_y_coordinate(pcd, x_value, y_value, z_value, tolerance=0.05):

    red = [1, 0, 0]
    green = [0, 1, 0]
    blue = [0, 0, 1]
    """
    Paint points at specific Y coordinate RED (or your color)
    """
    points = np.asarray(pcd.points)

    # Find points where Y is close to target (within tolerance)
    maskx = np.abs(points[:, 0] - x_value) < tolerance
    masky = np.abs(points[:, 1] - y_value) < tolerance
    maskz = np.abs(points[:, 2] - z_value) < tolerance

    # Create new point cloud with ONLY those points
    selectedx_pcd = pcd.select_by_index(np.where(maskx)[0])
    selectedx_pcd.paint_uniform_color(red)  # Paint them your color
    # Create new point cloud with ONLY those points
    selectedy_pcd = pcd.select_by_index(np.where(masky)[0])
    selectedy_pcd.paint_uniform_color(green)  # Paint them your color
    # Create new point cloud with ONLY those points
    selectedz_pcd = pcd.select_by_index(np.where(maskz)[0])
    selectedz_pcd.paint_uniform_color(blue)  # Paint them your color

    print(f"Painted {np.sum(maskx)} points at x={x_value} ±{tolerance}")
    print(f"Painted {np.sum(masky)} points at y={y_value} ±{tolerance}")
    print(f"Painted {np.sum(maskz)} points at z={z_value} ±{tolerance}")

    selected_pcd = o3d.geometry.PointCloud()
    selected_pcd += selectedx_pcd
    selected_pcd += selectedy_pcd
    selected_pcd += selectedz_pcd

    return selected_pcd



pcd_path = "output/cleaned_pcd/Amarok met schuim VGA_cleaned_20260211_175351.pcd"

pcd = o3d.io.read_point_cloud(pcd_path)

# USAGE:
side_points = paint_points_by_y_coordinate(pcd, x_value=2, y_value=2, z_value=2, tolerance=0.5)

# Show original + painted points
pcd.paint_uniform_color([0.7, 0.7, 0.7])  # Gray original
o3d.visualization.draw_geometries([side_points], window_name="Coordinate Selection")

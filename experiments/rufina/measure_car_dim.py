import open3d as o3d
import numpy as np

pcd = o3d.io.read_point_cloud("../rufina/GEFUSEERD_cleaned.pcd")

aabb = pcd.get_axis_aligned_bounding_box()

# Dimensions
extent = aabb.get_extent()
length = extent[0]
width = extent[1]
height = extent[2]

print(f"Car Length: {length:.2f} m")
print(f"Car Width: {width:.2f} m")
print(f"Car Height: {height:.2f} m")

aabb.color = (1, 0, 0)
o3d.visualization.draw_geometries([pcd, aabb], window_name="Car with Bounding Box")

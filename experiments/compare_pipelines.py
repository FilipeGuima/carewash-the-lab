"""compare_pipelines.py -- Side-by-side comparison of Lucas vs Filipe v9.4-mirrors.

Runs both pipelines on all PCD files, captures 6-view screenshots of:
  - Original point cloud
  - Option 1: Lucas's combined.py
  - Option 2: Filipe's pipeline_v9_4_mirrors_detailed.py

Outputs a single HTML file for visual comparison.

Usage (from repo root):
    .venv/Scripts/python.exe experiments/compare_pipelines.py
"""

from __future__ import annotations

import base64
import math
import os
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import open3d as o3d

# Max time (seconds) for a single pipeline run on one car
CAR_TIMEOUT = 180  # 3 minutes

# ── Path setup ──────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

# Working dir for Filipe's pipeline (it uses os.chdir internally)
FILIPE_DIR = os.path.join(_HERE, "filipe")
LUCAS_DIR = os.path.join(_HERE, "lucas")
PCD_DIR = os.path.join(FILIPE_DIR, "pcd-raw")
OUT_DIR = os.path.join(_HERE, "comparison_output")

# ── Screenshot capture ──────────────────────────────────────────────────────

# View definitions: (name, rotation_xyz_radians)
# All rotations calibrated for Z-up coordinate system (mesh output standard).
# Raw PCD (Y-up) gets pre-transformed to Z-up before capture.
# Camera looks from -Y toward +Y, Z up.
VIEWS = [
    ("Left Side",       [-np.pi / 2, 0, np.pi]),           # side profile showing mirrors
    ("Right Side",      [-np.pi / 2, 0, 0]),               # opposite side profile
    ("Front",           [-np.pi / 4, 0, -np.pi / 2]),      # front end, slightly elevated
    ("Rear-Left 3/4",   [-np.pi / 4, 0, 3 * np.pi / 4]),   # behind car, slightly left
    ("Rear-Right 3/4",  [-np.pi / 4, 0, -np.pi / 4]),      # behind car, slightly right
    ("Front-Left 3/4",  [-np.pi / 4, 0, -3 * np.pi / 4]),  # front, slightly left
    ("Front-Right 3/4", [-np.pi / 4, 0, np.pi / 4]),       # front, slightly right
]


def _capture_geometry_views(
    geometry,
    label: str,
    out_dir: str,
    width: int = 800,
    height: int = 600,
    is_mesh: bool = True,
) -> dict[str, str]:
    """Capture screenshots by rotating geometry and using the default camera.

    Uses a SINGLE Visualizer for all views (creating/destroying multiple
    Visualizers corrupts OpenGL state on Windows hidden Visualizer).
    Returns dict of view_name -> image_path.
    """
    os.makedirs(out_dir, exist_ok=True)
    results = {}

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=width, height=height)
    opt = vis.get_render_option()
    opt.background_color = np.array([0.15, 0.15, 0.15])
    if is_mesh:
        opt.mesh_show_back_face = True
    else:
        opt.point_size = 1.5

    prev_geom = None

    for view_name, rotation_xyz in VIEWS:
        # Make a fresh copy for each view
        if is_mesh:
            geom = o3d.geometry.TriangleMesh(geometry)
            if not geom.has_vertex_colors():
                geom.paint_uniform_color([0.7, 0.7, 0.8])
        else:
            geom = o3d.geometry.PointCloud(geometry)
            # Color by height (Z) for depth perception
            pts = np.asarray(geom.points)
            z = pts[:, 2]
            z_min, z_max = z.min(), z.max()
            t = (z - z_min) / max(z_max - z_min, 1e-6)  # 0..1
            # Turbo-like colormap: blue(low) → cyan → green → yellow → red(high)
            colors = np.zeros((len(t), 3))
            colors[:, 0] = np.clip(4 * t - 1.5, 0, 1)           # R
            colors[:, 1] = np.clip(np.minimum(4 * t, -4 * t + 4), 0, 1)  # G
            colors[:, 2] = np.clip(1.5 - 4 * t, 0, 1)           # B
            geom.colors = o3d.utility.Vector3dVector(colors)

        # Center at origin, then rotate
        center = geom.get_center()
        geom.translate(-center)
        R = o3d.geometry.get_rotation_matrix_from_xyz(rotation_xyz)
        geom.rotate(R, center=[0, 0, 0])

        # Recompute normals after rotation
        if is_mesh:
            geom.compute_vertex_normals()

        # Swap geometry in the single Visualizer
        if prev_geom is not None:
            vis.remove_geometry(prev_geom, reset_bounding_box=True)
        vis.add_geometry(geom, reset_bounding_box=True)
        prev_geom = geom

        vis.poll_events()
        vis.update_renderer()

        safe_label = label.replace(" ", "_").replace("/", "_")
        safe_view = view_name.replace(" ", "_").replace("/", "_")
        img_path = os.path.join(out_dir, f"{safe_label}_{safe_view}.png")
        vis.capture_screen_image(img_path)

        results[view_name] = img_path

    vis.destroy_window()
    return results


# ── Lucas's pipeline (adapted) ──────────────────────────────────────────────

def run_lucas_pipeline(pcd_path: str, car_name: str) -> o3d.geometry.TriangleMesh | None:
    """Run Lucas's full combined.py pipeline (clean + mesh) on a raw car PCD."""
    original_cwd = os.getcwd()

    try:
        sys.path.insert(0, LUCAS_DIR)
        os.chdir(LUCAS_DIR)

        os.makedirs("./output/stl_files/", exist_ok=True)
        os.makedirs("./output/cleaned_pcd/", exist_ok=True)

        import importlib
        if 'config_loader' in sys.modules:
            del sys.modules['config_loader']
        if 'combined' in sys.modules:
            del sys.modules['combined']

        import config_loader
        importlib.reload(config_loader)
        import combined
        importlib.reload(combined)

        config = config_loader.load_config(os.path.join(LUCAS_DIR, 'config.yaml'))

        print(f"\n{'='*60}")
        print(f"  LUCAS PIPELINE: {car_name}")
        print(f"{'='*60}")

        start = time.time()

        # Load point cloud
        pcd = o3d.io.read_point_cloud(pcd_path)
        points = np.asarray(pcd.points)

        # Clean (Lucas's own cleaning)
        car = combined.categorize_points(pcd, points)
        if len(car) == 0:
            print(f"  No car points detected for {car_name}")
            return None

        curtain_z = combined.detect_wheel_curtain_height(pcd, car)
        cleaned_pcd = pcd.select_by_index(car)

        # Add curtain
        cleaned_pcd = combined.add_curtain_below_car(
            cleaned_pcd,
            slice_z=curtain_z,
            slice_thickness=config.get('curtain', 'detection_height'),
            bottom_z=0.0,
            n_layers=config.get('curtain', 'layers'),
        )

        # Remove interior
        cleaned_pcd = combined.remove_interior_points(cleaned_pcd)

        # Add normals
        cleaned_pcd = combined.add_normals(
            cleaned_pcd,
            radius=config.get('advanced', 'normal_radius'),
            max_nn=config.get('advanced', 'normal_max_neighbors'),
        )

        # Voxel downsample
        voxel_size = config.get('data_quality', 'voxel_size')
        if voxel_size > 0:
            cleaned_pcd = cleaned_pcd.voxel_down_sample(voxel_size=voxel_size)

        # Poisson mesh
        mesh, densities = combined.generate_poisson_mesh(
            cleaned_pcd,
            depth=config.get('mesh_generation', 'poisson_depth'),
        )

        # Fill holes
        mesh = combined.fill_holes(
            mesh,
            hole_size=config.get('mesh_generation', 'fill_holes_diameter'),
        )

        # Smooth
        mesh = combined.smoothen_mesh(
            mesh,
            smoothing_factor=config.get('mesh_generation', 'mesh_smoothing_iterations'),
        )

        # Slice at z=0
        mesh = combined.slice_mesh_at_z(mesh, z_cut=0.0)

        elapsed = time.time() - start
        print(f"  Lucas pipeline done in {elapsed:.1f}s")
        print(f"  Vertices: {len(mesh.vertices)}, Triangles: {len(mesh.triangles)}")

        return mesh

    except Exception as e:
        print(f"  ERROR in Lucas pipeline for {car_name}: {e}")
        traceback.print_exc()
        return None
    finally:
        os.chdir(original_cwd)
        if LUCAS_DIR in sys.path:
            sys.path.remove(LUCAS_DIR)


# ── Filipe's pipeline (adapted) ─────────────────────────────────────────────

def run_filipe_pipeline(pcd_path: str, car_name: str) -> o3d.geometry.TriangleMesh | None:
    """Run Filipe's v9.4-mirrors pipeline on a single car."""
    original_cwd = os.getcwd()

    try:
        os.chdir(FILIPE_DIR)
        sys.path.insert(0, FILIPE_DIR)

        import importlib

        # Reload all modules to avoid stale state
        for mod_name in list(sys.modules.keys()):
            if 'pipeline_v9' in mod_name:
                del sys.modules[mod_name]

        from pipeline_v9_4_mirrors_detailed import process_single_car, CONFIG

        print(f"\n{'='*60}")
        print(f"  FILIPE V9.4 MIRRORS PIPELINE: {car_name}")
        print(f"{'='*60}")

        start = time.time()

        # Use the config but override PCD_DIR to absolute path
        cfg = dict(CONFIG)
        cfg["PCD_DIR"] = PCD_DIR
        cfg["PICK"] = []

        mesh = process_single_car(cfg, pcd_path, car_name)

        elapsed = time.time() - start
        print(f"  Filipe pipeline done in {elapsed:.1f}s")
        print(f"  Vertices: {len(mesh.vertices)}, Triangles: {len(mesh.triangles)}")

        return mesh

    except Exception as e:
        print(f"  ERROR in Filipe pipeline for {car_name}: {e}")
        traceback.print_exc()
        return None
    finally:
        os.chdir(original_cwd)


# ── HTML generation ─────────────────────────────────────────────────────────

def _img_to_base64(path: str) -> str:
    """Convert image to base64 data URI."""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{data}"


def generate_html(car_results: list[dict], output_path: str):
    """Generate comparison HTML.

    car_results: list of dicts with keys:
        car_name, original_views, option1_views, option2_views
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    view_names = [v[0] for v in VIEWS]

    html_parts = [f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Pipeline Comparison - {timestamp}</title>
<style>
    body {{
        font-family: 'Segoe UI', Arial, sans-serif;
        background: #1a1a2e;
        color: #e0e0e0;
        margin: 0;
        padding: 20px;
    }}
    h1 {{
        text-align: center;
        color: #00d4ff;
        margin-bottom: 5px;
    }}
    .subtitle {{
        text-align: center;
        color: #888;
        margin-bottom: 30px;
    }}
    .car-section {{
        background: #16213e;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 40px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }}
    .car-title {{
        font-size: 1.4em;
        color: #00d4ff;
        border-bottom: 2px solid #0f3460;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }}
    .view-row {{
        display: flex;
        gap: 10px;
        margin-bottom: 15px;
        align-items: flex-start;
    }}
    .view-label {{
        width: 80px;
        min-width: 80px;
        padding-top: 30px;
        font-weight: bold;
        color: #aaa;
        text-align: right;
        padding-right: 10px;
    }}
    .option-col {{
        flex: 1;
        text-align: center;
    }}
    .option-col img {{
        width: 100%;
        border-radius: 6px;
        border: 2px solid #333;
    }}
    .option-header {{
        display: flex;
        gap: 10px;
        margin-bottom: 10px;
    }}
    .option-header .view-label {{ visibility: hidden; }}
    .option-header .option-col {{
        font-size: 1.1em;
        font-weight: bold;
        padding: 8px;
        border-radius: 6px;
    }}
    .original-header {{ background: #2d4a22; color: #7fdb5e; }}
    .option1-header {{ background: #4a3422; color: #ffaa55; }}
    .option2-header {{ background: #22344a; color: #55aaff; }}
    .error-msg {{
        color: #ff6666;
        padding: 40px;
        text-align: center;
        font-style: italic;
    }}
    .legend {{
        text-align: center;
        margin-bottom: 30px;
        padding: 15px;
        background: #16213e;
        border-radius: 8px;
    }}
    .legend span {{
        margin: 0 20px;
        font-size: 1.1em;
    }}
    .stats {{
        font-size: 0.85em;
        color: #888;
        margin-top: 5px;
    }}
</style>
</head>
<body>
<h1>Pipeline Comparison</h1>
<p class="subtitle">Generated {timestamp}</p>
<div class="legend">
    <span class="original-header">Original = Raw Point Cloud</span>
    <span class="option1-header">Option 1</span>
    <span class="option2-header">Option 2</span>
</div>
"""]

    for car in car_results:
        name = car["car_name"]
        html_parts.append(f'<div class="car-section">')
        html_parts.append(f'<div class="car-title">{name}</div>')

        # Header row
        html_parts.append('<div class="option-header">')
        html_parts.append('<div class="view-label"></div>')
        html_parts.append('<div class="option-col original-header">Original</div>')
        html_parts.append('<div class="option-col option1-header">Option 1</div>')
        html_parts.append('<div class="option-col option2-header">Option 2</div>')
        html_parts.append('</div>')

        for vn in view_names:
            html_parts.append('<div class="view-row">')
            html_parts.append(f'<div class="view-label">{vn}</div>')

            # Original
            html_parts.append('<div class="option-col">')
            if car.get("original_views") and vn in car["original_views"]:
                b64 = _img_to_base64(car["original_views"][vn])
                html_parts.append(f'<img src="{b64}" alt="Original {vn}">')
            else:
                html_parts.append('<div class="error-msg">No image</div>')
            html_parts.append('</div>')

            # Option 1 (Lucas)
            html_parts.append('<div class="option-col">')
            if car.get("option1_views") and vn in car["option1_views"]:
                b64 = _img_to_base64(car["option1_views"][vn])
                html_parts.append(f'<img src="{b64}" alt="Option1 {vn}">')
            elif car.get("option1_error"):
                html_parts.append(f'<div class="error-msg">{car["option1_error"]}</div>')
            else:
                html_parts.append('<div class="error-msg">Pipeline failed</div>')
            html_parts.append('</div>')

            # Option 2 (Filipe)
            html_parts.append('<div class="option-col">')
            if car.get("option2_views") and vn in car["option2_views"]:
                b64 = _img_to_base64(car["option2_views"][vn])
                html_parts.append(f'<img src="{b64}" alt="Option2 {vn}">')
            elif car.get("option2_error"):
                html_parts.append(f'<div class="error-msg">{car["option2_error"]}</div>')
            else:
                html_parts.append('<div class="error-msg">Pipeline failed</div>')
            html_parts.append('</div>')

            html_parts.append('</div>')  # view-row

        html_parts.append('</div>')  # car-section

    html_parts.append('</body></html>')

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))

    print(f"\nHTML comparison saved to: {output_path}")


# ── Timeout via subprocess ──────────────────────────────────────────────────

import subprocess as _sp
import json as _json
import tempfile


def _run_pipeline_subprocess(
    pipeline: str,   # "lucas" or "filipe"
    pcd_path: str,
    car_name: str,
    label: str,
    img_dir: str,
    timeout_sec: int,
) -> tuple[dict[str, str] | None, str | None]:
    """Run a pipeline + screenshot capture in a subprocess that can be killed.

    Returns (view_dict, error_string).
    """
    # Write a small helper script that the subprocess will execute
    helper = f'''
import sys, os, json, traceback
sys.path.insert(0, {repr(_REPO)})
sys.path.insert(0, {repr(_HERE)})

# Suppress Open3D debug spam
import open3d as o3d
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Warning)

import numpy as np

pipeline = {repr(pipeline)}
pcd_path = {repr(pcd_path)}
car_name = {repr(car_name)}
label = {repr(label)}
img_dir = {repr(img_dir)}

# Import the comparison module for screenshot capture
sys.path.insert(0, {repr(os.path.dirname(__file__))})
from compare_pipelines import (
    _capture_geometry_views, run_lucas_pipeline, run_filipe_pipeline,
    LUCAS_DIR, FILIPE_DIR, _HERE, _REPO, VIEWS
)

result = {{"views": None, "error": None}}

try:
    if pipeline == "lucas":
        mesh = run_lucas_pipeline(pcd_path, car_name)
    else:
        mesh = run_filipe_pipeline(pcd_path, car_name)

    if mesh is not None and len(mesh.vertices) > 0:
        views = _capture_geometry_views(mesh, label=label, out_dir=img_dir, is_mesh=True)
        result["views"] = views
    else:
        result["error"] = "Pipeline returned empty mesh"
except Exception as e:
    result["error"] = str(e)
    traceback.print_exc()

# Write result to stdout as JSON
print("__RESULT__" + json.dumps(result))
'''

    try:
        proc = _sp.run(
            [sys.executable, "-c", helper],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=_HERE,
        )

        # Parse result from stdout
        for line in proc.stdout.split("\n"):
            if line.startswith("__RESULT__"):
                data = _json.loads(line[len("__RESULT__"):])
                return data.get("views"), data.get("error")

        # If no result line found, check stderr
        if proc.returncode != 0:
            # Get last few meaningful lines from stderr
            err_lines = [l for l in proc.stderr.split("\n") if l.strip()][-3:]
            return None, f"Process failed: {' | '.join(err_lines)}"

        return None, "No result returned from subprocess"

    except _sp.TimeoutExpired:
        print(f"  TIMEOUT after {timeout_sec}s — killing subprocess")
        return None, f"Timed out after {timeout_sec}s"


def _check_existing_images(img_dir: str, prefix: str) -> dict[str, str] | None:
    """Check if screenshots already exist for a given prefix."""
    view_names = [v[0] for v in VIEWS]
    results = {}
    for vn in view_names:
        safe_view = vn.replace(" ", "_").replace("/", "_")
        img_path = os.path.join(img_dir, f"{prefix}_{safe_view}.png")
        if os.path.exists(img_path):
            results[vn] = img_path
    if len(results) == len(view_names):
        return results
    return None


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    # Suppress Open3D debug spam in main process too
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Warning)

    os.makedirs(OUT_DIR, exist_ok=True)
    img_dir = os.path.join(OUT_DIR, "images")
    os.makedirs(img_dir, exist_ok=True)

    # Get all PCD files
    pcd_files = sorted([f for f in os.listdir(PCD_DIR) if f.endswith(".pcd")])
    # Optional: limit number of cars via command line arg
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(pcd_files)
    pcd_files = pcd_files[:limit]
    print(f"Processing {len(pcd_files)} PCD files from {PCD_DIR}")

    car_results = []

    for i, pcd_file in enumerate(pcd_files):
        car_name = pcd_file.replace(".pcd", "")
        pcd_path = os.path.join(PCD_DIR, pcd_file)
        print(f"\n{'#'*70}")
        print(f"  CAR {i+1}/{len(pcd_files)}: {car_name}")
        print(f"{'#'*70}")

        result = {"car_name": car_name}

        # ── Original point cloud (skip if already done) ──
        existing = _check_existing_images(img_dir, f"car{i}_original")
        if existing:
            print(f"  Original: cached")
            result["original_views"] = existing
        else:
            try:
                print(f"  Capturing original point cloud views...")
                raw_pcd = o3d.io.read_point_cloud(pcd_path)
                result["original_views"] = _capture_geometry_views(
                    raw_pcd,
                    label=f"car{i}_original",
                    out_dir=img_dir,
                    is_mesh=False,
                )
            except Exception as e:
                print(f"  ERROR capturing original: {e}")
                result["original_views"] = None

        # ── Option 1: Lucas (skip if already done) ──
        existing = _check_existing_images(img_dir, f"car{i}_lucas")
        if existing:
            print(f"  Lucas: cached")
            result["option1_views"] = existing
        else:
            print(f"  Running Lucas pipeline (timeout={CAR_TIMEOUT}s)...")
            views, err = _run_pipeline_subprocess(
                "lucas", pcd_path, car_name,
                f"car{i}_lucas", img_dir, CAR_TIMEOUT,
            )
            if err:
                result["option1_error"] = err
                print(f"  Lucas: {err}")
            elif views:
                result["option1_views"] = views
            else:
                result["option1_error"] = "No output"

        # ── Option 2: Filipe v9.4 (skip if already done) ──
        existing = _check_existing_images(img_dir, f"car{i}_filipe")
        if existing:
            print(f"  Filipe: cached")
            result["option2_views"] = existing
        else:
            print(f"  Running Filipe pipeline (timeout={CAR_TIMEOUT}s)...")
            views, err = _run_pipeline_subprocess(
                "filipe", pcd_path, car_name,
                f"car{i}_filipe", img_dir, CAR_TIMEOUT,
            )
            if err:
                result["option2_error"] = err
                print(f"  Filipe: {err}")
            elif views:
                result["option2_views"] = views
            else:
                result["option2_error"] = "No output"

        car_results.append(result)

    # Generate HTML
    html_path = os.path.join(OUT_DIR, "comparison.html")
    generate_html(car_results, html_path)

    print(f"\n{'='*70}")
    print(f"  COMPARISON COMPLETE")
    print(f"  {len(car_results)} cars processed")
    print(f"  HTML: {html_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

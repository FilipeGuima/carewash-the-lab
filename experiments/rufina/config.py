"""
Configuration File for Point Cloud Processing
==============================================

INSTRUCTIONS FOR CUSTOMER:
Edit the values below to match your car wash setup and requirements.
All measurements are in METERS unless otherwise specified.

After changing these settings, save this file and run the diagnostic
or conversion scripts - they will automatically use your new values.
"""

#how the systems going to communicate ( clan data, discription of the car(take it as input and use this data for cleaning)
#where do we get this input data from? what are the boundaries of the system? when is our program starts?
#when the discription of the car will be provided?( or for POC manually enter this data)

#see systematic procces, add git lab issues and product backlog, clarify how is the system is built, clarify how the program is working add this in the document
# define success criteria ( percentage of clean mesh files with different car models)

#have a product backlog with user stories and success criteria



# ============================================
# PHYSICAL CONSTRAINTS
# ============================================
# These define the maximum expected vehicle dimensions
# Vehicles larger than these will be flagged for review

MAX_CAR_LENGTH = 6.0      # meters - Maximum front-to-back length
MAX_CAR_WIDTH = 2.5       # meters - Maximum side-to-side width
MAX_CAR_HEIGHT = 2.5      # meters - Maximum ground-to-roof height

# Height below the car to ignore (prevents cleaning the undercarriage)
CURTAIN_HEIGHT = 0.10     # meters - Clearance from floor to ignore

# ==========================================    ==
# DATA QUALITY THRESHOLDS
# ============================================

# Minimum number of points required for a valid scan
# If fewer points remain after cleaning, the scan will be flagged as invalid
MIN_POINTS_REMAINING = 50000

# Voxel size for downsampling (smaller = more detail, slower processing)
VOXEL_SIZE = 0.04         # meters - 4cm resolution (recommended: 0.03-0.05)

# ============================================
# NOISE DETECTION PARAMETERS
# ============================================

# Statistical outlier removal
# Points that are far from their neighbors are considered noise
OUTLIER_NEIGHBORS = 100  # Number of neighbors to analyze (recommended: 15-30)
OUTLIER_STD_RATIO = 1.3    # Standard deviation threshold (recommended: 1.5-3.0)
                              # Lower = more aggressive filtering

# Clustering parameters
# Used to identify the main vehicle vs scattered noise points
CLUSTER_MIN_POINTS = 50       # Minimum points to form a cluster (recommended: 30-100)
CLUSTER_EPSILON = 0.1         # meters - Max distance between cluster points
                              # (recommended: 0.08-0.15)

# ============================================
# HARDWARE CONFIGURATION
# ============================================

# Camera system IP address
CAMERA_ADDRESS = "192.168.1.100"

# CNC controller IP address
CNC_ADDRESS = "192.168.1.101"

# Camera resolution/model (for reference only)
CAMERA_MODEL = "OVP-based stereo camera"

# ============================================
# FILE PATHS
# ============================================

# Where to save the final STL mesh files
STL_SAVE_LOCATION = "./output/stl_files/"

# Where to save diagnostic reports
REPORT_SAVE_LOCATION = "./output/reports/"

# Where to save cleaned point clouds (intermediate files)
CLEANED_PCD_LOCATION = "./output/cleaned_pcd/"

# ============================================
# FEATURE DETECTION SETTINGS
# ============================================

# Enable/disable detection of specific features
DETECT_MIRRORS = True
DETECT_WHEELS = True
DETECT_ROOF_RACKS = True
DETECT_BULL_BARS = True
DETECT_TOW_BARS = True

# Sensitivity for feature detection (0.0 - 1.0)
# Higher = more aggressive detection, may include false positives
FEATURE_DETECTION_SENSITIVITY = 0.6

# ============================================
# MESH GENERATION SETTINGS
# ============================================

# Poisson surface reconstruction depth (higher = more detail, slower)
# Recommended: 8-10 for standard quality, 11-12 for high quality
POISSON_DEPTH = 9

# Mesh smoothing iterations (0 = no smoothing)
MESH_SMOOTHING_ITERATIONS = 2

# Fill small holes in mesh (diameter in meters)
FILL_HOLES_DIAMETER = 0.05    # 5cm - holes smaller than this will be filled

# ============================================
# VALIDATION FLAGS
# ============================================

# Automatically reject scans that fail these checks
REJECT_IF_MISSING_FEATURES = False   # Reject if key features not detected
REJECT_IF_TOO_FEW_POINTS = True      # Reject if below MIN_POINTS_REMAINING
REJECT_IF_OVERSIZED = True           # Reject if exceeds MAX dimensions

# Require manual review for edge cases
MANUAL_REVIEW_IF_UNCERTAIN = True

# ============================================
# VISUALIZATION SETTINGS
# ============================================

# Show intermediate visualizations during processing
SHOW_VISUALIZATIONS = True

# Auto-close visualization windows after N seconds (0 = manual close)
AUTO_CLOSE_DELAY = 0

# Background color for 3D viewer (RGB, 0-1 scale)
VIEWER_BACKGROUND_COLOR = (0.1, 0.1, 0.1)  # Dark gray

# ============================================
# ADVANCED SETTINGS (Experts Only)
# ============================================

# Plane detection parameters
PLANE_DETECTION_THRESHOLD = 0.03      # meters
PLANE_RANSAC_ITERATIONS = 5000
MIN_PLANE_RATIO = 0.05                # 5% of points must belong to plane

# Normal estimation parameters
NORMAL_RADIUS = 0.3                   # meters
NORMAL_MAX_NEIGHBORS = 50
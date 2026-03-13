"""
Configuration Loader for Point Cloud Processing
================================================

This module loads configuration from YAML or JSON files and provides
easy access to all configuration parameters.

Usage:
    from config_loader import load_config

    # Load from YAML (preferred)
    config = load_config('config.yaml')

    # Load from JSON
    config = load_config('config.json')

    # Access values
    max_length = config['physical_constraints']['max_car_length']
    camera_ip = config['hardware']['camera_address']
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Union


class ConfigLoader:
    """Handles loading and validation of configuration files."""

    def __init__(self, config_path: Union[str, Path]):
        """
        Initialize the configuration loader.

        Args:
            config_path: Path to the configuration file (YAML or JSON)
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self._validate_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file based on extension."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, 'r') as f:
            if self.config_path.suffix in ['.yaml', '.yml']:
                return yaml.safe_load(f)
            elif self.config_path.suffix == '.json':
                return json.load(f)
            else:
                raise ValueError(f"Unsupported file format: {self.config_path.suffix}. Use .yaml, .yml, or .json")

    def _validate_config(self):
        """Validate that all required configuration sections exist."""
        required_sections = [
            'physical_constraints',
            'data_quality',
            'noise_detection',
            'hardware',
            'file_paths',
            'feature_detection',
            'mesh_generation',
            'validation',
            'visualization',
            'advanced'
        ]

        missing_sections = [section for section in required_sections if section not in self.config]

        if missing_sections:
            raise ValueError(f"Missing required configuration sections: {', '.join(missing_sections)}")

    def get(self, *keys, default=None):
        """
        Get a configuration value using dot notation or multiple keys.

        Args:
            *keys: Key path to the configuration value
            default: Default value if key not found

        Returns:
            Configuration value or default

        Examples:
            config.get('physical_constraints', 'max_car_length')
            config.get('hardware', 'camera_address')
        """
        value = self.config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value

    def __getitem__(self, key):
        """Allow dictionary-style access."""
        return self.config[key]

    def __contains__(self, key):
        """Check if key exists in config."""
        return key in self.config

    def to_dict(self) -> Dict[str, Any]:
        """Return the configuration as a dictionary."""
        return self.config.copy()


def load_config(config_path: Union[str, Path] = 'config.yaml') -> ConfigLoader:
    """
    Load configuration from a YAML or JSON file.

    Args:
        config_path: Path to the configuration file (default: 'config.yaml')

    Returns:
        ConfigLoader instance with loaded configuration

    Example:
        config = load_config('config.yaml')
        max_length = config.get('physical_constraints', 'max_car_length')
    """
    return ConfigLoader(config_path)


def create_default_config(output_path: Union[str, Path] = 'config.yaml'):
    """
    Create a default configuration file.

    Args:
        output_path: Where to save the configuration file
    """
    default_config = {
        'physical_constraints': {
            'max_car_length': 6.0,
            'max_car_width': 2.5,
            'max_car_height': 2.5,
            'curtain_height': 0.10
        },
        'data_quality': {
            'min_points_remaining': 50000,
            'voxel_size': 0.04
        },
        'noise_detection': {
            'outlier_neighbors': 100,
            'outlier_std_ratio': 1.3,
            'cluster_min_points': 50,
            'cluster_epsilon': 0.1
        },
        'hardware': {
            'camera_address': '192.168.1.100',
            'cnc_address': '192.168.1.101',
            'camera_model': 'OVP-based stereo camera'
        },
        'file_paths': {
            'stl_save_location': './output/stl_files/',
            'report_save_location': './output/reports/',
            'cleaned_pcd_location': './output/cleaned_pcd/'
        },
        'feature_detection': {
            'detect_mirrors': True,
            'detect_wheels': True,
            'detect_roof_racks': True,
            'detect_bull_bars': True,
            'detect_tow_bars': True,
            'sensitivity': 0.6
        },
        'mesh_generation': {
            'poisson_depth': 9,
            'mesh_smoothing_iterations': 2,
            'fill_holes_diameter': 0.05
        },
        'validation': {
            'reject_if_missing_features': False,
            'reject_if_too_few_points': True,
            'reject_if_oversized': True,
            'manual_review_if_uncertain': True
        },
        'visualization': {
            'show_visualizations': True,
            'auto_close_delay': 0,
            'viewer_background_color': [0.1, 0.1, 0.1]
        },
        'advanced': {
            'plane_detection_threshold': 0.03,
            'plane_ransac_iterations': 5000,
            'min_plane_ratio': 0.05,
            'normal_radius': 0.3,
            'normal_max_neighbors': 50
        }
    }

    output_path = Path(output_path)

    with open(output_path, 'w') as f:
        if output_path.suffix in ['.yaml', '.yml']:
            yaml.dump(default_config, f, default_flow_style=False, sort_keys=False)
        elif output_path.suffix == '.json':
            json.dump(default_config, f, indent=2)
        else:
            raise ValueError(f"Unsupported file format: {output_path.suffix}")

    print(f"Default configuration created: {output_path}")


if __name__ == "__main__":
    print("Example 1: Loading configuration")
    try:
        config = load_config('config.yaml')
        print(f"Max car length: {config.get('physical_constraints', 'max_car_length')} meters")
        print(f"Camera address: {config.get('hardware', 'camera_address')}")
        print(f"Voxel size: {config.get('data_quality', 'voxel_size')} meters")
    except FileNotFoundError:
        print("Config file not found. Creating default...")
        create_default_config('config.yaml')

    print("\n" + "=" * 60 + "\n")

    # Example 2: Access nested values
    print("Example 2: Accessing configuration values")
    config = load_config('config.yaml')
    print(f"Feature detection sensitivity: {config['feature_detection']['sensitivity']}")
    print(f"STL save location: {config['file_paths']['stl_save_location']}")

    print("\n" + "=" * 60 + "\n")

    # Example 3: Check if key exists
    print("Example 3: Checking for configuration keys")
    if 'hardware' in config:
        print("Hardware configuration found!")
        camera_model = config.get('hardware', 'camera_model', default='Unknown')
        print(f"Camera model: {camera_model}")
"""CLI entry point for hyperparameter tuning.

Examples::

    python run_tuner.py --n-trials 10 --files 0          # Quick test (1 file)
    python run_tuner.py --n-trials 50                      # Full run (all files)
    python run_tuner.py --study-name v2 --n-trials 25      # Resume / new study
    python run_tuner.py --weight-roughness 200.0            # Custom metric weights
"""

from __future__ import annotations

import argparse

from experiments.filipe.src.hyperparameter_tuner import HyperparameterTuner, TunerConfig
from experiments.filipe.src import MetricWeights
from experiments.filipe.src import TunerVisualizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Hyperparameter tuning for point-cloud cleaning pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Optuna settings
    parser.add_argument(
        "--n-trials", type=int, default=50,
        help="Number of Optuna trials to run",
    )
    parser.add_argument(
        "--study-name", type=str, default="pcd_cleaning_v1",
        help="Optuna study name (used for DB storage and resuming)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for the TPE sampler",
    )
    parser.add_argument(
        "--startup-trials", type=int, default=10,
        help="Number of random startup trials before Bayesian optimization",
    )

    # File selection
    parser.add_argument(
        "--pcd-dir", type=str, default="experiments/filipe/pcd-raw",
        help="Directory containing raw .pcd files",
    )
    parser.add_argument(
        "--files", type=str, default=None,
        help="Comma-separated file indices (e.g., '0,1,3'). Default: all files.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="experiments/filipe/tuning-results",
        help="Directory for tuning results (DB, plots, report)",
    )

    # Metric weights
    parser.add_argument("--weight-roughness", type=float, default=100.0)
    parser.add_argument("--weight-coverage", type=float, default=2.0)
    parser.add_argument("--weight-density-cv", type=float, default=1.0)
    parser.add_argument("--weight-retention", type=float, default=5.0)
    parser.add_argument("--weight-fragmentation", type=float, default=1.0)

    # Fixed params
    parser.add_argument("--z-min", type=float, default=-0.05)
    parser.add_argument("--z-max", type=float, default=2.0)
    parser.add_argument("--max-planes", type=int, default=5)
    parser.add_argument("--min-plane-pts", type=int, default=5000)

    # Control
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip generating visualization plots",
    )
    parser.add_argument(
        "--min-points", type=int, default=1000,
        help="Prune trials producing fewer than this many cleaned points",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the hyperparameter tuner from the command line."""
    args = parse_args(argv)

    # Parse file indices
    pcd_indices = None
    if args.files is not None:
        pcd_indices = [int(x.strip()) for x in args.files.split(",")]

    weights = MetricWeights(
        roughness=args.weight_roughness,
        coverage=args.weight_coverage,
        density_cv=args.weight_density_cv,
        retention=args.weight_retention,
        fragmentation=args.weight_fragmentation,
    )

    config = TunerConfig(
        n_trials=args.n_trials,
        study_name=args.study_name,
        storage_dir=args.output_dir,
        seed=args.seed,
        n_startup_trials=args.startup_trials,
        pcd_dir=args.pcd_dir,
        pcd_indices=pcd_indices,
        z_min=args.z_min,
        z_max=args.z_max,
        max_planes=args.max_planes,
        min_plane_pts=args.min_plane_pts,
        metric_weights=weights,
        min_points_threshold=args.min_points,
    )

    tuner = HyperparameterTuner(config)
    study = tuner.run(verbose=True)

    if not args.no_plots:
        print("\nGenerating visualizations...")
        viz = TunerVisualizer(study, output_dir=args.output_dir)
        viz.generate_all()


if __name__ == "__main__":
    main()

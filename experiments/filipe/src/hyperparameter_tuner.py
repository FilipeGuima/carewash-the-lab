"""Optuna-based hyperparameter tuner for the point-cloud cleaning pipeline.

Uses Bayesian optimization (TPE sampler) to find the parameter set that
minimizes a composite quality loss across one or more PCD files.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import open3d as o3d
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

from experiments.filipe.src.cleaning_pipeline import CleaningPipeline, PipelineParams
from experiments.filipe.src.quality_metrics import CompositeScorer, MetricWeights


# ── Configuration ─────────────────────────────────────────────


@dataclass
class TunerConfig:
    """Configuration for the hyperparameter tuner."""

    # Optuna settings
    n_trials: int = 50
    study_name: str = "pcd_cleaning_v1"
    storage_dir: str = "experiments/filipe/tuning-results"
    seed: int = 42
    n_startup_trials: int = 10

    # File selection
    pcd_dir: str = "experiments/filipe/pcd-raw"
    pcd_indices: Optional[List[int]] = None  # None = all files

    # Fixed pipeline params (not tuned)
    z_min: float = -0.05
    z_max: float = 2.0
    max_planes: int = 5
    min_plane_pts: int = 5000

    # Quality scoring weights
    metric_weights: MetricWeights = field(default_factory=MetricWeights)

    # Pruning threshold
    min_points_threshold: int = 1000


# ── Tuner ─────────────────────────────────────────────────────


class HyperparameterTuner:
    """Drives Optuna optimization of the cleaning pipeline.

    Usage::

        config = TunerConfig(n_trials=10, pcd_indices=[0])
        tuner = HyperparameterTuner(config)
        study = tuner.run()
        print(study.best_params)
    """

    def __init__(self, config: TunerConfig = TunerConfig()) -> None:
        self._config = config
        self._pipeline = CleaningPipeline()
        self._scorer = CompositeScorer(weights=config.metric_weights)
        self._clouds: List[o3d.geometry.PointCloud] = []
        self._filenames: List[str] = []

    def _load_clouds(self) -> None:
        """Pre-load all PCD files into memory for reuse across trials."""
        pcd_dir = Path(self._config.pcd_dir)
        all_files = sorted(
            [f for f in os.listdir(pcd_dir) if f.endswith(".pcd")]
        )

        if not all_files:
            raise FileNotFoundError(
                f"No .pcd files found in {pcd_dir.resolve()}"
            )

        if self._config.pcd_indices is not None:
            selected = [all_files[i] for i in self._config.pcd_indices]
        else:
            selected = all_files

        print(f"Loading {len(selected)} PCD file(s)...")
        for fname in selected:
            path = str(pcd_dir / fname)
            cloud = o3d.io.read_point_cloud(path)
            self._clouds.append(cloud)
            self._filenames.append(fname)
            print(f"  {fname}: {len(cloud.points):,} points")

    def _suggest_params(self, trial: optuna.Trial) -> PipelineParams:
        """Sample hyperparameters from the search space."""
        return PipelineParams(
            voxel_size=trial.suggest_float(
                "voxel_size", 0.003, 0.010, log=True
            ),
            ransac_dist=trial.suggest_float("ransac_dist", 0.01, 0.05),
            stat_nb=trial.suggest_int("stat_nb", 10, 50),
            stat_std=trial.suggest_float("stat_std", 1.0, 4.0),
            rad_nb=trial.suggest_int("rad_nb", 3, 15),
            rad_r=trial.suggest_float("rad_r", 0.01, 0.05),
            dbscan_eps=trial.suggest_float("dbscan_eps", 0.02, 0.10),
            dbscan_min=trial.suggest_int("dbscan_min", 20, 100),
            dbscan_min_cluster=trial.suggest_int(
                "dbscan_min_cluster", 100, 1000
            ),
            recovery_radius=trial.suggest_float(
                "recovery_radius", 0.0005, 0.003, log=True
            ),
            # Normal-based floor filter
            normal_z_thresh=trial.suggest_float(
                "normal_z_thresh", 0.7, 0.95
            ),
            normal_filter_z_max=trial.suggest_float(
                "normal_filter_z_max", 0.3, 0.8
            ),
            # Z-histogram floor band removal
            floor_band_bin_size=trial.suggest_float(
                "floor_band_bin_size", 0.01, 0.05
            ),
            floor_band_width=trial.suggest_float(
                "floor_band_width", 0.02, 0.15
            ),
            floor_band_search_max=trial.suggest_float(
                "floor_band_search_max", 0.3, 0.7
            ),
            # Fixed params
            z_min=trial.suggest_float("z_min", -0.1, 0.1),
            z_max=trial.suggest_float("z_max", 1.5, 2.5),
            max_planes=trial.suggest_int("max_planes", 1, 10),
            min_plane_pts=trial.suggest_int("min_plane_pts", 2000, 10000)
        )

    def _objective(self, trial: optuna.Trial) -> float:
        """Optuna objective: average composite loss across all PCD files."""
        params = self._suggest_params(trial)
        losses: List[float] = []

        for i, cloud in enumerate(self._clouds):
            result = self._pipeline.run(cloud, params)

            n_cleaned = len(result.cleaned_cloud.points)
            if n_cleaned < self._config.min_points_threshold:
                raise optuna.TrialPruned(
                    f"File {self._filenames[i]}: only {n_cleaned} points "
                    f"(threshold: {self._config.min_points_threshold})"
                )

            loss, breakdown = self._scorer.score(
                result.cleaned_cloud, result.raw_cloud
            )
            losses.append(loss)

            # Report intermediate value for pruning
            trial.report(np.mean(losses), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()

        avg_loss = float(np.mean(losses))

        # Store breakdown of last file for analysis
        trial.set_user_attr("last_breakdown", breakdown)
        trial.set_user_attr("n_cleaned", n_cleaned)

        return avg_loss

    def run(self, verbose: bool = True) -> optuna.Study:
        """Execute the full tuning run.

        Args:
            verbose: If True, print progress to stdout.

        Returns:
            The completed Optuna study with all trial results.
        """
        self._load_clouds()

        # Ensure storage directory exists
        storage_dir = Path(self._config.storage_dir)
        storage_dir.mkdir(parents=True, exist_ok=True)

        db_path = storage_dir / "optuna_study.db"
        storage_url = f"sqlite:///{db_path.as_posix()}"

        sampler = TPESampler(
            multivariate=True,
            seed=self._config.seed,
            n_startup_trials=self._config.n_startup_trials,
        )
        pruner = MedianPruner()

        study = optuna.create_study(
            study_name=self._config.study_name,
            storage=storage_url,
            sampler=sampler,
            pruner=pruner,
            direction="minimize",
            load_if_exists=True,
        )

        if verbose:
            print(
                f"\nStarting optimization: {self._config.n_trials} trials, "
                f"{len(self._clouds)} file(s)"
            )
            print(f"Study: {self._config.study_name}")
            print(f"Storage: {db_path.resolve()}\n")

        t0 = time.time()

        optuna.logging.set_verbosity(
            optuna.logging.INFO if verbose else optuna.logging.WARNING
        )

        study.optimize(
            self._objective,
            n_trials=self._config.n_trials,
            show_progress_bar=verbose,
        )

        elapsed = time.time() - t0

        if verbose:
            self._print_summary(study, elapsed)

        return study

    @staticmethod
    def _print_summary(study: optuna.Study, elapsed: float) -> None:
        """Print a summary of the completed study."""
        print("\n" + "=" * 60)
        print("TUNING COMPLETE")
        print("=" * 60)
        print(f"Total time:       {elapsed:.1f}s")
        print(f"Trials completed: {len(study.trials)}")
        pruned = len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        )
        print(f"Trials pruned:    {pruned}")
        print(f"Best loss:        {study.best_value:.6f}")
        print(f"\nBest parameters:")
        for k, v in study.best_params.items():
            if isinstance(v, float):
                print(f"  {k:<20s} = {v:.6f}")
            else:
                print(f"  {k:<20s} = {v}")

    @staticmethod
    def best_params_to_pipeline_params(
        study: optuna.Study,
        z_min: float = -0.05,
        z_max: float = 2.0,
        max_planes: int = 5,
        min_plane_pts: int = 5000,
    ) -> PipelineParams:
        """Convert the best Optuna params back into a PipelineParams object."""
        bp = study.best_params
        return PipelineParams(
            voxel_size=bp["voxel_size"],
            ransac_dist=bp["ransac_dist"],
            stat_nb=bp["stat_nb"],
            stat_std=bp["stat_std"],
            rad_nb=bp["rad_nb"],
            rad_r=bp["rad_r"],
            dbscan_eps=bp["dbscan_eps"],
            dbscan_min=bp["dbscan_min"],
            recovery_radius=bp["recovery_radius"],
            normal_z_thresh=bp.get("normal_z_thresh", 0.85),
            normal_filter_z_max=bp.get("normal_filter_z_max", 0.5),
            floor_band_bin_size=bp.get("floor_band_bin_size", 0.02),
            floor_band_width=bp.get("floor_band_width", 0.05),
            floor_band_search_max=bp.get("floor_band_search_max", 0.5),
            z_min=z_min,
            z_max=z_max,
            max_planes=max_planes,
            min_plane_pts=min_plane_pts,
        )

    @staticmethod
    def default_params() -> Dict[str, object]:
        """Return the notebook's default parameter values for comparison."""
        return {
            "voxel_size": 0.005,
            "ransac_dist": 0.02,
            "stat_nb": 20,
            "stat_std": 2.0,
            "rad_nb": 6,
            "rad_r": 0.03,
            "dbscan_eps": 0.05,
            "dbscan_min": 50,
            "dbscan_min_cluster": 500,
            "recovery_radius": 0.001,
            "normal_z_thresh": 0.85,
            "normal_filter_z_max": 0.5,
            "floor_band_bin_size": 0.02,
            "floor_band_width": 0.05,
            "floor_band_search_max": 0.5,
        }

"""Visualization and reporting for hyperparameter tuning results.

Generates diagnostic plots and a plain-text summary report after
an Optuna study completes. All outputs are saved to the
``experiments/filipe/tuning-results/`` directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import optuna
from optuna.trial import TrialState


# ── Main entry point ──────────────────────────────────────────


class TunerVisualizer:
    """Generates all diagnostic plots and the tuning report.

    Usage::

        viz = TunerVisualizer(study, output_dir="experiments/filipe/tuning-results")
        viz.generate_all()
    """

    def __init__(self, study: optuna.Study, output_dir: str) -> None:
        self._study = study
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._completed = [
            t for t in study.trials if t.state == TrialState.COMPLETE
        ]

    def generate_all(self) -> List[str]:
        """Generate all plots and report. Returns list of saved file paths."""
        saved: List[str] = []

        saved.append(self._optimization_history())
        saved.append(self._parameter_importance())
        saved.append(self._parallel_coordinates())
        saved.append(self._slice_plots())
        saved.append(self._metric_breakdown())
        saved.append(self._best_vs_default())
        saved.append(self._tuning_report())

        print(f"\nSaved {len(saved)} files to {self._output_dir.resolve()}")
        for p in saved:
            print(f"  {p}")

        return saved

    # ── Individual plots ──────────────────────────────────────

    def _optimization_history(self) -> str:
        """Convergence plot: loss over trials."""
        path = str(self._output_dir / "optimization_history.png")

        trial_numbers = [t.number for t in self._completed]
        values = [t.value for t in self._completed]

        # Compute running best
        best_so_far = []
        current_best = float("inf")
        for v in values:
            current_best = min(current_best, v)
            best_so_far.append(current_best)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.scatter(trial_numbers, values, alpha=0.5, s=20, label="Trial loss")
        ax.plot(trial_numbers, best_so_far, "r-", linewidth=2, label="Best so far")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Composite Loss")
        ax.set_title("Optimization History")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _parameter_importance(self) -> str:
        """fANOVA parameter importance ranking."""
        path = str(self._output_dir / "parameter_importance.png")

        try:
            importances = optuna.importance.get_param_importances(self._study)
        except Exception:
            # Fallback if fANOVA fails (e.g., too few trials)
            importances = {
                name: 0.0 for name in self._study.best_params.keys()
            }

        names = list(importances.keys())
        values = list(importances.values())

        fig, ax = plt.subplots(figsize=(10, 5))
        y_pos = np.arange(len(names))
        ax.barh(y_pos, values, align="center", color="steelblue")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.set_xlabel("Importance")
        ax.set_title("Parameter Importance (fANOVA)")
        ax.invert_yaxis()

        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _parallel_coordinates(self) -> str:
        """Parallel coordinates plot for multi-parameter trial view."""
        path = str(self._output_dir / "parallel_coordinates.png")

        param_names = list(self._study.best_params.keys())
        n_params = len(param_names)

        if len(self._completed) < 2 or n_params == 0:
            self._save_placeholder(path, "Parallel Coordinates (insufficient data)")
            return path

        fig, axes = plt.subplots(1, n_params - 1, figsize=(2.5 * n_params, 6))
        if n_params == 2:
            axes = [axes]

        # Normalize parameter values to [0, 1] for display
        param_values = {name: [] for name in param_names}
        trial_losses = []
        for t in self._completed:
            trial_losses.append(t.value)
            for name in param_names:
                param_values[name].append(t.params.get(name, 0))

        # Normalize
        param_norm = {}
        for name in param_names:
            vals = np.array(param_values[name], dtype=float)
            vmin, vmax = vals.min(), vals.max()
            if vmax - vmin < 1e-12:
                param_norm[name] = np.zeros_like(vals)
            else:
                param_norm[name] = (vals - vmin) / (vmax - vmin)

        # Color by loss (lower = bluer = better)
        losses_arr = np.array(trial_losses)
        loss_norm = (losses_arr - losses_arr.min()) / (
            losses_arr.max() - losses_arr.min() + 1e-12
        )

        for i, ax in enumerate(axes):
            for j in range(len(self._completed)):
                x = [0, 1]
                y = [param_norm[param_names[i]][j], param_norm[param_names[i + 1]][j]]
                color = plt.cm.RdYlBu_r(loss_norm[j])
                ax.plot(x, y, color=color, alpha=0.4, linewidth=1)

            ax.set_xlim(-0.1, 1.1)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(
                [param_names[i], param_names[i + 1]],
                rotation=45,
                ha="right",
                fontsize=7,
            )
            ax.set_yticks([])

        fig.suptitle("Parallel Coordinates (blue = low loss, red = high loss)")
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _slice_plots(self) -> str:
        """Per-parameter effect curves."""
        path = str(self._output_dir / "slice_plots.png")

        param_names = list(self._study.best_params.keys())
        n_params = len(param_names)

        if len(self._completed) < 2 or n_params == 0:
            self._save_placeholder(path, "Slice Plots (insufficient data)")
            return path

        cols = 3
        rows = (n_params + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        axes_flat = np.array(axes).flatten()

        for i, name in enumerate(param_names):
            ax = axes_flat[i]
            x = [t.params.get(name, 0) for t in self._completed]
            y = [t.value for t in self._completed]
            ax.scatter(x, y, alpha=0.5, s=15, c="steelblue")
            ax.set_xlabel(name)
            ax.set_ylabel("Loss")
            ax.set_title(name)
            ax.grid(True, alpha=0.3)

        # Hide unused axes
        for i in range(n_params, len(axes_flat)):
            axes_flat[i].set_visible(False)

        fig.suptitle("Parameter Slice Plots", fontsize=14)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _metric_breakdown(self) -> str:
        """Per-metric contribution for best and worst trials."""
        path = str(self._output_dir / "metric_breakdown.png")

        # Find trials with breakdown data
        trials_with_data = [
            t for t in self._completed
            if "last_breakdown" in t.user_attrs
        ]

        if len(trials_with_data) < 2:
            self._save_placeholder(path, "Metric Breakdown (insufficient data)")
            return path

        # Sort by value
        sorted_trials = sorted(trials_with_data, key=lambda t: t.value)
        best = sorted_trials[0]
        worst = sorted_trials[-1]

        best_bd = best.user_attrs["last_breakdown"]
        worst_bd = worst.user_attrs["last_breakdown"]

        metric_names = list(best_bd.keys())
        best_vals = [best_bd[m] for m in metric_names]
        worst_vals = [worst_bd[m] for m in metric_names]

        x = np.arange(len(metric_names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - width / 2, best_vals, width, label=f"Best (trial {best.number})", color="steelblue")
        ax.bar(x + width / 2, worst_vals, width, label=f"Worst (trial {worst.number})", color="salmon")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=45, ha="right")
        ax.set_ylabel("Weighted Score")
        ax.set_title("Per-Metric Breakdown: Best vs Worst Trial")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _best_vs_default(self) -> str:
        """Comparison of optimal vs notebook default parameters."""
        path = str(self._output_dir / "best_vs_default.png")

        from experiments.filipe.src.hyperparameter_tuner import HyperparameterTuner

        defaults = HyperparameterTuner.default_params()
        best = self._study.best_params

        param_names = list(defaults.keys())
        default_vals = np.array([float(defaults[n]) for n in param_names])
        best_vals = np.array([float(best.get(n, defaults[n])) for n in param_names])

        # Normalize to default = 1.0
        ratios_best = np.where(
            np.abs(default_vals) > 1e-12,
            best_vals / default_vals,
            1.0,
        )

        x = np.arange(len(param_names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - width / 2, np.ones(len(x)), width, label="Default", color="lightgray", edgecolor="gray")
        ax.bar(x + width / 2, ratios_best, width, label="Best (optimized)", color="steelblue")
        ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(param_names, rotation=45, ha="right")
        ax.set_ylabel("Ratio (relative to default = 1.0)")
        ax.set_title("Best Parameters vs Default (Notebook) Parameters")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _tuning_report(self) -> str:
        """Plain-text summary report."""
        path = str(self._output_dir / "tuning_report.txt")

        from experiments.filipe.src.hyperparameter_tuner import HyperparameterTuner

        lines: List[str] = []
        lines.append("=" * 60)
        lines.append("HYPERPARAMETER TUNING REPORT")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"Study name:       {self._study.study_name}")
        lines.append(f"Total trials:     {len(self._study.trials)}")
        lines.append(
            f"Completed trials: {len(self._completed)}"
        )
        pruned = len(
            [t for t in self._study.trials if t.state == TrialState.PRUNED]
        )
        lines.append(f"Pruned trials:    {pruned}")
        lines.append(f"Best loss:        {self._study.best_value:.6f}")
        lines.append(f"Best trial:       #{self._study.best_trial.number}")
        lines.append("")

        # Best params vs defaults
        defaults = HyperparameterTuner.default_params()
        best = self._study.best_params

        lines.append(f"{'Parameter':<20s} {'Default':>12s} {'Optimized':>12s} {'Change':>10s}")
        lines.append("-" * 56)
        for name in defaults:
            d = defaults[name]
            b = best.get(name, d)
            if isinstance(d, int):
                change = f"{(b - d) / d * 100:+.0f}%" if d != 0 else "N/A"
                lines.append(
                    f"{name:<20s} {d:>12d} {int(b):>12d} {change:>10s}"
                )
            else:
                change = f"{(b - d) / d * 100:+.1f}%" if d != 0 else "N/A"
                lines.append(
                    f"{name:<20s} {d:>12.6f} {b:>12.6f} {change:>10s}"
                )

        lines.append("")

        # Metric breakdown for best trial
        best_trial = self._study.best_trial
        if "last_breakdown" in best_trial.user_attrs:
            breakdown = best_trial.user_attrs["last_breakdown"]
            lines.append("Metric breakdown (best trial):")
            lines.append(f"  {'Metric':<20s} {'Weighted Score':>15s}")
            lines.append("  " + "-" * 37)
            for metric_name, score in breakdown.items():
                lines.append(f"  {metric_name:<20s} {score:>15.6f}")
            lines.append(f"  {'TOTAL':<20s} {sum(breakdown.values()):>15.6f}")

        lines.append("")
        lines.append("=" * 60)

        text = "\n".join(lines)
        Path(path).write_text(text, encoding="utf-8")
        print(text)

        return path

    # ── Helpers ────────────────────────────────────────────────

    @staticmethod
    def _save_placeholder(path: str, title: str) -> None:
        """Save a placeholder image when data is insufficient."""
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(
            0.5, 0.5, f"{title}\n(Need more completed trials)",
            ha="center", va="center", fontsize=14, color="gray",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

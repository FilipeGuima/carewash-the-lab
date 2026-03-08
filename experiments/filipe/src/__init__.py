# src — Point Cloud Processing Pipeline (Cleaning → Meshing → STL)

# ── Cleaning pipeline ─────────────────────────────────────────
from experiments.filipe.src.cleaning_pipeline import (
    CleaningPipeline,
    PipelineParams,
    PipelineResult,
    PipelineStepResult,
)

# ── Quality metrics ───────────────────────────────────────────
from experiments.filipe.src.quality_metrics import (
    ClusterCompactnessMetric,
    CompositeScorer,
    CoverageMetric,
    DensityUniformityMetric,
    MetricWeights,
    QualityMetric,
    RetentionPenaltyMetric,
    SurfaceRoughnessMetric,
)

# ── Hyperparameter tuner ─────────────────────────────────────
from experiments.filipe.src.hyperparameter_tuner import (
    HyperparameterTuner,
    TunerConfig,
)

# ── Tuner visualization ──────────────────────────────────────
from experiments.filipe.src.tuner_visualization import TunerVisualizer

# ── Meshing pipeline ─────────────────────────────────────────
from experiments.filipe.src.meshing_pipeline import (
    MeshingParams,
    MeshingPipeline,
    MeshingResult,
    MeshingStepResult,
    MeshingStrategy,
    PoissonReconstructionStrategy,
)

# ── Mesh post-processing ────────────────────────────────────
from experiments.filipe.src.mesh_postprocessing import (
    BlendRegion,
    DualMorphParams,
    DualMorphResult,
    DualPoissonMorpher,
    FootprintWallExtruder,
    MeshRegionBlender,
    MeshRepairer,
    MeshWallExtruder,
    MorphTargetBlender,
    WallStitcher,
)

__all__ = [
    # Cleaning
    "CleaningPipeline",
    "PipelineParams",
    "PipelineResult",
    "PipelineStepResult",
    # Quality metrics
    "QualityMetric",
    "SurfaceRoughnessMetric",
    "CoverageMetric",
    "DensityUniformityMetric",
    "RetentionPenaltyMetric",
    "ClusterCompactnessMetric",
    "MetricWeights",
    "CompositeScorer",
    # Tuner
    "TunerConfig",
    "HyperparameterTuner",
    # Visualization
    "TunerVisualizer",
    # Meshing
    "MeshingParams",
    "MeshingPipeline",
    "MeshingResult",
    "MeshingStepResult",
    "MeshingStrategy",
    "PoissonReconstructionStrategy",
    # Post-processing
    "BlendRegion",
    "DualMorphParams",
    "DualMorphResult",
    "DualPoissonMorpher",
    "FootprintWallExtruder",
    "MeshRegionBlender",
    "MeshRepairer",
    "MeshWallExtruder",
    "MorphTargetBlender",
    "WallStitcher",
]

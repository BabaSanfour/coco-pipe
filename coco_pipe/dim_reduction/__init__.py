from typing import TYPE_CHECKING

from .analysis import interpret_features, match_components
from .artifacts import (
    EVAL_METRIC_COLUMNS,
    EVAL_RUN_KEY_FIELDS,
    FIT_METRIC_COLUMNS,
    FIT_RUN_KEY_FIELDS,
    SEPARATION_METRIC_KEY,
    SEPARATION_RF_METRIC_KEY,
    build_availability_record,
    build_record,
    load_fit_artifact,
    load_fit_runs,
    save_fit_artifact,
    slice_fit_artifact,
    update_runs,
    write_run_status,
)
from .config import DEFAULT_EVAL_GROUP_COL, METHODS, parse_eval_specs
from .core import DimReduction
from .evaluation.basis import (
    component_stability,
    leave_one_out_stability,
    project_basis,
    projected_explained_variance,
    split_half_stability,
)
from .evaluation.geometry import (
    moving_average,
    smooth_trajectory,
    trajectory_acceleration,
    trajectory_auc_speed,
    trajectory_cohesion,
    trajectory_curvature,
    trajectory_curve_summary,
    trajectory_cv_separation_speed,
    trajectory_dispersion,
    trajectory_displacement,
    trajectory_distance_from_center,
    trajectory_equal_n_separation_speed,
    trajectory_intra_spread,
    trajectory_jerk,
    trajectory_path_length,
    trajectory_separation,
    trajectory_speed,
    trajectory_tortuosity,
    trajectory_turn_time,
    trajectory_turning_angle,
)
from .evaluation.metrics import (
    compute_coranking_matrix,
    compute_mrre,
    continuity,
    lcmc,
    shepard_diagram_data,
    trustworthiness,
)
from .evaluation.stats import (
    attach_cluster_p,
    cluster_p_adjust,
    cluster_passes,
    grouped_condition_stats,
    grouped_p_adjust,
    leave_one_out_lag,
    nested_cv_ols_r2,
    ols_slope_summary,
    paired_condition_stats,
    permutation_cluster_1samp_table,
    permutation_covariate_cluster_table,
    window_mask,
)
from .evaluation.velocity import compute_velocity_fields
from .pipeline import (
    POOLED_CONDITION,
    build_auto_pooled_eval_spec,
    build_eval_request,
    build_fit_request,
    occurrence_aligned_positions,
    prepare_eval_inputs,
    run_eval,
    run_fit,
    run_fit_group,
    supports_nested_components,
    valid_component_sweep,
    valid_n_components_for_container,
)
from .preprocessing import apply_pca_score_baseline, flip_pc_scores_for_consistency
from .reducers import (
    BaseReducer,
    IncrementalPCAReducer,
    IsomapReducer,
    LLEReducer,
    MDSReducer,
    PCAReducer,
    SpectralEmbeddingReducer,
    TSNEReducer,
)

if TYPE_CHECKING:
    from .reducers import (
        DaskPCAReducer as DaskPCAReducer,
    )
    from .reducers import (
        DaskTruncatedSVDReducer as DaskTruncatedSVDReducer,
    )
    from .reducers import (
        DMDReducer as DMDReducer,
    )
    from .reducers import (
        PacmapReducer as PacmapReducer,
    )
    from .reducers import (
        ParametricUMAPReducer as ParametricUMAPReducer,
    )
    from .reducers import (
        PHATEReducer as PHATEReducer,
    )
    from .reducers import (
        TopologicalAEReducer as TopologicalAEReducer,
    )
    from .reducers import (
        TRCAReducer as TRCAReducer,
    )
    from .reducers import (
        TrimapReducer as TrimapReducer,
    )
    from .reducers import (
        UMAPReducer as UMAPReducer,
    )

# Core exports
__all__ = [
    "DEFAULT_EVAL_GROUP_COL",
    "EVAL_METRIC_COLUMNS",
    "EVAL_RUN_KEY_FIELDS",
    "FIT_METRIC_COLUMNS",
    "FIT_RUN_KEY_FIELDS",
    "METHODS",
    # Pipeline
    "POOLED_CONDITION",
    # Artifact constants
    "SEPARATION_METRIC_KEY",
    "SEPARATION_RF_METRIC_KEY",
    "BaseReducer",
    "DimReduction",
    "IncrementalPCAReducer",
    "IsomapReducer",
    "LLEReducer",
    "MDSReducer",
    "PCAReducer",
    "SpectralEmbeddingReducer",
    "TSNEReducer",
    "apply_pca_score_baseline",
    "attach_cluster_p",
    "build_auto_pooled_eval_spec",
    "build_availability_record",
    "build_eval_request",
    "build_fit_request",
    "build_record",
    "cluster_p_adjust",
    "cluster_passes",
    "component_stability",
    "compute_coranking_matrix",
    "compute_mrre",
    "compute_velocity_fields",
    "continuity",
    "flip_pc_scores_for_consistency",
    "grouped_condition_stats",
    "grouped_p_adjust",
    "interpret_features",
    "lcmc",
    "leave_one_out_lag",
    "leave_one_out_stability",
    "load_fit_artifact",
    "load_fit_runs",
    "match_components",
    "moving_average",
    "nested_cv_ols_r2",
    "occurrence_aligned_positions",
    "ols_slope_summary",
    "paired_condition_stats",
    "parse_eval_specs",
    "permutation_cluster_1samp_table",
    "permutation_covariate_cluster_table",
    "prepare_eval_inputs",
    "project_basis",
    "projected_explained_variance",
    "run_eval",
    "run_fit",
    "run_fit_group",
    # Artifact persistence
    "save_fit_artifact",
    "shepard_diagram_data",
    "slice_fit_artifact",
    "smooth_trajectory",
    "split_half_stability",
    "supports_nested_components",
    "trajectory_acceleration",
    "trajectory_auc_speed",
    "trajectory_cohesion",
    "trajectory_curvature",
    "trajectory_curve_summary",
    "trajectory_cv_separation_speed",
    "trajectory_dispersion",
    "trajectory_displacement",
    "trajectory_distance_from_center",
    "trajectory_equal_n_separation_speed",
    "trajectory_intra_spread",
    "trajectory_jerk",
    "trajectory_path_length",
    "trajectory_separation",
    "trajectory_speed",
    "trajectory_tortuosity",
    "trajectory_turn_time",
    "trajectory_turning_angle",
    "trustworthiness",
    "update_runs",
    "valid_component_sweep",
    "valid_n_components_for_container",
    "window_mask",
    "write_run_status",
]

_LAZY_REDUCER_EXPORTS = {
    "UMAPReducer",
    "PacmapReducer",
    "TrimapReducer",
    "PHATEReducer",
    "DMDReducer",
    "TRCAReducer",
    "TopologicalAEReducer",
    "DaskPCAReducer",
    "DaskTruncatedSVDReducer",
    "ParametricUMAPReducer",
}

__all__.extend(_LAZY_REDUCER_EXPORTS)


def __getattr__(name):
    # Lazily import optional reducers from .reducers package
    if name in _LAZY_REDUCER_EXPORTS:
        import importlib

        return getattr(importlib.import_module(".reducers", package=__name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

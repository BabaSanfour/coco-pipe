"""
Tests for dim_reduction.evaluation module.
"""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.datasets import make_blobs

from coco_pipe.dim_reduction._constants import DEFAULT_MAX_CORANKING_SAMPLES
from coco_pipe.dim_reduction.analysis import perturbation_importance
from coco_pipe.dim_reduction.core import DimReduction
from coco_pipe.dim_reduction.evaluation import (
    MethodSelector,
    component_stability,
    compute_coranking_matrix,
    compute_mrre,
    compute_velocity_fields,
    continuity,
    lcmc,
    leave_one_out_stability,
    moving_average,
    project_basis,
    projected_explained_variance,
    shepard_diagram_data,
    smooth_trajectory,
    split_half_stability,
    trajectory_acceleration,
    trajectory_curvature,
    trajectory_curve_summary,
    trajectory_cv_separation_speed,
    trajectory_dispersion,
    trajectory_displacement,
    trajectory_equal_n_separation_speed,
    trajectory_path_length,
    trajectory_separation,
    trajectory_speed,
    trajectory_tortuosity,
    trajectory_turning_angle,
    trustworthiness,
    window_mask,
)
from coco_pipe.dim_reduction.evaluation.core import (
    SEPARATION_LOGREG_BALANCED_ACCURACY,
    SEPARATION_RF_BALANCED_ACCURACY,
    evaluate_embedding,
)
from coco_pipe.dim_reduction.evaluation.geometry import (
    trajectory_auc_speed,
    trajectory_cohesion,
    trajectory_distance_from_center,
    trajectory_intra_spread,
    trajectory_jerk,
)
from coco_pipe.viz.dim_reduction import plot_metrics


@pytest.fixture
def data():
    return make_blobs(n_samples=50, n_features=10, centers=3, random_state=42)


@pytest.fixture
def linear_data():
    return np.linspace(0, 10, 100)[:, None] * np.ones((1, 5)) + np.random.normal(
        0, 0.1, (100, 5)
    )


def test_method_selector(data):
    X, y = data
    sweep_metrics = [
        "trustworthiness",
        "continuity",
        "lcmc",
        "mrre_intrusion",
        "mrre_extrusion",
        "mrre_total",
    ]

    reducers = [
        DimReduction("PCA", n_components=2),
        DimReduction("Isomap", n_components=2, n_neighbors=10),
    ]
    for reducer in reducers:
        reducer.fit_transform(X, y=y)
        reducer.score(
            reducer.transform(X), X=X, metrics=sweep_metrics, k_values=[5, 10, 20]
        )

    evaluator = MethodSelector(reducers)
    evaluator.collect()

    metrics_df = evaluator.to_frame()
    assert set(metrics_df["method"]) == {"PCA", "Isomap"}

    res_pca = metrics_df[
        (metrics_df["method"] == "PCA") & (metrics_df["metric"] == "trustworthiness")
    ]
    assert len(res_pca) == 3
    assert set(pd.to_numeric(res_pca["scope_value"])) == {5, 10, 20}


def test_method_selector_to_frame_global_records():
    X = np.random.rand(20, 5)
    reducer = DimReduction("PCA", n_components=2)
    emb = reducer.fit_transform(X)
    reducer.score(emb, X=X, metrics=["trustworthiness"], k_values=[5])
    selector = MethodSelector([reducer]).collect()

    frame = selector.to_frame()
    assert not frame.empty
    assert {"method", "metric", "value", "scope", "scope_value"} <= set(frame.columns)


def test_method_selector_to_frame(data):
    X, y = data
    sweep_metrics = [
        "trustworthiness",
        "continuity",
        "lcmc",
        "mrre_intrusion",
        "mrre_extrusion",
        "mrre_total",
    ]
    reducer = DimReduction("PCA", n_components=2)
    reducer.fit_transform(X, y=y)
    reducer.score(reducer.transform(X), X=X, metrics=sweep_metrics, k_values=[5, 10])
    selector = MethodSelector([reducer]).collect()

    metrics_df = selector.to_frame()
    assert {"method", "metric", "value", "scope", "scope_value"} <= set(
        metrics_df.columns
    )
    assert set(metrics_df["scope"]) == {"k"}
    assert set(metrics_df["method"]) == {"PCA"}


def test_evaluate_embedding_supervised_metric_records():
    rng = np.random.RandomState(42)
    group_labels = np.array([0] * 10 + [1] * 10)
    group_features = rng.normal(
        loc=group_labels[:, None] * 3.0, scale=0.4, size=(20, 6)
    )
    X = np.repeat(group_features, 2, axis=0) + rng.normal(scale=0.1, size=(40, 6))
    y = np.repeat(group_labels, 2)
    groups = np.repeat(np.arange(20), 2)
    X_emb = X[:, :2]

    payload = evaluate_embedding(
        X_emb,
        metrics=[SEPARATION_LOGREG_BALANCED_ACCURACY],
        labels=y,
        groups=groups,
    )

    assert SEPARATION_LOGREG_BALANCED_ACCURACY in payload["metrics"]
    records = pd.DataFrame.from_records(payload["records"])
    assert not records.empty
    assert records.iloc[0]["metric"] == SEPARATION_LOGREG_BALANCED_ACCURACY
    assert records.iloc[0]["scope"] == "global"
    assert records.iloc[0]["scope_value"] == "global"


def test_evaluate_embedding_supervised_rf_and_logreg_metric_records():
    rng = np.random.RandomState(123)
    group_labels = np.array([0] * 12 + [1] * 12)
    group_features = rng.normal(
        loc=group_labels[:, None] * 3.0, scale=0.35, size=(24, 5)
    )
    X_emb = np.repeat(group_features[:, :2], 2, axis=0)
    X_emb = X_emb + rng.normal(scale=0.05, size=X_emb.shape)
    y = np.repeat(group_labels, 2)
    groups = np.repeat(np.arange(24), 2)

    payload = evaluate_embedding(
        X_emb,
        metrics=[
            SEPARATION_RF_BALANCED_ACCURACY,
            SEPARATION_LOGREG_BALANCED_ACCURACY,
        ],
        labels=y,
        groups=groups,
    )

    assert set(payload["metrics"]) == {
        SEPARATION_RF_BALANCED_ACCURACY,
        SEPARATION_LOGREG_BALANCED_ACCURACY,
    }
    assert 0.0 <= payload["metrics"][SEPARATION_RF_BALANCED_ACCURACY] <= 1.0
    assert 0.0 <= payload["metrics"][SEPARATION_LOGREG_BALANCED_ACCURACY] <= 1.0
    records = pd.DataFrame.from_records(payload["records"])
    assert records["metric"].tolist() == [
        SEPARATION_RF_BALANCED_ACCURACY,
        SEPARATION_LOGREG_BALANCED_ACCURACY,
    ]


def test_supervised_separation_counts_each_group_once():
    # 20 groups per class, separable, except one class-0 group with 400 samples
    # in the class-1 region: weighted by group it is 1 of 20 class-0 groups, not
    # most of the class-0 samples.
    rng = np.random.default_rng(0)
    group_labels = np.repeat([0, 1], 20)
    sizes = np.full(40, 3)
    sizes[0] = 400
    groups = np.repeat(np.arange(40), sizes)
    y = group_labels[groups]
    centers = np.where(group_labels == 1, 2.0, -2.0)
    centers[0] = 2.0
    X_emb = centers[groups][:, None] + rng.normal(scale=0.5, size=(len(y), 2))

    payload = evaluate_embedding(
        X_emb,
        metrics=[SEPARATION_LOGREG_BALANCED_ACCURACY],
        labels=y,
        groups=groups,
        sample_weight="group",
    )

    # 0.76 when each sample counts once
    assert payload["metrics"][SEPARATION_LOGREG_BALANCED_ACCURACY] > 0.85


def test_evaluate_embedding_supervised_metric_requires_labels_and_groups():
    X_emb = np.random.rand(12, 2)
    y = np.array([0, 1] * 6)
    groups = np.repeat(np.arange(6), 2)

    with pytest.raises(ValueError, match="labels` and `groups` are required"):
        evaluate_embedding(
            X_emb,
            metrics=[SEPARATION_LOGREG_BALANCED_ACCURACY],
            labels=y,
        )

    with pytest.raises(ValueError, match="labels` and `groups` are required"):
        evaluate_embedding(
            X_emb,
            metrics=[SEPARATION_LOGREG_BALANCED_ACCURACY],
            groups=groups,
        )


def test_dim_reduction_score_supports_grouped_supervised_metric():
    rng = np.random.RandomState(7)
    group_labels = np.array([0] * 8 + [1] * 8)
    group_features = rng.normal(
        loc=group_labels[:, None] * 2.5, scale=0.5, size=(16, 5)
    )
    X = np.repeat(group_features, 2, axis=0) + rng.normal(scale=0.05, size=(32, 5))
    y = np.repeat(group_labels, 2)
    groups = np.repeat(np.arange(16), 2)

    reducer = DimReduction("PCA", n_components=2)
    X_emb = reducer.fit_transform(X)
    scores = reducer.score(
        X_emb,
        metrics=[SEPARATION_LOGREG_BALANCED_ACCURACY],
        labels=y,
        groups=groups,
    )

    assert SEPARATION_LOGREG_BALANCED_ACCURACY in scores["metrics"]
    assert any(
        record["metric"] == SEPARATION_LOGREG_BALANCED_ACCURACY
        for record in reducer.metric_records_
    )


def test_method_selector_from_records_and_frame_preserve_extra_columns():
    records = [
        {
            "method": "PCA",
            "metric": SEPARATION_LOGREG_BALANCED_ACCURACY,
            "value": 0.72,
            "scope": "global",
            "scope_value": "global",
            "fit_id": "fit-a",
            "eval_name": "epilepsy",
        },
        {
            "method": "UMAP",
            "metric": SEPARATION_LOGREG_BALANCED_ACCURACY,
            "value": 0.84,
            "scope": "global",
            "scope_value": "global",
            "fit_id": "fit-a",
            "eval_name": "epilepsy",
        },
    ]

    selector = MethodSelector.from_records(records)
    frame = selector.to_frame()
    assert {"fit_id", "eval_name"} <= set(frame.columns)

    ranked = selector.rank_methods(SEPARATION_LOGREG_BALANCED_ACCURACY)
    assert ranked.iloc[0]["method"] == "UMAP"

    selector_from_frame = MethodSelector.from_frame(frame)
    frame_roundtrip = selector_from_frame.to_frame()
    assert {"fit_id", "eval_name"} <= set(frame_roundtrip.columns)
    ranked_roundtrip = selector_from_frame.rank_methods(
        SEPARATION_LOGREG_BALANCED_ACCURACY
    )
    assert ranked_roundtrip.iloc[0]["method"] == "UMAP"


def test_velocity_fields(linear_data):
    X = linear_data
    X_emb = X

    V_emb = compute_velocity_fields(X, X_emb, delta_t=1, n_neighbors=5)

    V_valid = V_emb[1:-2]
    mean_v = np.mean(V_valid, axis=0)

    # Target is [1, 1, 1, 1, 1] because all coords increase linearly
    target_dir = np.ones(5) / np.linalg.norm(np.ones(5))
    calc_dir = mean_v / np.linalg.norm(mean_v)

    dot_prod = np.dot(target_dir, calc_dir)
    assert dot_prod > 0.9

    # 1. Multi-group (independent sequences)
    X_mg = np.array(
        [
            [1.0],
            [2.1],
            [3.2],  # Group 0: Increasing
            [10.0],
            [8.9],
            [7.8],  # Group 1: Decreasing
        ]
    )
    groups = np.array([0, 0, 0, 1, 1, 1])
    V_mg = compute_velocity_fields(X_mg, X_mg, n_neighbors=2, groups=groups)
    assert V_mg[0, 0] > 0
    assert V_mg[3, 0] < 0
    assert V_mg[2, 0] == 0  # Last in group 0

    # 2. Timed sequence (scrambled order + scaling)
    X_time = np.array([[1.0], [2.0], [3.0]])
    times = np.array([1, 2, 0])  # 3.0(t0) -> 1.0(t1) -> 2.0(t2)
    V_t = compute_velocity_fields(X_time, X_time, n_neighbors=1, times=times)
    assert V_t[2, 0] < 0  # 3.0 -> 1.0
    assert V_t[0, 0] > 0  # 1.0 -> 2.0

    # 3. Time sorting within groups
    X_mg_t = np.array([[1.0], [2.0], [3.0], [4.0]])
    mg_groups = np.array([0, 0, 1, 1])
    mg_times = np.array([2, 1, 10, 5])  # Scrambled within groups
    V_mg_t = compute_velocity_fields(
        X_mg_t, X_mg_t, n_neighbors=1, groups=mg_groups, times=mg_times
    )
    assert V_mg_t.shape == (4, 1)


def test_velocity_guardrails():
    """
    Verify that velocity computation raises ValueError for invalid params
    """
    X = np.random.rand(10, 5)
    X_emb = np.random.rand(10, 2)

    # n_samples < 2
    X_small = np.random.rand(1, 5)
    X_emb_small = np.random.rand(1, 2)
    with pytest.raises(ValueError, match="at least 2"):
        compute_velocity_fields(X_small, X_emb_small)

    # n_neighbors invalid
    with pytest.raises(ValueError, match="n_neighbors must be > 0"):
        compute_velocity_fields(X, X_emb, n_neighbors=0)

    # delta_t invalid
    with pytest.raises(ValueError, match="delta_t must be > 0"):
        compute_velocity_fields(X, X_emb, delta_t=0, n_neighbors=5)

    with pytest.raises(ValueError, match="same number of samples"):
        compute_velocity_fields(X, X_emb[:5], n_neighbors=5)

    # n_neighbors invalid
    with pytest.raises(ValueError, match="less than n_samples"):
        compute_velocity_fields(X, X_emb, n_neighbors=10)

    # Misaligned inputs
    with pytest.raises(ValueError, match="same number of samples"):
        compute_velocity_fields(X, X_emb, n_neighbors=5, groups=np.array([0, 1]))
    with pytest.raises(ValueError, match="same number of samples"):
        compute_velocity_fields(X, X_emb, n_neighbors=5, times=np.array([0, 1]))

    with pytest.raises(ValueError, match="strictly increasing"):
        compute_velocity_fields(X, X_emb, n_neighbors=5, times=np.zeros(10))

    # Input dimensionality
    with pytest.raises(ValueError, match="2D array"):
        compute_velocity_fields(X[:, 0], X_emb)
    with pytest.raises(ValueError, match="2D array"):
        compute_velocity_fields(X, X_emb[:, 0])

    # Shape checks
    with pytest.raises(ValueError, match="sigma must be > 0"):
        compute_velocity_fields(X, X_emb, n_neighbors=5, sigma=0.0)
    with pytest.raises(ValueError, match="1D array"):
        compute_velocity_fields(X, X_emb, n_neighbors=5, groups=X)
    with pytest.raises(ValueError, match="1D array"):
        compute_velocity_fields(X, X_emb, n_neighbors=5, times=X)
    with pytest.raises(ValueError, match="at least 2"):
        compute_velocity_fields(X[:1], X_emb[:1])
    with pytest.raises(ValueError, match="less than n_samples"):
        compute_velocity_fields(X, X_emb, delta_t=10, n_neighbors=5)


def test_velocity_pathological_cases():
    """Verify behavior on singular or duplicate data."""
    # 1. Zero velocity (all identical points)
    X = np.zeros((5, 2))
    V = compute_velocity_fields(X, X, n_neighbors=2)
    assert np.all(V == 0)

    # 2. Small groups (smaller than delta_t)
    X_small = np.random.rand(5, 2)
    groups = np.array([0, 1, 2, 3, 4])
    V_small = compute_velocity_fields(X_small, X_small, n_neighbors=2, groups=groups)
    assert np.all(V_small == 0)

    # 3. Duplicate neighbors (forces 'valid' mask branch)
    X_dupe = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0]])
    groups = np.array([0, 0, 1, 1, 1])
    V_dupe = compute_velocity_fields(X_dupe, X_dupe, n_neighbors=2, groups=groups)
    assert V_dupe.shape == (5, 2)

    # 4. Underflow probs (zero_probs_sum branch)
    X_under = np.array([[0.0], [1.0], [2.0]])
    with np.errstate(over="ignore", invalid="ignore"):
        V_under = compute_velocity_fields(X_under, X_under, n_neighbors=1, sigma=1e-10)
    assert V_under.shape == (3, 1)

    # 5. All neighbors invalid
    X_patho = np.array([[0.0], [0.0], [0.0], [1.0]])
    V_patho = compute_velocity_fields(X_patho, X_patho, delta_t=2, n_neighbors=2)
    assert V_patho[1, 0] == 0


def test_moving_average():
    x = np.array([1, 2, 3, 4, 5])
    # Window 3: [2, 3, 4]
    smoothed = moving_average(x, 3)
    np.testing.assert_allclose(smoothed, [2, 3, 4])

    # Window 1: same
    smoothed = moving_average(x, 1)
    np.testing.assert_array_equal(smoothed, x)


def test_moving_average_guardrails():
    x = np.array([1, 2, 3])

    with pytest.raises(ValueError, match="1D array"):
        moving_average(np.eye(2), 2)

    with pytest.raises(ValueError, match="positive integer"):
        moving_average(x, 0)

    with pytest.raises(ValueError, match="larger than the input length"):
        moving_average(x, 4)


def test_trajectory_acceleration_linear_zero():
    t = np.linspace(0, 10, 11)
    traj = np.stack([t, np.zeros_like(t)], axis=1)

    acc = trajectory_acceleration(traj, dt=1.0)
    np.testing.assert_allclose(acc, 0.0, atol=1e-8)


def test_trajectory_speed_linear():
    # Linear motion along x: speed should be constant 1.0
    t = np.linspace(0, 10, 11)  # 0, 1, ..., 10
    traj = np.zeros((11, 2))
    traj[:, 0] = t  # x = t, y = 0

    sp = trajectory_speed(traj, dt=1.0)

    # Speed is dx/dt = 1
    expected = np.ones(11)
    np.testing.assert_allclose(sp, expected, atol=1e-5)


def test_trajectory_speed_circle():
    # Circular motion: x=cos(t), y=sin(t)
    R = 2.0
    w = 1.0
    t = np.linspace(0, 2 * np.pi, 100)
    dt = t[1] - t[0]

    traj = np.stack([R * np.cos(w * t), R * np.sin(w * t)], axis=1)

    sp = trajectory_speed(traj, dt=dt)

    # Theoretical speed R*w = 2.0
    np.testing.assert_allclose(sp[:-1], 2.0, rtol=1e-2)


def test_trajectory_curvature_circle():
    # Curvature of circle radius R is 1/R
    R = 4.0
    t = np.linspace(0, 2 * np.pi, 1000)
    traj = np.stack([R * np.cos(t), R * np.sin(t)], axis=1)  # (1000, 2)

    k = trajectory_curvature(traj)

    k_center = k[10:-10]
    np.testing.assert_allclose(k_center, 1 / R, rtol=1e-2)


def test_trajectory_curvature_line():
    t = np.linspace(0, 10, 100)
    traj = np.stack([t, t], axis=1)

    k = trajectory_curvature(traj)
    np.testing.assert_allclose(k[10:-10], 0, atol=1e-5)


def test_curvature_is_nan_at_a_zero_length_step():
    # the repeated point gives a zero-length step 1 -> 2, whose direction, and
    # so the angles at points 1 and 2, are undefined
    traj = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]])
    curvature = trajectory_curvature(traj, method="cosine")
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(curvature)), [0, 1])
    assert curvature[2] == pytest.approx((np.pi / 4) / 1.0)
    # the turning angle is the same undefined angle: a pause is not straight
    angles = trajectory_turning_angle(traj)
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(angles)), [0, 1])
    assert angles[2] == pytest.approx(np.pi / 4)


@pytest.mark.parametrize("radius", [1.0, 2.0])
def test_gradient_curvature_does_not_depend_on_speed(radius):
    # a slow path: about 1e-3 per sample, so |v|^3 is about 1e-9
    t = np.linspace(0, 2 * np.pi, 6000)
    circle = radius * np.stack([np.cos(t), np.sin(t)], axis=1)
    curvature = trajectory_curvature(circle, method="gradient")
    # np.gradient is one-sided at the ends, which bends the two outer samples
    np.testing.assert_allclose(curvature[2:-2], 1 / radius, rtol=1e-3)


def test_gradient_curvature_is_nan_only_where_the_path_stops():
    # three equal points: the central velocity at the middle one is zero
    traj = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [2.0, 0.0],
            [2.0, 0.0],
            [3.0, 1.0],
            [4.0, 1.0],
        ]
    )
    curvature = trajectory_curvature(traj, method="gradient")
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(curvature)), [3])


def test_score_and_trajectory_result_agree_on_a_stationary_point():
    from coco_pipe.dim_reduction.evaluation import TrajectoryResult

    traj = np.cumsum(np.random.default_rng(0).normal(size=(4, 12, 2)), axis=1)
    traj[0, 6] = traj[0, 5]  # one repeated point in the first trajectory
    metrics = evaluate_embedding(traj, metrics=["trajectory_curvature"])["metrics"]
    assert np.isnan(metrics["trajectory_curvature_mean"])
    per_trial = TrajectoryResult(traj, np.arange(12), ["s"] * 4, list("aabb"))
    values = per_trial.get_per_trial_scalars().query("metric == 'mean_curvature'")
    assert values["value"].isna().tolist() == [True, False, False, False]


def test_trajectory_path_length_displacement_and_tortuosity():
    traj = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])

    total_length = trajectory_path_length(traj)
    cumulative_length = trajectory_path_length(traj, cumulative=True)
    displacement = trajectory_displacement(traj)
    tortuosity = trajectory_tortuosity(traj)

    np.testing.assert_allclose(total_length, 2.0)
    np.testing.assert_allclose(cumulative_length, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(displacement, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(tortuosity, 1.0)

    closed_loop = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    assert np.isinf(trajectory_tortuosity(closed_loop))


def test_trajectory_turning_angle_right_angle():
    traj = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    angles = trajectory_turning_angle(traj)
    np.testing.assert_allclose(angles, np.pi / 2.0, atol=1e-8)


def test_trajectory_separation():
    # Two groups: A and B
    n_trials = 4
    n_times = 10
    n_dims = 2

    traj = np.zeros((n_trials, n_times, n_dims))
    labels = np.array(["A", "A", "B", "B"])

    # A: x=0, y=t
    traj[0, :, 1] = np.arange(n_times)
    traj[1, :, 1] = np.arange(n_times)

    # B: x=2, y=t
    traj[2, :, 0] = 2.0
    traj[2, :, 1] = np.arange(n_times)
    traj[3, :, 0] = 2.0
    traj[3, :, 1] = np.arange(n_times)

    sep = trajectory_separation(traj, labels, method="centroid")

    assert ("A", "B") in sep or ("B", "A") in sep
    dist = sep.get(("A", "B"), sep.get(("B", "A")))

    np.testing.assert_allclose(dist, 2.0, atol=1e-5)


def test_trajectory_dispersion_and_within_between_ratio():
    n_times = 6
    t = np.arange(n_times, dtype=float)
    traj = np.zeros((4, n_times, 2))
    labels = np.array(["A", "A", "B", "B"])

    traj[0, :, 0] = -1.0
    traj[1, :, 0] = 0.0
    traj[2, :, 0] = 2.0
    traj[3, :, 0] = 3.0
    traj[:, :, 1] = t

    global_dispersion = trajectory_dispersion(traj)
    labeled_dispersion = trajectory_dispersion(traj, labels)
    ratio = trajectory_separation(traj, labels, method="within_between_ratio")

    assert global_dispersion.shape == (n_times,)
    np.testing.assert_allclose(labeled_dispersion["A"], 0.5)
    np.testing.assert_allclose(labeled_dispersion["B"], 0.5)
    np.testing.assert_allclose(ratio[("A", "B")], 3.0, atol=1e-6)


def test_distributional_mahalanobis_and_margin_separation():
    n_times = 5
    traj = np.zeros((4, n_times, 2))
    labels = np.array(["A", "A", "B", "B"])

    traj[0, :, 0] = -1.0
    traj[1, :, 0] = 0.0
    traj[2, :, 0] = 2.0
    traj[3, :, 0] = 3.0

    energy = trajectory_separation(traj, labels, method="distributional")
    mahal = trajectory_separation(traj, labels, method="mahalanobis")
    margin = trajectory_separation(traj, labels, method="margin", agg="median")

    np.testing.assert_allclose(energy[("A", "B")], 5.0, atol=1e-6)
    np.testing.assert_allclose(mahal[("A", "B")], np.sqrt(18.0), atol=1e-4)
    np.testing.assert_allclose(margin[("A", "B")], 1.5, atol=1e-6)


def test_trajectory_separation_method_variants():
    traj = np.zeros((4, 4, 2))
    labels = np.array(["A", "A", "B", "B"])
    traj[2:, :, 0] = 2.0

    centroid_default = trajectory_separation(traj, labels)
    centroid = trajectory_separation(traj, labels, method="centroid")
    ratio = trajectory_separation(traj, labels, method="within_between_ratio")
    mahal = trajectory_separation(traj, labels, method="mahalanobis")
    dist = trajectory_separation(traj, labels, method="distributional")
    margin = trajectory_separation(traj, labels, method="margin")

    np.testing.assert_allclose(
        centroid[("A", "B")],
        centroid_default[("A", "B")],
    )
    assert ratio[("A", "B")].shape == (4,)
    assert mahal[("A", "B")].shape == (4,)
    assert dist[("A", "B")].shape == (4,)
    assert margin[("A", "B")].shape == (4,)


def test_trajectory_geometry_guardrails():
    """Verify generic trajectory guardrails from geometry.py."""
    # 1. 1D trajectory (ndim < 2)
    with pytest.raises(ValueError, match="at least 2D"):
        trajectory_speed(np.zeros(5))

    # 2. Acceleration dt=0
    traj_ok = np.zeros((5, 2))
    with pytest.raises(ValueError, match="`dt` must be > 0"):
        trajectory_acceleration(traj_ok, dt=0.0)

    # 3. Label dimensionality
    traj_3d = np.zeros((2, 5, 2))
    with pytest.raises(ValueError, match="shape"):
        # The code checks dim != 3 for trial-wise
        trajectory_separation(np.zeros((2, 2)), np.array(["A", "B"]))

    with pytest.raises(ValueError, match="1D array"):
        trajectory_separation(traj_3d, np.zeros((2, 2)))

    with pytest.raises(ValueError, match="one entry per trial"):
        trajectory_separation(traj_3d, np.array(["A"]))

    with pytest.raises(ValueError, match="unique labels"):
        trajectory_separation(traj_3d, np.array(["A", "A"]))

    # 4. Unknown methods/metrics
    with pytest.raises(ValueError, match="Unsupported separation method"):
        trajectory_separation(traj_3d, np.array(["A", "B"]), method="unknown")

    with pytest.raises(ValueError, match="Only metric='energy'"):
        trajectory_separation(
            traj_3d, np.array(["A", "B"]), method="distributional", metric="cosine"
        )
    with pytest.raises(ValueError, match="must be either 'median' or 'mean'"):
        trajectory_separation(traj_3d, np.array(["A", "B"]), method="margin", agg="max")

    with pytest.raises(ValueError, match="at least 2 time points"):
        trajectory_speed(np.zeros((1, 2)))
    with pytest.raises(ValueError, match="`dt` must be > 0"):
        trajectory_speed(traj_ok, dt=-1.0)


def test_feature_importance():
    X, _y = make_blobs(n_samples=100, centers=2, n_features=2, random_state=42)
    X[:, 1] = np.random.randn(100)

    model = DimReduction("PCA", n_components=1)
    X_emb = model.fit_transform(X)
    scores = perturbation_importance(model, X, ["Signal", "Noise"], X_emb)

    assert scores["Signal"] > scores["Noise"]


@pytest.fixture
def sample_data():
    """Create a simple case where we know the ranks."""
    # 5 points on a line
    X = np.array([[0], [1], [2], [3], [4]])
    # Embedding preserves order exactly
    X_emb = np.array([[0], [2], [4], [6], [8]])
    return X, X_emb


def test_perfect_embedding(sample_data):
    """If embedding preserves order perfectly, Q should be diagonal."""
    X, X_emb = sample_data
    Q = compute_coranking_matrix(X, X_emb)

    n = X.shape[0]
    assert Q.shape == (n - 1, n - 1)

    # Trustworthiness and Continuity should be 1.0 for all valid k
    max_valid_k = (2 * n - 2) // 3
    for k in range(1, max_valid_k + 1):
        t = trustworthiness(Q, k)
        c = continuity(Q, k)
        assert np.isclose(t, 1.0)
        assert np.isclose(c, 1.0)


def test_imperfect_embedding():
    """Create a case with known errors."""
    # High: 0-1-2
    X = np.array([[0], [1], [2]])

    # Low: 0-2-1 (2 and 1 swapped)
    X_emb = np.array([[0], [2], [1]])

    Q = compute_coranking_matrix(X, X_emb)

    # We expect < 1.0
    t = trustworthiness(Q, k=1)
    c = continuity(Q, k=1)

    assert t < 1.0 or c < 1.0


def test_metrics_consistency():
    """Ensure vectorization doesn't break logic on random data."""
    rng = np.random.RandomState(42)
    X = rng.rand(20, 5)
    X_emb = rng.rand(20, 2)

    Q = compute_coranking_matrix(X, X_emb)

    t_5 = trustworthiness(Q, k=5)
    c_5 = continuity(Q, k=5)

    assert 0 <= t_5 <= 1.0
    assert 0 <= c_5 <= 1.0


def test_coranking_bias():
    """Verify that co-ranking matrix excludes self-neighbors"""
    # Create 5 orthogonal points (distance matrix will have diag 0, others sqrt(2))
    X = np.eye(5)
    X_emb = np.eye(5)[:, :2]

    # compute_coranking_matrix is imported above
    Q = compute_coranking_matrix(X, X_emb)

    # n=5, so Q should be (n-1) x (n-1) = 4x4
    assert Q.shape == (4, 4)
    # The total count in Q should be n * (n-1) = 5 * 4 = 20
    assert np.sum(Q) == 20


def test_metrics_pathological_data():
    """Verify behavior on pathological (constant/singular) data."""
    # Constant data: all distances are zero
    X = np.zeros((10, 5))
    X_emb = np.zeros((10, 2))

    Q = compute_coranking_matrix(X, X_emb)
    # With all distances zero, ranks might be arbitrary but should not crash
    assert Q.shape == (9, 9)
    assert np.sum(Q) == 90

    # These should not crash but will raise ValueError now because of the guardrails
    # if k is valid but here we use valid k.
    t = trustworthiness(Q, k=3)
    assert isinstance(t, float)


def test_trustworthiness_edge_cases():
    """Test trustworthy edge cases including small N."""
    # Q matrix for N=5
    # perfect matching
    Q = np.diag([1] * 4)

    # 1. Largest valid small-N neighborhood
    t = trustworthiness(Q, k=2)
    assert t == 1.0

    # 2. Smaller valid neighborhood
    t_small = trustworthiness(Q, k=1)
    assert t_small == 1.0

    with pytest.raises(ValueError, match="normalization term must stay positive"):
        trustworthiness(Q, k=3)


def test_continuity_edge_cases():
    """Test continuity edge cases."""
    Q = np.diag([1] * 4)

    # 1. Largest valid small-N neighborhood
    c = continuity(Q, k=2)
    assert c == 1.0

    # 2. Smaller valid neighborhood
    c_small = continuity(Q, k=1)
    assert c_small == 1.0

    with pytest.raises(ValueError, match="normalization term must stay positive"):
        continuity(Q, k=3)


def test_lcmc_edge_cases():
    """Test LCMC edge cases."""
    Q = np.diag([1] * 4)
    Q[3, 0] = 1.0  # Add some overlap noise if needed, but diag is fine

    # k >= n-1
    l_score = lcmc(Q, k=3)
    assert isinstance(l_score, float)

    # Normal case
    l_norm = lcmc(Q, k=2)
    assert isinstance(l_norm, float)


def test_mrre_edge_cases():
    """Test MRRE edge cases."""
    Q = np.diag([1] * 4)  # N=5

    # MRRE calculation involves H_k normalization
    m_int, m_ext = compute_mrre(Q, k=2)
    assert isinstance(m_int, float)
    assert m_ext == 0.0  # Perfect embedding has 0 error


def test_shepard_diagram_data():
    """Test shepard diagram data generation."""
    X = np.random.rand(10, 5)
    X_emb = np.random.rand(10, 2)

    # 1. Full sample (N <= sample_size)
    d_orig, d_emb = shepard_diagram_data(X, X_emb, sample_size=20)
    assert len(d_orig) == 45  # 10*9/2
    assert len(d_emb) == 45

    # 2. Subsample (N > sample_size)
    d_orig_sub, _d_emb_sub = shepard_diagram_data(X, X_emb, sample_size=5)
    assert len(d_orig_sub) == 10  # 5*4/2


def test_reproducibility_shepard_sampling():
    """Verify that shepard_diagram_data is reproducible with random_state."""
    X = np.random.rand(50, 10)
    X_emb = np.random.rand(50, 2)

    # Subsample to a small number
    size = 10
    d1_orig, d1_emb = shepard_diagram_data(X, X_emb, sample_size=size, random_state=42)
    d2_orig, d2_emb = shepard_diagram_data(X, X_emb, sample_size=size, random_state=42)
    d3_orig, _d3_emb = shepard_diagram_data(X, X_emb, sample_size=size, random_state=43)

    assert np.allclose(d1_orig, d2_orig)
    assert np.allclose(d1_emb, d2_emb)
    assert not np.allclose(d1_orig, d3_orig)


def test_metric_guardrails():
    X = np.random.rand(10, 2)
    X_emb = np.random.rand(10, 2)
    Q = compute_coranking_matrix(X, X_emb)

    with pytest.raises(ValueError, match="must be > 0"):
        trustworthiness(Q, k=0)
    with pytest.raises(ValueError, match="must be > 0"):
        continuity(Q, k=-1)
    with pytest.raises(ValueError, match="must be less than n_samples - 1"):
        trustworthiness(Q, k=9)

    small_Q = np.diag([1] * 4)
    with pytest.raises(ValueError, match="normalization term must stay positive"):
        trustworthiness(small_Q, k=3)
    with pytest.raises(ValueError, match="normalization term must stay positive"):
        continuity(small_Q, k=3)

    with pytest.raises(ValueError, match="same number of samples"):
        compute_coranking_matrix(X, np.random.rand(9, 2))
    with pytest.raises(ValueError, match="2D array"):
        compute_coranking_matrix(X[:, 0], X_emb)
    with pytest.raises(ValueError, match="`X_emb` must be a 2D array"):
        compute_coranking_matrix(X, X_emb[:, 0])
    with pytest.raises(ValueError, match="At least 2 samples"):
        compute_coranking_matrix(X[:1], X_emb[:1])

    with pytest.raises(ValueError, match="must be an integer"):
        trustworthiness(Q, k=0.5)
    with pytest.raises(ValueError, match="square 2D co-ranking matrix"):
        trustworthiness(np.zeros((4, 3)), k=1)

    with pytest.raises(ValueError, match="greater than 1"):
        shepard_diagram_data(X, X_emb, sample_size=1)
    with pytest.raises(ValueError, match="same number of samples"):
        shepard_diagram_data(X, np.random.rand(9, 2))
    with pytest.raises(ValueError, match="must be an integer"):
        shepard_diagram_data(X, X_emb, sample_size=0.5)

    # 5. Internal scale function
    from coco_pipe.dim_reduction.evaluation.metrics import _trust_continuity_scale

    with pytest.raises(ValueError, match="normalization term must stay positive"):
        _trust_continuity_scale(5, 3, "test")


def test_method_selector_collects_scored_reducers():
    """Test collection of already-scored reducers."""
    X = np.random.rand(50, 10).astype(np.float32)
    sweep_metrics = [
        "trustworthiness",
        "continuity",
        "lcmc",
        "mrre_intrusion",
        "mrre_extrusion",
        "mrre_total",
    ]

    pca = DimReduction("PCA", n_components=2)
    isomap = DimReduction("Isomap", n_components=2, n_neighbors=5)

    for reducer in (pca, isomap):
        reducer.fit_transform(X)
        reducer.score(
            reducer.transform(X), X=X, metrics=sweep_metrics, k_values=[5, 10]
        )

    selector = MethodSelector([pca, isomap]).collect()

    metrics_df = selector.to_frame()
    assert {"PCA", "Isomap"} <= set(metrics_df["method"])

    # Check tidy results structure
    res_pca = metrics_df[
        (metrics_df["method"] == "PCA") & (metrics_df["metric"] == "trustworthiness")
    ]
    assert len(res_pca) == 2  # 2 k values
    ranked = selector.rank_methods(selection_metric="trustworthiness")
    assert not ranked.empty


def test_method_selector_single_method():
    """Test with single method dict to ensure key handling works."""
    X = np.random.rand(20, 5)
    sweep_metrics = [
        "trustworthiness",
        "continuity",
        "lcmc",
        "mrre_intrusion",
        "mrre_extrusion",
        "mrre_total",
    ]
    reducer = DimReduction("PCA", n_components=2)
    reducer.fit_transform(X)
    reducer.score(reducer.transform(X), X=X, metrics=sweep_metrics, k_values=[5])
    reducers = {"PCA": reducer}

    selector = MethodSelector(reducers).collect()

    metrics_df = selector.to_frame()
    res_pca = metrics_df[
        (metrics_df["method"] == "PCA") & (metrics_df["metric"] == "trustworthiness")
    ]
    assert len(res_pca) == 1


def test_evaluation_plot(data):
    """Test plotting of selector metric records through plot_metrics."""
    import matplotlib.pyplot as plt

    selector = MethodSelector([])
    selector.metric_records_ = [
        {
            "method": "PCA",
            "metric": "trustworthiness",
            "value": 0.9,
            "scope": "global",
            "scope_value": "global",
        },
        {
            "method": "PCA",
            "metric": "trustworthiness",
            "value": 0.8,
            "scope": "global",
            "scope_value": "global",
        },
        {
            "method": "UMAP",
            "metric": "trustworthiness",
            "value": 0.95,
            "scope": "global",
            "scope_value": "global",
        },
        {
            "method": "UMAP",
            "metric": "trustworthiness",
            "value": 0.85,
            "scope": "global",
            "scope_value": "global",
        },
    ]

    fig, _ax = plot_metrics(selector, metric="trustworthiness")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_dimreduction_score_respects_metric_selection():
    X = np.random.rand(30, 6)
    reducer = DimReduction("PCA", n_components=2)
    reducer.fit_transform(X)

    payload = reducer.score(reducer.transform(X), X=X, metrics=["trustworthiness"])

    assert set(payload["metrics"]) == {"trustworthiness"}
    assert "coranking_matrix_" in payload["diagnostics"]
    assert "shepard_distances_" not in payload["diagnostics"]


def _coranking_metrics():
    """The dense co-ranking metrics that the row cap protects."""
    return ["trustworthiness", "continuity", "lcmc", "mrre_total"]


def test_coranking_subsample_caps_matrix_size():
    # Above the cap, the co-ranking matrix is (m-1, m-1) in the SUBSAMPLE size m,
    # not (n-1, n-1) -- this is the epoch-granularity OOM guard.
    rng = np.random.default_rng(0)
    n, cap = 400, 50
    X = rng.standard_normal((n, 6))
    X_emb = X[:, :2] + 0.01 * rng.standard_normal((n, 2))

    payload = evaluate_embedding(
        X_emb, X=X, metrics=_coranking_metrics(), max_eval_samples=cap
    )
    Q = payload["diagnostics"]["coranking_matrix_"]
    assert Q.shape == (cap - 1, cap - 1)
    # Metrics stay valid estimates in their expected ranges.
    assert 0.0 <= payload["metrics"]["trustworthiness"] <= 1.0
    assert 0.0 <= payload["metrics"]["continuity"] <= 1.0
    assert np.isfinite(payload["metrics"]["mrre_total"])


def test_coranking_no_subsample_below_cap():
    # At or below the cap, the full matrix is used (no behavioral change).
    rng = np.random.default_rng(1)
    n = 40
    X = rng.standard_normal((n, 5))
    X_emb = X[:, :2]

    payload = evaluate_embedding(
        X_emb, X=X, metrics=["trustworthiness"], max_eval_samples=100
    )
    assert payload["diagnostics"]["coranking_matrix_"].shape == (n - 1, n - 1)


def test_coranking_subsample_disabled_with_none():
    # max_eval_samples=None restores exact full-N behaviour.
    rng = np.random.default_rng(2)
    n = 120
    X = rng.standard_normal((n, 5))
    X_emb = X[:, :2]

    payload = evaluate_embedding(
        X_emb, X=X, metrics=["trustworthiness"], max_eval_samples=None
    )
    assert payload["diagnostics"]["coranking_matrix_"].shape == (n - 1, n - 1)


def test_coranking_subsample_is_deterministic_in_random_state():
    # A fixed random_state makes the subsample -- and therefore the metric --
    # reproducible.
    rng = np.random.default_rng(3)
    n, cap = 300, 60
    X = rng.standard_normal((n, 6))
    X_emb = X[:, :2] + 0.05 * rng.standard_normal((n, 2))

    kwargs = {
        "metrics": ["trustworthiness"],
        "max_eval_samples": cap,
        "random_state": 7,
    }
    first = evaluate_embedding(X_emb, X=X, **kwargs)["metrics"]["trustworthiness"]
    second = evaluate_embedding(X_emb, X=X, **kwargs)["metrics"]["trustworthiness"]
    assert first == second


def test_score_applies_default_coranking_cap():
    # The fit path (DimReduction.score) inherits the default cap, so a large
    # embedding still produces a bounded co-ranking matrix without opting in.
    rng = np.random.default_rng(4)
    n = DEFAULT_MAX_CORANKING_SAMPLES + 500
    X = rng.standard_normal((n, 5))
    reducer = DimReduction("PCA", n_components=2)
    embedding = reducer.fit_transform(X)

    payload = reducer.score(embedding, X=X, metrics=["trustworthiness"])
    Q = payload["diagnostics"]["coranking_matrix_"]
    assert Q.shape == (
        DEFAULT_MAX_CORANKING_SAMPLES - 1,
        DEFAULT_MAX_CORANKING_SAMPLES - 1,
    )


def test_method_selector_best_method_uses_primary_metric():
    selector = MethodSelector([])
    selector.metric_records_ = [
        {
            "method": "PCA",
            "metric": "trustworthiness",
            "value": 0.9,
            "scope": "k",
            "scope_value": 5,
        },
        {
            "method": "UMAP",
            "metric": "trustworthiness",
            "value": 0.95,
            "scope": "k",
            "scope_value": 5,
        },
        {
            "method": "PCA",
            "metric": "continuity",
            "value": 0.93,
            "scope": "k",
            "scope_value": 5,
        },
        {
            "method": "UMAP",
            "metric": "continuity",
            "value": 0.92,
            "scope": "k",
            "scope_value": 5,
        },
    ]

    ranked = selector.rank_methods(
        selection_metric="trustworthiness",
        selection_k=5,
        tie_breakers=["continuity"],
    )

    assert list(ranked["method"]) == ["UMAP", "PCA"]
    assert ranked.iloc[0]["method"] == "UMAP"


def test_method_selector_rejects_unsupported_ranking_metric():
    selector = MethodSelector([])
    selector.metric_records_ = [
        {
            "method": "PCA",
            "metric": "trajectory_speed_mean",
            "value": 1.0,
            "scope": "global",
            "scope_value": "global",
        }
    ]

    with pytest.raises(ValueError, match="Unsupported selection metric"):
        selector.rank_methods(selection_metric="trajectory_speed_mean")


def test_evaluate_embedding_trajectory_orchestration():
    """Test trajectory orchestration in evaluate_embedding."""
    from coco_pipe.dim_reduction.evaluation.core import evaluate_embedding

    # 3 trajectories, 10 timepoints, 2 dimensions
    traj = np.random.rand(3, 10, 2)
    labels = np.array([0, 1, 0])
    times = np.arange(10)

    payload = evaluate_embedding(
        X_emb=traj,
        method_name="TrajectoryMethod",
        labels=labels,
        times=times,
        quality_metadata={"source": "synthetic"},
    )

    assert "metrics" in payload
    metrics = payload["metrics"]
    assert "trajectory_speed_mean" in metrics
    assert "trajectory_separation_auc::0::1" in metrics
    assert payload["metadata"]["trajectory_count"] == 3
    assert payload["metadata"]["source"] == "synthetic"

    # Test with metric selection
    payload_sub = evaluate_embedding(
        X_emb=traj,
        metrics=["trajectory_speed", "trajectory_separation"],
        labels=labels,
    )
    assert "trajectory_speed_mean" in payload_sub["metrics"]
    assert "trajectory_curvature_mean" not in payload_sub["metrics"]

    # Test separation AUC integration with/without times
    payload_no_times = evaluate_embedding(X_emb=traj, labels=labels)
    assert "trajectory_separation_auc::0::1" in payload_no_times["metrics"]


def test_evaluate_embedding_errors():
    X_emb = np.random.rand(10, 2)
    with pytest.raises(TypeError, match="metadata must be a dictionary"):
        evaluate_embedding(X_emb, quality_metadata="not-a-dict")
    with pytest.raises(TypeError, match="diagnostics must be a dictionary"):
        evaluate_embedding(X_emb, diagnostics="not-a-dict")
    with pytest.raises(ValueError, match="Original data `X` is required"):
        evaluate_embedding(X_emb, metrics=["trustworthiness"])
    with pytest.raises(ValueError, match="matching sample counts"):
        evaluate_embedding(X_emb, X=np.random.rand(9, 2), metrics=["trustworthiness"])
    with pytest.raises(ValueError, match="must be either 2D or 3D"):
        evaluate_embedding(np.random.rand(2, 2, 2, 2))


def test_evaluate_embedding_skips_what_does_not_apply():
    X = np.random.rand(10, 5)
    X_emb = X[:, :2]

    def scored(**kwargs):
        return evaluate_embedding(X_emb, X=X, **kwargs)["metrics"]

    assert set(scored(metrics=["shepard_correlation"])) == {"shepard_correlation"}
    defaults = scored(metrics=None)
    assert "trustworthiness" in defaults
    assert SEPARATION_LOGREG_BALANCED_ACCURACY not in defaults
    # metrics of the other family, unknown names, and k outside 1..n/2 give nothing
    for kwargs in (
        {"metrics": ["trajectory_speed"]},
        {"metrics": ["invalid"]},
        {"metrics": ["trustworthiness"], "k_values": [0]},
        {"metrics": ["trustworthiness"], "k_values": [7]},
        {"metrics": ["trustworthiness"], "k_values": [15]},
    ):
        assert scored(**kwargs) == {}
    small = evaluate_embedding(
        np.random.rand(3, 2),
        X=np.random.rand(3, 5),
        metrics=["trustworthiness"],
        k_values=[2],
    )
    assert small["metrics"] == {} and small["records"] == []

    trajectories = np.random.rand(2, 5, 2)
    assert (
        evaluate_embedding(trajectories, metrics=["trustworthiness"])["metrics"] == {}
    )
    # acceleration needs three time points
    short = evaluate_embedding(np.random.rand(3, 2, 2))["metrics"]
    assert "trajectory_speed_mean" in short
    assert "trajectory_acceleration_mean" not in short
    # separation is still scored when `times` does not match the trajectory
    mismatched = evaluate_embedding(trajectories, labels=[0, 1], times=[0, 1, 2])
    assert "trajectory_separation_auc::0::1" in mismatched["metrics"]


def test_method_selector_errors():
    X = np.random.rand(10, 5)
    for reducers in (["not-a-reducer"], {"pca": "not a reducer"}):
        with pytest.raises(TypeError, match="only accepts scored DimReduction"):
            MethodSelector(reducers)

    unscored = DimReduction("PCA")
    with pytest.raises(ValueError, match="has no metric records"):
        MethodSelector([unscored]).collect()
    unscored.fit_transform(X)
    with pytest.raises(ValueError, match="has no metric records"):
        MethodSelector([unscored]).collect()

    empty = MethodSelector([])
    assert "method" in empty.to_frame().columns
    with pytest.raises(ValueError, match="No evaluation metrics available"):
        empty.rank_methods(selection_metric="trustworthiness")

    scored = DimReduction("PCA")
    scored.fit_transform(X)
    scored.score(
        scored.transform(X), X=X, metrics=["trustworthiness"], k_values=[5, 10]
    )
    selector = MethodSelector([scored]).collect()
    assert not selector.rank_methods(selection_metric="trustworthiness").empty
    for kwargs, match in [
        ({"tie_breakers": ["invalid"]}, "Unsupported tie-breaker"),
        ({"selection_metric": "continuity"}, "is not available"),
        ({"selection_k": 99}, "has no observations at k=99"),
    ]:
        with pytest.raises(ValueError, match=match):
            selector.rank_methods(**{"selection_metric": "trustworthiness", **kwargs})


@pytest.mark.parametrize(
    "func, expected",
    [
        pytest.param(
            trajectory_distance_from_center,
            [[2 / 3, 4 / 3, 2 / 3]],
            id="distance_from_center",
        ),
        pytest.param(trajectory_cohesion, [8 / 9], id="cohesion"),
        pytest.param(trajectory_intra_spread, [np.sqrt(8) / 9], id="intra_spread"),
    ],
)
def test_trajectory_geometry_scalar_metrics(func, expected):
    traj = np.array([[[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]]])
    np.testing.assert_allclose(func(traj), expected)


def test_trajectory_auc_speed():
    traj = np.array([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    auc = trajectory_auc_speed(traj, dt=1.0)
    np.testing.assert_allclose(auc, [1.0])

    time = np.array([0.0, 100.0, 200.0])
    auc_time = trajectory_auc_speed(traj, time=time)
    np.testing.assert_allclose(auc_time, [1.0])


# --- missing time points ------------------------------------------------------

_GAP = 3  # missing time point of the second trajectory


def _clean_and_gapped():
    walk = np.cumsum(np.random.default_rng(0).normal(size=(2, 7, 2)), axis=1)
    walk[1, _GAP] = np.nan
    return walk


@pytest.mark.parametrize(
    "func",
    [
        pytest.param(trajectory_path_length, id="path_length"),
        pytest.param(trajectory_tortuosity, id="tortuosity"),
        pytest.param(lambda tr: trajectory_auc_speed(tr, dt=1.0), id="auc_speed"),
        pytest.param(
            lambda tr: trajectory_auc_speed(tr, time=np.linspace(0, 0.6, 7)),
            id="auc_speed_time",
        ),
        pytest.param(trajectory_cohesion, id="cohesion"),
        pytest.param(trajectory_intra_spread, id="intra_spread"),
    ],
)
def test_a_missing_point_makes_the_trajectory_scalar_nan(func):
    traj = _clean_and_gapped()
    values = func(traj)
    assert np.isnan(values[1])
    # the gap does not leak into the other trajectory of the batch
    np.testing.assert_allclose(values[0], func(traj[:1])[0])
    assert np.isfinite(values[0])


def test_cumulative_path_length_is_nan_from_the_gap_on():
    cumulative = trajectory_path_length(_clean_and_gapped(), cumulative=True)[1]
    assert np.isfinite(cumulative[:_GAP]).all()
    assert np.isnan(cumulative[_GAP:]).all()


def test_local_geometry_is_nan_only_where_it_uses_the_gap():
    traj = _clean_and_gapped()
    # steps _GAP - 1 and _GAP touch the missing point
    speed = trajectory_speed(traj)[1, :-1]
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(speed)), [_GAP - 1, _GAP])
    # each angle uses two consecutive steps: angles _GAP - 2 to _GAP
    for angles in (
        trajectory_turning_angle(traj)[1],
        trajectory_curvature(traj, method="cosine")[1],
    ):
        np.testing.assert_array_equal(
            np.flatnonzero(np.isnan(angles)), [_GAP - 2, _GAP - 1, _GAP]
        )


@pytest.mark.parametrize("method", ["centroid", "mahalanobis"])
def test_separation_is_nan_at_a_missing_time_point(method):
    rng = np.random.default_rng(0)
    traj = rng.normal(size=(8, 5, 2)) + np.repeat([0.0, 3.0], 4)[:, None, None]
    traj[0, 2] = np.nan
    curve = trajectory_separation(traj, np.repeat([0, 1], 4), method=method)[(0, 1)]
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(curve)), [2])


@pytest.mark.parametrize(
    "call, match",
    [
        pytest.param(
            lambda: trajectory_jerk(np.zeros((1, 4, 2)), dt=0),
            "`dt` must be > 0.",
            id="jerk_dt",
        ),
        pytest.param(
            lambda: trajectory_speed(np.zeros((1, 4, 2)), time=np.zeros(3)),
            "must be a 1D array with length",
            id="speed_time_len",
        ),
        pytest.param(
            lambda: trajectory_speed(np.zeros((1, 4, 2)), time=np.zeros((4, 1))),
            "must be a 1D array with length",
            id="speed_time_2d",
        ),
        pytest.param(
            lambda: trajectory_auc_speed(np.zeros((1, 4, 2)), time=np.zeros(3)),
            "must be a 1D array with length",
            id="auc_time_len",
        ),
        pytest.param(
            lambda: trajectory_auc_speed(np.zeros((1, 4, 2)), time=np.zeros((4, 1))),
            "must be a 1D array with length",
            id="auc_time_2d",
        ),
        pytest.param(
            lambda: trajectory_auc_speed(np.zeros((1, 4, 2)), dt=0),
            "`dt` must be > 0.",
            id="auc_dt",
        ),
    ],
)
def test_geometry_error_paths(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def test_geometry_curvature_gradient():
    # Circular trajectory
    t = np.linspace(0, 2 * np.pi, 100)
    traj = np.stack([np.cos(t), np.sin(t)], axis=1)
    # The gradient method returns an array of the same shape as time
    curv = trajectory_curvature(traj, method="gradient")
    assert curv.shape == (100,)
    # Curvature of a unit circle is ~1 (might vary slightly at edges with np.gradient)
    assert np.allclose(curv[10:-10], 1.0, atol=0.1)


def test_mahalanobis_separation_matches_per_time_reference_with_nan():
    rng = np.random.default_rng(17)
    n_a, n_b, n_times, n_dims = 7, 9, 15, 4
    reg = 1e-5
    samples_a = rng.normal(size=(n_a, n_times, n_dims))
    samples_b = rng.normal(loc=1.5, scale=0.8, size=(n_b, n_times, n_dims))
    samples_a[2, 6, 1] = np.nan
    samples_b[4, 11, 3] = np.nan

    traj = np.concatenate([samples_a, samples_b], axis=0)
    labels = np.array(["A"] * n_a + ["B"] * n_b)
    got = trajectory_separation(traj, labels, method="mahalanobis", regularization=reg)[
        ("A", "B")
    ]

    expected = np.full(n_times, np.nan, dtype=float)
    dof = float(max(n_a + n_b - 2, 1))
    for t_idx in range(n_times):
        pa = samples_a[:, t_idx, :]
        pb = samples_b[:, t_idx, :]
        if np.isnan(pa).any() or np.isnan(pb).any():
            continue
        ma = np.mean(pa, axis=0)
        mb = np.mean(pb, axis=0)
        ca = pa - ma
        cb = pb - mb
        cov = (ca.T @ ca + cb.T @ cb) / dof + reg * np.eye(n_dims)
        diff = ma - mb
        expected[t_idx] = float(np.sqrt(max(diff @ np.linalg.pinv(cov) @ diff, 0.0)))

    np.testing.assert_array_equal(np.flatnonzero(np.isnan(got)), [6, 11])
    np.testing.assert_allclose(
        got[~np.isnan(got)], expected[~np.isnan(expected)], rtol=1e-11, atol=1e-11
    )


def test_smooth_trajectory_matches_gaussian_filter1d_at_sigma_over_dt():
    from scipy.ndimage import gaussian_filter1d

    from coco_pipe.dim_reduction import smooth_trajectory

    dt = 0.02
    times = np.arange(80, dtype=float) * dt
    rng = np.random.default_rng(1)
    traj = rng.normal(size=(3, times.size, 2))
    sigma = 0.06  # 3.0 samples

    expected = gaussian_filter1d(traj, sigma=sigma / dt, axis=-2, mode="nearest")
    np.testing.assert_allclose(
        smooth_trajectory(traj, sigma=sigma, time=times),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        smooth_trajectory(traj, sigma=sigma, dt=dt), expected, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(smooth_trajectory(traj, sigma=0.0, time=times), traj)


def test_smooth_trajectory_is_zero_phase_on_symmetric_pulse():
    from coco_pipe.dim_reduction import smooth_trajectory

    times = np.linspace(-2.0, 2.0, 201)  # dt = 0.02
    pulse = np.exp(-0.5 * (times / 0.25) ** 2)
    traj = np.stack([pulse, -pulse], axis=-1)[None]

    sm = smooth_trajectory(traj, sigma=0.06, time=times)
    assert times[int(np.argmax(sm[0, :, 0]))] == pytest.approx(0.0, abs=1e-12)
    assert times[int(np.argmin(sm[0, :, 1]))] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(("sigma_samples", "expected_radius"), [(2.0, 8), (2.2, 9)])
def test_smooth_trajectory_nan_spreads_only_within_kernel_reach(
    sigma_samples, expected_radius
):
    from coco_pipe.dim_reduction import smooth_trajectory

    dt = 0.02
    times = np.arange(100, dtype=float) * dt
    traj = np.ones((2, times.size, 2), dtype=float)
    gap_idx = 50
    # Default truncate=4.0 gives half-width int(4.0 * sigma / dt + 0.5)
    traj[1, gap_idx, 0] = np.nan

    sm = smooth_trajectory(traj, sigma=sigma_samples * dt, time=times)
    assert np.all(np.isfinite(sm[0]))
    assert np.all(np.isfinite(sm[1, :, 1]))
    expected_nan_idx = np.arange(
        gap_idx - expected_radius, gap_idx + expected_radius + 1
    )
    np.testing.assert_array_equal(
        np.flatnonzero(np.isnan(sm[1, :, 0])), expected_nan_idx
    )


def test_smooth_trajectory_rejects_invalid_time_or_sigma():
    from coco_pipe.dim_reduction import smooth_trajectory

    with pytest.raises(ValueError, match="at least two time points"):
        smooth_trajectory(np.ones((1, 2)), sigma=0.1, time=np.array([0.0]))
    with pytest.raises(ValueError, match="non-negative"):
        smooth_trajectory(np.ones((5, 2)), sigma=-0.1, dt=0.1)
    with pytest.raises(ValueError, match="`dt` must be finite and > 0"):
        smooth_trajectory(np.ones((5, 2)), sigma=0.1, dt=0.0)


def test_trajectory_turn_time_recovers_exact_1d_breakpoint():
    from coco_pipe.dim_reduction import trajectory_turn_time

    times = np.round(np.arange(0.0, 2.001, 0.01), 6)
    true_tau = 0.9
    y1 = (
        1.5
        + 2.0 * np.minimum(times - true_tau, 0.0)
        - 3.0 * np.maximum(times - true_tau, 0.0)
    )
    tau, details = trajectory_turn_time(
        y1[:, None], times, window=(0.2, 1.8), margin=0.2, step=0.05
    )
    assert float(tau) == pytest.approx(true_tau, abs=1e-9)
    assert float(details["r2"]) == pytest.approx(1.0, abs=1e-10)
    assert float(details["sse"]) == pytest.approx(0.0, abs=1e-10)
    assert float(details["turn_angle"]) == pytest.approx(np.pi, abs=1e-6)
    np.testing.assert_allclose(details["slope_before"], [2.0], atol=1e-9)
    np.testing.assert_allclose(details["slope_after"], [-3.0], atol=1e-9)


def test_trajectory_turn_time_recovers_multidim_angle_and_propagates_nan():
    from coco_pipe.dim_reduction import trajectory_turn_time

    times = np.round(np.arange(0.0, 2.001, 0.01), 6)
    true_tau = 1.1
    b1 = np.array([1.0, 0.0, 0.0, 0.0])
    b2 = np.array([0.0, 2.0, 0.0, 0.0])
    y4 = (
        np.minimum(times - true_tau, 0.0)[:, None] * b1
        + np.maximum(times - true_tau, 0.0)[:, None] * b2
    )
    batch = np.stack([y4, y4.copy()], axis=0)
    batch[1, 60, 0] = np.nan

    taus, details = trajectory_turn_time(
        batch, times, window=(0.2, 1.8), margin=0.2, step=0.05
    )
    assert taus.shape == (2,)
    assert taus[0] == pytest.approx(true_tau, abs=1e-9)
    assert details["turn_angle"][0] == pytest.approx(np.pi / 2.0, abs=1e-6)
    np.testing.assert_allclose(details["slope_before"][0], b1, atol=1e-9)
    np.testing.assert_allclose(details["slope_after"][0], b2, atol=1e-9)
    assert np.isnan(taus[1])
    assert np.isnan(details["r2"][1])


def test_match_components_hungarian_with_sign_and_rank_shifts():
    from coco_pipe.dim_reduction import match_components

    rng = np.random.default_rng(123)
    q_mat, _ = np.linalg.qr(rng.normal(size=(10, 6)))
    ref = q_mat.T  # (6, 10) orthonormal rows
    # Permute candidate so ref 0->0 (+), 1->2 (-), 2->1 (+), 3->4 (-)
    cand = np.stack([ref[0], ref[2], -ref[1], ref[5], -ref[3], ref[4]], axis=0)
    res = match_components(ref, cand, n_reference=4)

    np.testing.assert_array_equal(res["ref_indices"], [0, 1, 2, 3])
    np.testing.assert_array_equal(res["matched_indices"], [0, 2, 1, 4])
    np.testing.assert_array_equal(res["rank_shifts"], [0, 1, -1, 1])
    np.testing.assert_array_equal(res["signs"], [1.0, -1.0, 1.0, -1.0])
    np.testing.assert_allclose(res["abs_cosines"], np.ones(4), atol=1e-12)

    with pytest.raises(ValueError, match="non-zero"):
        match_components(np.zeros((2, 4)), cand[:2, :4])
    with pytest.raises(ValueError, match="`reference` must contain at least one"):
        match_components(np.empty((0, 4)), cand[:2, :4])


def _close(a, b):
    assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=True)


_EV_MU = np.array([1.0, 2.0, -1.0, 4.0])
_EV_BASIS = np.array(
    [[0.6, 0.8, 0, 0], [0, 0, 0.6, -0.8], [-0.8, 0.6, 0, 0], [0, 0, 0.8, 0.6]]
)


def test_projected_explained_variance_exact_ratios():
    w, orth = _EV_BASIS[:2], _EV_BASIS[2]
    X_2d = [_EV_MU + 3 * w[0] + 4 * orth, [np.nan, 0, 0, 0], [0, np.inf, 0, 0]]
    _close(projected_explained_variance(X_2d, w, _EV_MU), [0.36, 0.0])
    X_3d = np.tile([_EV_MU + 3 * w[0] + 4 * w[1], _EV_MU + 5 * orth], (2, 1, 1))
    _close(projected_explained_variance(X_3d, w, _EV_MU), [0.18, 0.32])
    for deg in (np.tile(_EV_MU, (3, 1)), np.full((2, 4), np.nan)):
        _close(projected_explained_variance(deg, w, _EV_MU), [np.nan, np.nan])


def test_projected_explained_variance_matches_pca():
    d = np.array([10.0, 6.0, 2.0, 1.0])[:, None] * _EV_BASIS
    X_tr = np.vstack([_EV_MU + d, _EV_MU - d])
    dr = DimReduction("PCA", n_components=2, svd_solver="covariance_eigh").fit(X_tr)
    ratios = projected_explained_variance(X_tr, dr.get_components(), X_tr.mean(0))
    _close(ratios, dr.get_diagnostics()["explained_variance_ratio_"])
    _close(ratios, [100 / 141, 36 / 141])


def _rot(c, s):
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def test_component_stability_rotations_and_rank_swap():
    ref = np.eye(3)
    c2 = np.diag([1.0, 1.0, -1.0]) @ _rot(0.9, np.sqrt(1.0 - 0.9**2))
    swap = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    pairs = [(ref, c) for c in (_rot(0.8, 0.6), _rot(0.96, -0.28), c2, swap)]
    res = component_stability(pairs)
    exp = [[0.8, 0.8, 1.0], [0.96, 0.96, 1.0], [0.9, 0.9, 1.0], [1.0, 1.0, 1.0]]
    _close(res["abs_cosines"], exp)
    assert_array_equal(res["matched_indices"], [[0, 1, 2]] * 3 + [[1, 2, 0]])
    assert_array_equal(res["rank_shifts"], [[0, 0, 0]] * 3 + [[1, 1, -2]])
    assert_array_equal(res["signs"], [[1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, -1, 1]])
    for k, v in (("min", 0.8), ("q05", 0.815), ("median", 0.93)):
        _close(res[f"{k}_abs_cos"], [v, v, 1.0])
    trunc = component_stability(pairs, n_reference=2)
    _close(trunc["abs_cosines"], res["abs_cosines"][:, :2])
    assert_array_equal(trunc["matched_indices"], res["matched_indices"][:, :2])


def test_component_stability_pure_and_balanced_splits():
    ref, b1 = np.eye(3), _rot(0.8, 0.6)
    split = component_stability(iter([(ref, b1), (ref, ref), (b1, -b1)]))
    _close(split["abs_cosines"], [[0.8, 0.8, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    assert_array_equal(split["signs"], [[1, 1, 1], [1, 1, 1], [-1, -1, -1]])
    for k, v in (("min", 0.8), ("q05", 0.82), ("median", 1.0)):
        _close(split[f"{k}_abs_cos"], [v, v, 1.0])


def test_trajectory_curve_summary_exact_values():
    res = trajectory_curve_summary([2.0, 1.0, 3.0], [0.5, 1.0, 2.0])
    assert all(isinstance(v, float) for v in res.values())
    for k, v in (("mean", 2.0), ("peak", 3.0), ("peak_time", 2.0), ("auc", 2.75)):
        _close(res[k], v)


def test_trajectory_curve_summary_nan_row():
    res = trajectory_curve_summary(
        [[2, 1, 3], [2, np.nan, 2], [2, np.inf, 2]], [0.5, 1.0, 2.0]
    )
    for k, v in (("mean", 2.0), ("peak", 3.0), ("peak_time", 2.0), ("auc", 2.75)):
        _close(res[k], [v, np.nan, np.nan])


def test_trajectory_curve_summary_peak_ties():
    res = trajectory_curve_summary([1.0, 4.0, 4.0], [0.5, 1.0, 2.0])
    for k, v in (("mean", 3.0), ("peak", 4.0), ("peak_time", 1.0), ("auc", 5.25)):
        _close(res[k], v)


_EQ_T = np.array([0.0, 0.5, 1.0])
_EQ_MEANS = np.array([[[0, 0], [3, 4], [3, 0]], [[0, -3], [0, 0], [0, 4]]], float)
_EQ_TA, _EQ_TB = _EQ_MEANS[:, None] + np.array([[[-1.0, 0.0]], [[1.0, 0.0]]])
_EQ_RAW_SP = [[10.0, 8.0], [6.0, 8.0]]


def test_trajectory_equal_n_separation_speed_equal_counts():
    x, y = np.concatenate([_EQ_TA, _EQ_TB]), ["A", "A", "B", "B"]
    sm_sp = trajectory_speed(smooth_trajectory(_EQ_MEANS, 0.5, time=_EQ_T), time=_EQ_T)
    assert not np.allclose(sm_sp, _EQ_RAW_SP)
    for sig, exp_sp in ((0.0, _EQ_RAW_SP), (0.5, sm_sp)):
        ab = trajectory_equal_n_separation_speed(x, y, _EQ_T, smooth_sigma=sig)[
            ("A", "B")
        ]
        assert set(ab) == {"separation", "speed_a", "speed_b"}
        _close(ab["separation"], [3.0, 5.0, 5.0])
        _close([ab["speed_a"], ab["speed_b"]], exp_sp)


def test_trajectory_equal_n_separation_speed_identical_majority():
    sm_sp = trajectory_speed(smooth_trajectory(_EQ_MEANS, 0.5, time=_EQ_T), time=_EQ_T)
    maj_a = np.concatenate([np.repeat(_EQ_MEANS[:1], 5, axis=0), _EQ_TB])
    maj_b = np.concatenate([_EQ_TA, np.repeat(_EQ_MEANS[1:], 5, axis=0)])
    for x, y, sig, seed, exp_sp in (
        (maj_a, ["A"] * 5 + ["B"] * 2, 0.0, 0, _EQ_RAW_SP),
        (maj_b, ["A"] * 2 + ["B"] * 5, 0.5, 7, sm_sp),
    ):
        ab = trajectory_equal_n_separation_speed(
            x, y, _EQ_T, smooth_sigma=sig, n_draws=10, random_state=seed
        )[("A", "B")]
        _close(ab["separation"], [3.0, 5.0, 5.0])
        _close([ab["speed_a"], ab["speed_b"]], exp_sp)


def test_trajectory_equal_n_separation_speed_subsamples_majority():
    p = np.tile([1.0, 2.0], (3, 1))
    d = np.array([[3.0, 0.0], [4.0, 0.0], [5.0, 0.0]])
    traj = np.stack([p + d, p - d, p])
    ab = trajectory_equal_n_separation_speed(
        traj, ["A", "A", "B"], _EQ_T, n_draws=10, random_state=0
    )[("A", "B")]
    _close(ab["separation"], [3.0, 4.0, 5.0])
    _close([ab["speed_a"], ab["speed_b"]], [[2.0, 2.0], [0.0, 0.0]])


_CV_TRAJ = np.zeros((4, 3, 2))
_CV_TRAJ[:2, :, 0] = [[2.0, 0.0, -2.0], [2.0, 3.0, 4.0]]
_CV_TRAJ[2:, :, 1] = [[0.0, 1.0, 3.0], [0.0, 0.0, 1.0]]
_CV_Y = ["A", "A", "B", "B"]


def test_trajectory_cv_separation_speed_exact():
    raw_sp = [[-8.0, -8.0], [0.0, 8.0]]
    v = np.diff(smooth_trajectory(_CV_TRAJ, 0.5, time=_EQ_T), axis=1) / 0.5
    sm_sp = [np.sum(v[0] * v[1], axis=-1), np.sum(v[2] * v[3], axis=-1)]
    assert not np.allclose(sm_sp, raw_sp)
    for sig, seed, exp_sp in ((0.0, 0, raw_sp), (0.0, 99, raw_sp), (0.5, 0, sm_sp)):
        ab = trajectory_cv_separation_speed(
            _CV_TRAJ, _CV_Y, _EQ_T, smooth_sigma=sig, n_splits=10, random_state=seed
        )[("A", "B")]
        assert set(ab) == {"separation_sq", "speed_sq_a", "speed_sq_b"}
        _close(ab["separation_sq"], [4.0, 0.0, -5.0])
        _close([ab["speed_sq_a"], ab["speed_sq_b"]], exp_sp)


def test_trajectory_cv_separation_speed_single_trial_nan():
    ab = trajectory_cv_separation_speed(_CV_TRAJ[1:], _CV_Y[1:], _EQ_T)[("A", "B")]
    _close(ab["separation_sq"], [np.nan] * 3)
    _close([ab["speed_sq_a"], ab["speed_sq_b"]], [[np.nan, np.nan], [0.0, 8.0]])


def test_project_basis_exact_nd_and_nonfinite_rows():
    w, orth = _EV_BASIS[:2], _EV_BASIS[2]
    x0 = _EV_MU + 3.0 * w[0] - 4.0 * w[1] + 5.0 * orth
    x1 = _EV_MU - 2.0 * w[0] + 7.0 * w[1]

    _close(project_basis(x0, w, _EV_MU), [3.0, -4.0])
    _close(project_basis([1.0, np.nan, 0.0, 0.0], w, _EV_MU), [np.nan, np.nan])

    X_2d = np.array(
        [x0, [np.nan, 2, -1, 4], [1, np.inf, -1, 4], [1, 2, -np.inf, 4], x1]
    )
    _close(
        project_basis(X_2d, w, _EV_MU),
        [
            [3.0, -4.0],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [-2.0, 7.0],
        ],
    )

    X_3d = np.array([[x0, x1], [[1.0, 2.0, np.nan, 4.0], x0]])
    _close(
        project_basis(X_3d, w, _EV_MU),
        [[[3.0, -4.0], [-2.0, 7.0]], [[np.nan, np.nan], [3.0, -4.0]]],
    )
    _close(project_basis(np.full((2, 4), np.nan), w, _EV_MU), np.full((2, 2), np.nan))
    empty = project_basis(np.empty((0, 4)), w, _EV_MU)
    assert empty.shape == (0, 2)


def test_project_basis_dtype_preservation_and_validation():
    from coco_pipe.dim_reduction import project_basis as top_project_basis

    assert top_project_basis is project_basis
    w = _EV_BASIS[:2]
    x0 = _EV_MU + 3.0 * w[0] - 4.0 * w[1]
    x1 = _EV_MU - 2.0 * w[0] + 7.0 * w[1]

    out_f32 = project_basis(np.array([x0, x1], dtype=np.float32), w, _EV_MU)
    assert out_f32.dtype == np.float32
    assert_allclose(out_f32, [[3.0, -4.0], [-2.0, 7.0]], rtol=0, atol=1e-5)

    out_f32_nan = project_basis(
        np.array([x0, [np.nan, 0.0, 0.0, 0.0]], dtype=np.float32), w, _EV_MU
    )
    assert out_f32_nan.dtype == np.float32
    assert_allclose(
        out_f32_nan, [[3.0, -4.0], [np.nan, np.nan]], rtol=0, atol=1e-5, equal_nan=True
    )

    out_int = project_basis(
        np.array([[4, 6, -1, 4], [1, 2, 2, 0]], dtype=np.int64), w, _EV_MU
    )
    assert out_int.dtype == np.float64
    _close(out_int, [[5.0, 0.0], [0.0, 5.0]])

    for args in (
        (np.zeros((2, 4)), np.zeros(4), _EV_MU),
        (np.zeros((2, 4)), np.empty((0, 4)), _EV_MU),
        (np.zeros((2, 4)), w, np.zeros(3)),
        (np.array(1.0), w, _EV_MU),
        (np.zeros((2, 3)), w, _EV_MU),
    ):
        with pytest.raises(ValueError):
            project_basis(*args)


def test_leave_one_out_stability_exact_means_and_metrics():
    from coco_pipe.dim_reduction import leave_one_out_stability as top_loo

    assert top_loo is leave_one_out_stability
    X = np.array([[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [9.0, 0.0]], dtype=np.float32)
    ref = np.eye(3)
    c2 = np.diag([1.0, 1.0, -1.0]) @ _rot(0.9, np.sqrt(1.0 - 0.9**2))
    swap = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    by_mean = {6: _rot(0.8, 0.6), 5: _rot(0.96, -0.28), 4: c2, 3: swap}
    seen: list[np.ndarray] = []

    def fit_fn(design: np.ndarray) -> np.ndarray:
        assert design.dtype == np.float64
        seen.append(design.copy())
        return by_mean[round(float(design[0]))]

    res = leave_one_out_stability(X, fit_fn, ref)
    _close(seen, [[6.0, 0.0], [5.0, 0.0], [4.0, 0.0], [3.0, 0.0]])
    _close(
        res["abs_cosines"],
        [[0.8, 0.8, 1.0], [0.96, 0.96, 1.0], [0.9, 0.9, 1.0], [1.0, 1.0, 1.0]],
    )
    assert_array_equal(res["matched_indices"], [[0, 1, 2]] * 3 + [[1, 2, 0]])
    assert_array_equal(res["rank_shifts"], [[0, 0, 0]] * 3 + [[1, 1, -2]])
    assert_array_equal(res["signs"], [[1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, -1, 1]])
    for key, val in (("min", 0.8), ("q05", 0.815), ("median", 0.93)):
        _close(res[f"{key}_abs_cos"], [val, val, 1.0])

    trunc = leave_one_out_stability(X, fit_fn, ref, n_reference=2)
    _close(trunc["abs_cosines"], res["abs_cosines"][:, :2])

    with pytest.raises(ValueError, match="n_groups >= 3"):
        leave_one_out_stability(X[:2], fit_fn, ref)
    with pytest.raises(ValueError, match="n_groups >= 3"):
        leave_one_out_stability(np.arange(4.0), fit_fn, ref)


def test_split_half_stability_direct_mode_exact():
    from coco_pipe.dim_reduction import split_half_stability as top_sh

    assert top_sh is split_half_stability
    X = np.array([[0.0], [2.0], [6.0], [16.0]], dtype=np.float32)
    by_mean = {
        1: np.eye(3),
        11: _rot(0.8, 0.6),
        3: np.eye(3),
        9: _rot(0.96, 0.28),
        4: np.eye(3),
        8: np.diag([-1.0, 1.0, -1.0]),
    }

    def fit_fn(design: np.ndarray) -> np.ndarray:
        assert design.dtype == np.float64
        return by_mean[round(float(design[0]))]

    res = split_half_stability(X, fit_fn, n_splits=6, random_state=7)
    rng = np.random.default_rng(7)
    exp_splits = np.array([rng.permutation(4) for _ in range(6)], dtype=np.int32)
    assert res["splits"].dtype == np.int32
    assert_array_equal(res["splits"], exp_splits)

    pair_expected = {
        frozenset({1, 11}): ([0.8, 0.8, 1.0], [1.0, 1.0, 1.0]),
        frozenset({3, 9}): ([0.96, 0.96, 1.0], [1.0, 1.0, 1.0]),
        frozenset({4, 8}): ([1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]),
    }
    exp_cos, exp_signs = [], []
    for perm in exp_splits:
        key = frozenset(
            {
                round(float(X[perm[:2]].mean(dtype=np.float64))),
                round(float(X[perm[2:]].mean(dtype=np.float64))),
            }
        )
        c, s = pair_expected[key]
        exp_cos.append(c)
        exp_signs.append(s)
    exp_cos_arr = np.array(exp_cos)
    _close(res["abs_cosines"], exp_cos_arr)
    assert_array_equal(res["matched_indices"], np.tile([0, 1, 2], (6, 1)))
    assert_array_equal(res["rank_shifts"], np.zeros((6, 3), dtype=int))
    assert_array_equal(res["signs"], exp_signs)
    _close(res["median_abs_cos"], np.median(exp_cos_arr, axis=0))
    _close(res["q05_abs_cos"], np.quantile(exp_cos_arr, 0.05, axis=0))
    _close(res["min_abs_cos"], np.min(exp_cos_arr, axis=0))

    trunc = split_half_stability(X, fit_fn, n_splits=6, n_reference=2, random_state=7)
    _close(trunc["abs_cosines"], exp_cos_arr[:, :2])

    # Odd n_groups=5 splits 2 vs 3 groups per half.
    odd_X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    seen_means: list[float] = []

    def odd_fit(design: np.ndarray) -> np.ndarray:
        seen_means.append(float(design[0]))
        return np.eye(2)

    odd_res = split_half_stability(odd_X, odd_fit, n_splits=1, random_state=0)
    p = odd_res["splits"][0]
    _close(seen_means, [odd_X[p[:2]].mean(), odd_X[p[2:]].mean()])


def test_split_half_stability_reference_aligned_exact():
    X = np.array([[0.0], [2.0], [6.0], [16.0]])
    ref = np.eye(3, 4)

    # {1, 11}: non-unit rows, permuted indices, aligned dot = [+0.28, +0.28, +1.0]
    # {3, 9}: both halves positively aligned to ref[0], yet dot = -0.28 (sign -1.0)
    # {4, 8}: swapped component order in both halves, aligned dot = [1, 1, 1]
    by_mean = {
        1: 2.0
        * np.array([[0.0, 0.0, 1.0, 0.0], [0.8, 0.6, 0.0, 0.0], [-0.6, 0.8, 0.0, 0.0]]),
        11: 3.0
        * np.array(
            [[-0.8, 0.6, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.6, 0.8, 0.0, 0.0]]
        ),
        3: np.array([[0.6, 0.0, 0.0, 0.8], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
        9: np.array(
            [[0.0, 0.0, -1.0, 0.0], [-0.6, 0.0, 0.0, 0.8], [0.0, 1.0, 0.0, 0.0]]
        ),
        4: np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
        8: np.array(
            [[0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]
        ),
    }
    match_by_mean = {
        1: ([1, 2, 0], [1, 1, -2]),
        11: ([0, 2, 1], [0, 1, -1]),
        3: ([0, 1, 2], [0, 0, 0]),
        9: ([1, 2, 0], [1, 1, -2]),
        4: ([1, 0, 2], [1, -1, 0]),
        8: ([2, 1, 0], [2, 0, -2]),
    }
    pair_dot = {
        frozenset({1, 11}): ([0.28, 0.28, 1.0], [1.0, 1.0, 1.0]),
        frozenset({3, 9}): ([0.28, 1.0, 1.0], [-1.0, 1.0, 1.0]),
        frozenset({4, 8}): ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
    }

    def fit_fn(design: np.ndarray) -> np.ndarray:
        return by_mean[round(float(design[0]))]

    res = split_half_stability(X, fit_fn, reference=ref, n_splits=12, random_state=3)
    exp_cos, exp_signs, exp_idx, exp_shifts = [], [], [], []
    for perm in res["splits"]:
        m1 = round(float(X[perm[:2]].mean()))
        m2 = round(float(X[perm[2:]].mean()))
        c, s = pair_dot[frozenset({m1, m2})]
        exp_cos.append(c)
        exp_signs.append(s)
        exp_idx.append(np.stack([match_by_mean[m1][0], match_by_mean[m2][0]], axis=-1))
        exp_shifts.append(
            np.stack([match_by_mean[m1][1], match_by_mean[m2][1]], axis=-1)
        )

    exp_cos_arr = np.array(exp_cos)
    assert res["matched_indices"].shape == (12, 3, 2)
    assert res["matched_indices"].dtype == np.int64
    assert res["rank_shifts"].shape == (12, 3, 2)
    assert res["rank_shifts"].dtype == np.int64
    assert res["splits"].dtype == np.int32
    _close(res["abs_cosines"], exp_cos_arr)
    assert_array_equal(res["signs"], exp_signs)
    assert_array_equal(res["matched_indices"], exp_idx)
    assert_array_equal(res["rank_shifts"], exp_shifts)
    _close(res["median_abs_cos"], np.median(exp_cos_arr, axis=0))
    _close(res["q05_abs_cos"], np.quantile(exp_cos_arr, 0.05, axis=0))
    _close(res["min_abs_cos"], np.min(exp_cos_arr, axis=0))
    assert (res["signs"][:, 0] == -1.0).any()

    trunc = split_half_stability(
        X, fit_fn, reference=ref, n_splits=4, n_reference=2, random_state=3
    )
    assert trunc["matched_indices"].shape == (4, 2, 2)
    _close(trunc["abs_cosines"], exp_cos_arr[:4, :2])

    with pytest.raises(ValueError, match="n_groups >= 4"):
        split_half_stability(X[:3], fit_fn, n_splits=2)
    with pytest.raises(ValueError, match="n_groups >= 4"):
        split_half_stability(np.arange(4.0), fit_fn, n_splits=2)
    with pytest.raises(ValueError, match="`n_splits` must be >= 1"):
        split_half_stability(X, fit_fn, n_splits=0)


def test_window_mask_bounds_tolerance_and_validation():
    from coco_pipe.dim_reduction import window_mask as top_window_mask

    assert top_window_mask is window_mask
    times = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    assert_array_equal(window_mask(times, None), [True, True, True, True, True])
    assert_array_equal(window_mask(times, (0.1, 0.3)), [False, True, True, True, False])

    noisy = np.array([0.099999, 0.1, 0.3, 0.300001])
    assert_array_equal(window_mask(noisy, (0.1, 0.3)), [False, True, True, False])
    assert_array_equal(
        window_mask(noisy, (0.1, 0.3), tol=1e-5), [True, True, True, True]
    )

    grid = np.array([[0.0, 0.2], [0.4, 0.6]])
    assert_array_equal(window_mask(grid, None), np.ones((2, 2), dtype=bool))
    assert_array_equal(window_mask(grid, (0.1, 0.5)), [[False, True], [True, False]])

    with pytest.raises(ValueError, match="`tol`"):
        window_mask(times, (0.1, 0.3), tol=-1e-6)
    with pytest.raises(ValueError, match="`tol`"):
        window_mask(times, (0.1, 0.3), tol=np.nan)
    with pytest.raises(ValueError, match="tmin <= tmax"):
        window_mask(times, (0.3, 0.1))
    with pytest.raises(ValueError, match="tmin <= tmax"):
        window_mask(times, (np.nan, 0.3))
    with pytest.raises(ValueError, match="pair"):
        window_mask(times, (0.1,))  # type: ignore[arg-type]

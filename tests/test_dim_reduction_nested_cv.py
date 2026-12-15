import numpy as np
import pytest

from coco_pipe.dim_reduction import nested_cv_ols_r2


def _planted_candidate_data():
    # Four strata replicated 4x so every stratified 2x2 fold sees the exact
    # multiset {(-1, -1), (+1, +1), (0, +1), (0, -1)}:
    #   cand 0 at t=0 -> exact pooled R2 = 1 - 2/4 = 0.5; at t=1 -> 0.0
    #   cand 1 at t=0 -> exact pooled R2 = 0.0;           at t=1 -> 1.0
    base_y = np.array([-1.0, 1.0, 1.0, -1.0])
    y = np.repeat(base_y, 4)[:, None, None] * np.ones((1, 2, 1))
    strata = np.repeat(np.arange(4), 4)
    X = np.zeros((2, 16, 2, 1))
    X[0, :, 0, 0] = np.repeat(np.array([-1.0, 1.0, 0.0, 0.0]), 4)
    X[1, :, 1, 0] = np.repeat(base_y, 4)
    return X, y, strata


def test_nested_cv_ols_r2_planted_selection_and_mask():
    X, y, strata = _planted_candidate_data()
    res_t0 = nested_cv_ols_r2(
        X,
        y,
        strata=strata,
        n_outer_splits=2,
        n_inner_splits=2,
        selection_mask=np.array([True, False]),
        random_state=0,
    )
    np.testing.assert_allclose(
        res_t0["fixed"][:, :, 0], [[0.5, 0.0], [0.0, 1.0]], atol=1e-12
    )
    np.testing.assert_allclose(res_t0["nested"][:, 0], [0.5, 0.0], atol=1e-12)
    np.testing.assert_array_equal(res_t0["selected_idx"], [[0], [0]])

    res_all = nested_cv_ols_r2(
        X,
        y,
        strata=strata,
        n_outer_splits=2,
        n_inner_splits=2,
        random_state=0,
    )
    np.testing.assert_allclose(res_all["nested"][:, 0], [0.0, 1.0], atol=1e-12)
    np.testing.assert_array_equal(res_all["selected_idx"], [[1], [1]])


def test_nested_cv_ols_r2_per_target_selection_and_train_mean_baseline():
    X, _, strata = _planted_candidate_data()
    sig = X[1, :, 1, 0]
    X_two = np.zeros((2, 16, 2, 1))
    X_two[0, :, 0, 0] = sig
    X_two[1, :, 1, 0] = sig
    y_pair = np.zeros((16, 2, 2))
    y_pair[:, 0, 0] = sig
    y_pair[:, 1, 1] = sig
    res = nested_cv_ols_r2(
        X_two, y_pair, strata=strata, n_outer_splits=2, n_inner_splits=2
    )
    np.testing.assert_array_equal(res["selected_idx"], [[0, 1], [0, 1]])
    np.testing.assert_allclose(res["nested"][0, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(res["nested"][1, 1], 1.0, atol=1e-12)
    assert np.isnan(res["nested"][1, 0]) and np.isnan(res["nested"][0, 1])

    y_shift = np.array([0.0, 0.0, 2.0, 2.0])[:, None, None]
    res_null = nested_cv_ols_r2(
        np.zeros((1, 4, 1, 1)), y_shift, n_outer_splits=2, random_state=0
    )
    np.testing.assert_allclose(res_null["nested"], [[0.0]], atol=1e-12)
    np.testing.assert_allclose(res_null["fixed"], [[[0.0]]], atol=1e-12)
    np.testing.assert_array_equal(res_null["selected_idx"], [[0], [0]])


def test_nested_cv_ols_r2_masks_nonfinite_and_validates_inputs():
    X, y, strata = _planted_candidate_data()
    X_ext = np.concatenate([X, np.full((2, 4, 2, 1), np.nan)], axis=1)
    X_ext[:, :, 1, :] = np.nan
    y_ext = np.concatenate([y, np.full((4, 2, 1), 99.0)], axis=0)
    strata_ext = np.concatenate([strata, np.full(4, 4)])
    res = nested_cv_ols_r2(
        X_ext, y_ext, strata=strata_ext, n_outer_splits=2, n_inner_splits=2
    )
    np.testing.assert_allclose(res["nested"][0, 0], 0.5, atol=1e-12)
    assert np.isnan(res["nested"][1, 0])
    assert np.all(np.isnan(res["fixed"][:, 1, 0]))

    with pytest.raises(ValueError, match="4D"):
        nested_cv_ols_r2(X[0], y)
    with pytest.raises(ValueError, match="3D"):
        nested_cv_ols_r2(X, y[:, :, 0])
    with pytest.raises(ValueError, match="leading dims"):
        nested_cv_ols_r2(X, y[:8])
    with pytest.raises(ValueError, match="strata"):
        nested_cv_ols_r2(X, y, strata=strata[:8])
    with pytest.raises(ValueError, match="at least one time point"):
        nested_cv_ols_r2(X, y, selection_mask=np.array([False, False]))
    with pytest.raises(ValueError, match="n_outer_splits"):
        nested_cv_ols_r2(X, y, n_outer_splits=1)
    with pytest.raises(ValueError, match="n_inner_splits"):
        nested_cv_ols_r2(X, y, n_inner_splits=1)

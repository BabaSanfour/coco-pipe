import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from coco_pipe.decoding import (
    ClassicalModelConfig,
    CVConfig,
    ExperimentConfig,
    ReducerConfig,
    TuningConfig,
    rank_average,
    stack_oof_predictions,
)
from coco_pipe.io import DataContainer


def test_rank_average_over_partial_overlap_ignores_calibration():
    a = pd.Series([0.1, 0.4, 0.3, 0.9], index=["u0", "u1", "u2", "u3"])
    b = pd.Series([2.0, np.nan, -1.0], index=["u0", "u1", "u3"])  # NaN: not scored
    out = rank_average({"a": a, "b": b})
    # a ranks u0..u3 as 1/4, 3/4, 2/4, 1; b ranks u3, u0 as 1/2, 1
    assert out["score"].to_dict() == pytest.approx(
        {"u0": (0.25 + 1.0) / 2, "u1": 0.75, "u2": 0.5, "u3": (1.0 + 0.5) / 2}
    )
    assert out["n_fits"].to_dict() == {"u0": 2, "u1": 1, "u2": 1, "u3": 2}
    # a monotone rescaling of one score set leaves the average unchanged
    rescaled = rank_average({"a": np.exp(10 * a), "b": b})
    pd.testing.assert_frame_equal(rescaled, out)

    with pytest.raises(ValueError, match="must not be empty"):
        rank_average({})
    with pytest.raises(ValueError, match="repeat a unit"):
        rank_average({"a": pd.concat([a, a])})


def _container(X, ids, blocks=None):
    coords = {} if blocks is None else {"feature_block": np.asarray(blocks, object)}
    return DataContainer(X=X, dims=("obs", "feature"), coords=coords, ids=ids)


def test_stack_oof_predictions_combines_inputs_with_missing_units():
    rng = np.random.default_rng(1)
    n = 60
    idx = pd.Index([f"c{i:02d}" for i in range(n)])
    y = pd.Series(np.arange(n) % 2, index=idx)
    folds = pd.Series(np.arange(n) % 5, index=idx)

    # two feature blocks, one reduced; a second input covering 45 of the units
    X1 = rng.normal(size=(n, 6))
    X1[:, 0] += 1.5 * y.to_numpy()
    blocks = _container(X1, idx.to_numpy(), ["sig"] * 2 + ["noise"] * 4)
    X2 = rng.normal(size=(45, 4))
    X2[:, 0] += 1.5 * y.iloc[:45].to_numpy()
    partial = _container(X2, idx[:45].to_numpy())

    cfg = ExperimentConfig(
        models={"lr": ClassicalModelConfig(estimator="LogisticRegression")},
        grids={"lr": {"alpha": [10.0, 1.0, 0.1]}},
        cv=CVConfig(strategy="predefined", fold_col="fold"),
        tuning=TuningConfig(
            enabled=True,
            scoring="roc_auc",
            cv=CVConfig(
                strategy="stratified", n_splits=3, shuffle=True, random_state=0
            ),
        ),
        reducer=ReducerConfig(enabled=True, n_components={"sig": None, "noise": 2}),
        verbose=False,
    )
    plain = cfg.model_copy(
        update={"reducer": ReducerConfig(enabled=True, n_components=3)}
    )
    inputs = {"blocks": (blocks, cfg), "partial": (partial, plain)}

    stacked = stack_oof_predictions(inputs, y, folds, random_state=0)
    assert stacked.notna().all()
    assert roc_auc_score(y, stacked) > 0.8
    in_parallel = stack_oof_predictions(inputs, y, folds, n_jobs=2, random_state=0)
    pd.testing.assert_series_equal(in_parallel, stacked)
    shuffled = stack_oof_predictions(inputs, y, folds.iloc[::-1], random_state=0)
    pd.testing.assert_series_equal(shuffled, stacked)  # folds align on unit IDs

    # An input whose model cannot fit (PCA wider than its 3 columns) fails, naming it
    narrow = _container(rng.normal(size=(n, 3)), idx.to_numpy())
    too_wide = plain.model_copy(
        update={"reducer": ReducerConfig(enabled=True, n_components=5)}
    )
    with pytest.raises(RuntimeError, match="Input 'narrow' failed to fit"):
        stack_oof_predictions({"narrow": (narrow, too_wide)}, y, folds)

    with pytest.raises(ValueError, match="must not be empty"):
        stack_oof_predictions({}, y, folds)
    with pytest.raises(ValueError, match="outer fold for every unit"):
        stack_oof_predictions(inputs, y, folds.iloc[1:])
    no_ids = DataContainer(X=X1, dims=("obs", "feature"))
    with pytest.raises(ValueError, match="must define ids"):
        stack_oof_predictions({"bad": (no_ids, plain)}, y, folds)
    int_ids = _container(X1, np.arange(n))
    with pytest.raises(ValueError, match=r"Input 'wrong_ids'.*share no unit"):
        stack_oof_predictions({"wrong_ids": (int_ids, plain)}, y, folds)
    two_models = plain.model_copy(
        update={"models": {**plain.models, "lr2": plain.models["lr"]}}
    )
    with pytest.raises(ValueError, match="exactly one model"):
        stack_oof_predictions({"two": (blocks, two_models)}, y, folds)

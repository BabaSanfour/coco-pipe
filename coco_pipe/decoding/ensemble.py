"""
Ensembling and Out-of-Fold Stacking
===================================

Combine out-of-fold scores of several decoders over units that each decoder
may only partly cover, without imputing the units a decoder did not score.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier

from coco_pipe.io import DataContainer

from ._diagnostics import proba_columns
from ._splitters import get_cv_splitter
from .configs import CVConfig, ExperimentConfig
from .experiment import Experiment

__all__ = [
    "rank_average",
    "stack_oof_predictions",
]


def rank_average(scores: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Average percentile ranks per unit over score sets with partial overlap.

    Each score set is ranked on its own, so sets with different calibrations
    weigh the same. A unit's score is the mean of its ranks over the sets that
    scored it.

    Parameters
    ----------
    scores : mapping of str to pandas.Series
        Named scores, each indexed by unit ID (one value per unit). Missing
        values mean the unit was not scored by that set.

    Returns
    -------
    ranks : pandas.DataFrame
        Indexed by unit ID, with the mean rank in ``(0, 1]`` (``score``) and the
        number of sets that scored the unit (``n_fits``).

    Raises
    ------
    ValueError
        If *scores* is empty or a score set repeats a unit.
    """
    if not scores:
        raise ValueError("scores must not be empty.")
    for name, values in scores.items():
        if values.index.has_duplicates:
            raise ValueError(f"Scores '{name}' repeat a unit; give one per unit.")
    ranks = pd.concat(
        {name: values.dropna().rank(pct=True) for name, values in scores.items()},
        axis=1,
    )
    return pd.DataFrame(
        {"score": ranks.mean(axis=1), "n_fits": ranks.notna().sum(axis=1)}
    )


def _predefined_scores(
    name: str,
    data: DataContainer,
    cfg: ExperimentConfig,
    y: pd.Series,
    fold: pd.Series,
) -> pd.Series:
    """Scores of the units with ``fold >= 0``, from models fit on the other folds.

    Units with ``fold == -1`` only ever train. Units absent from *data* are left
    out; with no unit to score or none to train on, the result is empty.
    """
    fold = fold[fold.index.isin(data.ids)]
    if not (fold >= 0).any() or fold.nunique() < 2:
        return pd.Series(dtype=float)
    sub = data.isel(obs=pd.Index(data.ids).get_indexer(fold.index))
    sub = sub.replace(coords={**sub.coords, "fold": fold.to_numpy()})
    run_cfg = cfg.model_copy(
        update={
            "cv": CVConfig(strategy="predefined", fold_col="fold"),
            "metrics": ["accuracy"],
            "n_jobs": 1,
            "verbose": False,
        }
    )
    ids = fold.index.to_numpy()
    res = Experiment(run_cfg).run(
        sub, y.loc[fold.index].to_numpy(), groups=ids, sample_ids=ids
    )
    errors = [r["error"] for r in res.raw.values() if "error" in r]
    if errors:
        raise RuntimeError(f"Input '{name}' failed to fit: {errors[0]}")
    preds = res.get_predictions()
    pcols = proba_columns(preds.columns)
    column = pcols[-1] if pcols else "y_score"
    return pd.Series(preds[column].to_numpy(dtype=float), index=preds["SampleID"])


def stack_oof_predictions(
    inputs: Mapping[str, tuple[DataContainer, ExperimentConfig]],
    y: pd.Series,
    folds: pd.Series,
    *,
    inner_cv: CVConfig | None = None,
    combiner: BaseEstimator | None = None,
    n_jobs: int = 1,
    random_state: int = 0,
) -> pd.Series:
    """Nested out-of-fold stacking over inputs that cover different units.

    For each outer fold, every input scores the training units it covers by an
    inner cross-validation and the test units it covers by a model fit on all of
    its training units (each through :class:`~coco_pipe.decoding.Experiment`).
    The combiner learns from the inner scores and scores the test units. A unit
    an input does not cover stays ``NaN`` (no imputation), so the combiner must
    accept missing values.

    Parameters
    ----------
    inputs : mapping of str to (DataContainer, ExperimentConfig)
        Named inputs with ``ids`` (unit IDs) and the config of their single
        model. ``coords["feature_block"]`` gives per-block preprocessing.
    y : pandas.Series
        Binary target indexed by unit ID.
    folds : pandas.Series
        Outer fold of each unit of *y*, indexed by unit ID (any order).
    inner_cv : CVConfig, optional
        Inner splits of each outer training set. Defaults to stratified 5-fold.
    combiner : sklearn estimator, optional
        Classifier with ``predict_proba`` that accepts ``NaN``. Defaults to a
        shallow :class:`~sklearn.ensemble.HistGradientBoostingClassifier`.
    n_jobs : int, default=1
        Number of (outer fold, input) fits run in parallel.
    random_state : int, default=0
        Seed of the default inner splits and combiner.

    Returns
    -------
    scores : pandas.Series
        Out-of-fold positive-class probabilities indexed like *y*.

    Raises
    ------
    ValueError
        If *inputs* is empty, a unit of *y* has no fold, an input has no ``ids``,
        its ``ids`` share no unit with *y*, or its config holds more than one
        model.
    RuntimeError
        If an input fails to fit.
    """
    if not inputs:
        raise ValueError("inputs must not be empty.")
    for name, (data, cfg) in inputs.items():
        if data.ids is None:
            raise ValueError(f"Input '{name}' must define ids.")
        if not y.index.isin(data.ids).any():
            raise ValueError(f"Input '{name}' ids share no unit with y.")
        if len(cfg.models) != 1:
            raise ValueError(f"Input '{name}' must configure exactly one model.")
    if combiner is None:
        combiner = HistGradientBoostingClassifier(
            max_depth=2,
            learning_rate=0.05,
            max_iter=200,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=random_state,
        )
    if inner_cv is None:
        inner_cv = CVConfig(
            strategy="stratified",
            n_splits=5,
            shuffle=True,
            random_state=random_state + 1,
        )

    folds = folds.reindex(y.index)
    if folds.isna().any():
        raise ValueError("folds must give an outer fold for every unit of y.")
    outer = sorted(folds.unique())
    fold_maps = {}
    for k in outer:
        train = y.index[folds != k]
        inner = pd.Series(-1, index=train)
        splitter = get_cv_splitter(inner_cv, y=y.loc[train], task="classification")
        for j, (_, rows) in enumerate(
            splitter.split(np.zeros(len(train)), y.loc[train])
        ):
            inner.iloc[rows] = j
        test = pd.Series(
            np.where(folds == k, 0, -1), index=y.index
        )  # train on all training units, score the test units
        fold_maps[k, "inner"], fold_maps[k, "test"] = inner, test

    keys = [
        (k, part, name) for k in outer for part in ("inner", "test") for name in inputs
    ]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_predefined_scores)(name, *inputs[name], y, fold_maps[k, part])
        for k, part, name in keys
    )
    scored = dict(zip(keys, results, strict=True))

    out = pd.Series(np.nan, index=y.index, dtype=float)
    for k in outer:
        train, test = y.index[folds != k], y.index[folds == k]
        meta_train = pd.DataFrame(
            {name: scored[k, "inner", name] for name in inputs}, index=train
        )
        meta_test = pd.DataFrame(
            {name: scored[k, "test", name] for name in inputs}, index=test
        )
        fitted = clone(combiner).fit(meta_train, y.loc[train])
        out.loc[test] = fitted.predict_proba(meta_test)[:, 1]
    return out

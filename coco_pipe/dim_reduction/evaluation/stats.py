"""
Statistical tests for trajectory scalar metrics.

Functions
---------
paired_condition_stats
    Paired t-test across all condition pairs, with FDR correction.
grouped_condition_stats
    Paired t-test across grouped condition sets, with FDR correction.
permutation_null_separation_auc
    Label-permutation test of the separation AUC of one contrast.
permutation_familywise_separation_auc
    Max-statistic permutation test over several results and contrasts.
leave_one_out_lag
    Leave-one-subject-out cross-correlation lag and peak diagnostics.
permutation_covariate_cluster_table
    Spatial cluster permutation test for between-subject OLS slopes on a covariate.
window_mask
    Boolean mask selecting time points inside an inclusive window.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .result import TrajectoryResult

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import false_discovery_control, t, ttest_rel
from threadpoolctl import threadpool_limits

from coco_pipe.utils import (
    label_permuter,
    permute_labels_within_strata,
    resolve_n_jobs,
)

from .geometry import trajectory_separation

__all__ = [
    "grouped_condition_stats",
    "leave_one_out_lag",
    "paired_condition_stats",
    "permutation_covariate_cluster_table",
    "permutation_familywise_separation_auc",
    "permutation_null_separation_auc",
    "window_mask",
]


def paired_condition_stats(
    scalar_df: pd.DataFrame,
    conditions: list[str],
    metric_col: str = "metric",
    condition_col: str = "condition",
    subject_col: str = "subject",
    value_col: str = "value",
    min_pairs: int = 3,
) -> pd.DataFrame:
    """
    Run a paired t-test for every (metric, condition pair) combination.

    Parameters
    ----------
    scalar_df : pd.DataFrame
        Long-format table of scalar trajectory metrics.  Must contain at
        least ``metric_col``, ``condition_col``, ``subject_col``, and
        ``value_col``.
    conditions : list[str]
        Ordered list of condition labels to include in the comparisons.
    metric_col : str, default="metric"
    condition_col : str, default="condition"
    subject_col : str, default="subject"
    value_col : str, default="value"
    min_pairs : int, default=3
        Minimum number of matched subject pairs required to run a t-test.

    Returns
    -------
    pd.DataFrame
        Columns: ``metric``, ``comparison``, ``n``, ``mean_diff``, ``t``,
        ``p_uncorrected``, ``p_fdr``.
        Empty DataFrame if no valid pairs are found.
    """
    rows = []

    for metric, df_metric in scalar_df.groupby(metric_col):
        wide = df_metric.pivot_table(
            index=subject_col,
            columns=condition_col,
            values=value_col,
            aggfunc="mean",
        )

        for c1, c2 in combinations(conditions, 2):
            if c1 not in wide.columns or c2 not in wide.columns:
                continue
            pair = wide[[c1, c2]].dropna()
            if len(pair) < min_pairs:
                continue

            stat, p = ttest_rel(pair[c1], pair[c2], nan_policy="omit")
            rows.append(
                {
                    "metric": metric,
                    "comparison": f"{c1} vs {c2}",
                    "n": len(pair),
                    "mean_diff": float(pair[c1].mean() - pair[c2].mean()),
                    "t": float(stat),
                    "p_uncorrected": float(p),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "metric",
                "comparison",
                "n",
                "mean_diff",
                "t",
                "p_uncorrected",
                "p_fdr",
            ]
        )

    out = pd.DataFrame(rows)
    out["p_fdr"] = false_discovery_control(out["p_uncorrected"].fillna(1.0))
    return out


def grouped_condition_stats(
    scalar_df: pd.DataFrame,
    condition_sets: dict[str, dict[str, list[str]]],
    metric_col: str = "metric",
    condition_col: str = "condition",
    subject_col: str = "subject",
    value_col: str = "value",
    min_pairs: int = 3,
) -> pd.DataFrame:
    """
    Run paired t-tests across grouped condition sets with FDR correction.

    Conditions within each group are averaged per subject before testing,
    allowing multi-condition groups (e.g. "Positive = [happy, excited]").

    Parameters
    ----------
    scalar_df : pd.DataFrame
        Long-format table of scalar trajectory metrics.
    condition_sets : dict[str, dict[str, list[str]]]
        Mapping ``{set_name: {group_label: [condition, ...]}}`` defining how
        conditions are grouped for each comparison set.
    metric_col, condition_col, subject_col, value_col : str
        Column name overrides.
    min_pairs : int, default=3
        Minimum number of matched subject pairs required to run a t-test.

    Returns
    -------
    pd.DataFrame
        Columns: ``set``, ``metric``, ``comparison``, ``n``, ``mean_diff``,
        ``t``, ``p_uncorrected``, ``p_fdr``.
        Empty DataFrame if no valid pairs are found.
    """
    rows = []

    for set_name, groups in condition_sets.items():
        for metric, df_metric in scalar_df.groupby(metric_col):
            group_frames = []
            for group_label, conds in groups.items():
                tmp = (
                    df_metric[df_metric[condition_col].isin(conds)]
                    .groupby(subject_col, as_index=False)[value_col]
                    .mean()
                    .rename(columns={value_col: "value"})
                )
                tmp["group"] = group_label
                group_frames.append(tmp)

            if not group_frames:
                continue

            long = pd.concat(group_frames, ignore_index=True)
            wide = long.pivot_table(
                index=subject_col, columns="group", values="value", aggfunc="mean"
            )

            for g1, g2 in combinations(groups.keys(), 2):
                if g1 not in wide.columns or g2 not in wide.columns:
                    continue
                pair = wide[[g1, g2]].dropna()
                if len(pair) < min_pairs:
                    continue

                stat, p = ttest_rel(pair[g1], pair[g2], nan_policy="omit")
                rows.append(
                    {
                        "set": set_name,
                        "metric": metric,
                        "comparison": f"{g1} vs {g2}",
                        "n": len(pair),
                        "mean_diff": float(pair[g1].mean() - pair[g2].mean()),
                        "t": float(stat),
                        "p_uncorrected": float(p),
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=[
                "set",
                "metric",
                "comparison",
                "n",
                "mean_diff",
                "t",
                "p_uncorrected",
                "p_fdr",
            ]
        )

    out = pd.DataFrame(rows)
    out["p_fdr"] = false_discovery_control(out["p_uncorrected"].fillna(1.0))
    return out


def window_mask(
    times: np.ndarray,
    window: tuple[float, float] | None,
    *,
    tol: float = 0.0,
) -> np.ndarray:
    """Return a boolean mask selecting time points inside ``window``.

    Parameters
    ----------
    times : np.ndarray
        Time coordinates.
    window : tuple of (float, float) or None
        Inclusive ``(tmin, tmax)`` bounds, or ``None`` to select every point.
    tol : float, default=0.0
        Non-negative boundary tolerance: selects points satisfying
        ``tmin - tol <= t <= tmax + tol``.

    Returns
    -------
    np.ndarray of bool
        Boolean mask with the same shape as ``times``.

    Raises
    ------
    ValueError
        If ``tol`` is negative or non-finite, or if ``window`` is not a finite
        ``(tmin, tmax)`` pair with ``tmin <= tmax``.
    """
    t = np.asarray(times, dtype=float)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"`tol` must be finite and >= 0; got {tol}.")
    if window is None:
        return np.ones(t.shape, dtype=bool)
    if len(window) != 2:
        raise ValueError(f"`window` must be a (tmin, tmax) pair; got {window!r}.")
    tmin, tmax = float(window[0]), float(window[1])
    if not (np.isfinite(tmin) and np.isfinite(tmax)) or tmin > tmax:
        raise ValueError(
            f"`window` bounds must be finite with tmin <= tmax; got {window!r}."
        )
    return (t >= tmin - tol) & (t <= tmax + tol)


def _pooled_separation(
    trajectories: np.ndarray, in_a: np.ndarray, in_b: np.ndarray, method: str
) -> np.ndarray:
    """Separation curve between the trials ``in_a`` and the trials ``in_b``."""
    selected = in_a | in_b
    binary = np.where(in_a[selected], 0, 1)
    return trajectory_separation(trajectories[selected], binary, method=method)[(0, 1)]


def _separation_auc(
    result: TrajectoryResult,
    codes: np.ndarray,
    codes_a: np.ndarray,
    codes_b: np.ndarray,
    method: str,
    mask: np.ndarray,
    per_subject: bool,
) -> float:
    """Separation AUC between the trials coded ``codes_a`` and ``codes_b``."""
    in_a = np.isin(codes, codes_a)
    in_b = np.isin(codes, codes_b)
    if per_subject:
        curves = []
        for subject in np.unique(result.subjects):
            rows = result.subjects == subject
            if not (in_a[rows].any() and in_b[rows].any()):
                raise ValueError(
                    f"Subject {subject!r} has no trial in one group of the contrast; "
                    "per_subject=True needs both groups in every subject."
                )
            curves.append(
                _pooled_separation(
                    result.trajectories[rows], in_a[rows], in_b[rows], method
                )
            )
        curve = np.mean(curves, axis=0)
    else:
        curve = _pooled_separation(result.trajectories, in_a, in_b, method)
    return float(np.trapezoid(curve[mask], result.times[mask]))


def _contrast_luts(
    n_cond: int, codes_a: np.ndarray, codes_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean lookup tables for ``codes_a`` and ``codes_b`` (``a`` wins overlap)."""
    lut_a = np.zeros(n_cond, dtype=bool)
    lut_b = np.zeros(n_cond, dtype=bool)
    lut_a[codes_a] = True
    lut_b[codes_b] = True
    lut_b[codes_a] = False
    return lut_a, lut_b


def _centroid_chunk_aucs(
    x_2d: np.ndarray,
    times_m: np.ndarray,
    n_dims: int,
    labels: np.ndarray,
    lut_a: np.ndarray,
    lut_b: np.ndarray,
    subject: Any = None,
) -> np.ndarray:
    """Centroid-separation AUCs for a ``(n_draws, n_rows)`` batch of label codes."""
    in_a, in_b = lut_a[labels], lut_b[labels]
    n_a = in_a.sum(axis=1, keepdims=True)
    n_b = in_b.sum(axis=1, keepdims=True)
    if (n_a == 0).any() or (n_b == 0).any():
        if subject is not None:
            raise ValueError(
                f"Subject {subject!r} has no trial in one group of the contrast; "
                "per_subject=True needs both groups in every subject."
            )
        raise ValueError("At least 2 unique labels are required for this metric.")
    diff = ((in_a / n_a - in_b / n_b) @ x_2d).reshape(
        labels.shape[0], times_m.size, n_dims
    )
    return np.trapezoid(np.linalg.norm(diff, axis=-1), times_m, axis=-1)


def _run_threaded(tasks: Sequence[Any], fn: Any, n_workers: int) -> list[Any]:
    """Run ``fn`` over ``tasks``, threading with single-threaded BLAS if >1."""
    if n_workers == 1 or len(tasks) <= 1:
        return [fn(task) for task in tasks]
    with threadpool_limits(limits=1):
        return joblib.Parallel(n_jobs=min(n_workers, len(tasks)), prefer="threads")(
            joblib.delayed(fn)(task) for task in tasks
        )


def _centered_trajectory_matrix(
    trajectories: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Shift trajectories by trial 0 and return the 2D array and chunk size."""
    arr = np.array(trajectories, dtype=float, order="C")
    arr -= arr[0]
    n_trials = arr.shape[0]
    chunk = max(1, min(256, 2_000_000 // max(n_trials, 1)))
    return arr.reshape(n_trials, -1), chunk


def _centroid_subject_aucs(
    item: tuple[Any, np.ndarray],
    result: TrajectoryResult,
    mask: np.ndarray,
    times_m: np.ndarray,
    n_dims: int,
    luts: Sequence[tuple[np.ndarray, np.ndarray]],
    label_batches: Sequence[np.ndarray],
    n_draws: int,
) -> np.ndarray:
    subj, rows = item
    x_2d, chunk = _centered_trajectory_matrix(result.trajectories[rows][:, mask, :])
    out = np.empty((n_draws, len(luts)), dtype=float)
    for c, ((lut_a, lut_b), labels) in enumerate(zip(luts, label_batches, strict=True)):
        sub_labels = labels[:, rows]
        for start in range(0, n_draws, chunk):
            stop = min(start + chunk, n_draws)
            out[start:stop, c] = _centroid_chunk_aucs(
                x_2d, times_m, n_dims, sub_labels[start:stop], lut_a, lut_b, subj
            )
    return out


def _centroid_chunk_task(
    task: tuple[int, int, int],
    x_2d: np.ndarray,
    times_m: np.ndarray,
    n_dims: int,
    luts: Sequence[tuple[np.ndarray, np.ndarray]],
    label_batches: Sequence[np.ndarray],
) -> tuple[int, int, int, np.ndarray]:
    c, start, stop = task
    lut_a, lut_b = luts[c]
    vals = _centroid_chunk_aucs(
        x_2d, times_m, n_dims, label_batches[c][start:stop], lut_a, lut_b
    )
    return c, start, stop, vals


def _centroid_member_aucs(
    result: TrajectoryResult,
    mask: np.ndarray,
    luts: Sequence[tuple[np.ndarray, np.ndarray]],
    label_batches: Sequence[np.ndarray],
    per_subject: bool,
    n_workers: int,
) -> np.ndarray:
    """Vectorized centroid-separation AUCs of shape ``(n_draws, n_contrasts)``."""
    times_m = result.times[mask]
    n_draws = label_batches[0].shape[0]
    n_dims = result.trajectories.shape[2]
    n_contrasts = len(luts)

    if per_subject:
        subject_rows = [
            (subj, np.flatnonzero(result.subjects == subj))
            for subj in np.unique(result.subjects)
        ]
        worker = partial(
            _centroid_subject_aucs,
            result=result,
            mask=mask,
            times_m=times_m,
            n_dims=n_dims,
            luts=luts,
            label_batches=label_batches,
            n_draws=n_draws,
        )
        return np.sum(_run_threaded(subject_rows, worker, n_workers), axis=0) / (
            len(subject_rows)
        )

    x_2d, chunk = _centered_trajectory_matrix(result.trajectories[:, mask, :])
    tasks = [
        (c, start, min(start + chunk, n_draws))
        for c in range(n_contrasts)
        for start in range(0, n_draws, chunk)
    ]
    worker = partial(
        _centroid_chunk_task,
        x_2d=x_2d,
        times_m=times_m,
        n_dims=n_dims,
        luts=luts,
        label_batches=label_batches,
    )
    out = np.empty((n_draws, n_contrasts), dtype=float)
    for c, start, stop, vals in _run_threaded(tasks, worker, n_workers):
        out[start:stop, c] = vals
    return out


def _check_blocks(result: TrajectoryResult, blocks: Any) -> np.ndarray:
    """Return ``blocks`` as one value per trajectory."""
    arr = np.asarray(blocks)
    if arr.shape != result.subjects.shape:
        raise ValueError(
            f"`blocks` must hold one value per trajectory "
            f"{result.subjects.shape}; got shape {arr.shape}."
        )
    return arr


def _parse_blocks(
    result: TrajectoryResult, blocks: Any, n_contrasts: int
) -> tuple[bool, list[np.ndarray | None]]:
    """Parse ``blocks`` into ``(shared, per_contrast_blocks)``."""
    if blocks is None:
        return True, [None]
    if isinstance(blocks, (str, bytes)):
        raise ValueError(
            f"`blocks` must hold one value per trajectory {result.subjects.shape} "
            f"or one entry per contrast ({n_contrasts}); got {type(blocks).__name__}."
        )
    if isinstance(blocks, np.ndarray) and blocks.ndim == 2:
        if blocks.shape[0] != n_contrasts:
            raise ValueError(
                f"`blocks` must have one row, or one row per contrast "
                f"({n_contrasts}); got shape {blocks.shape}."
            )
        return False, [_check_blocks(result, row) for row in blocks]
    if isinstance(blocks, Sequence) and len(blocks) > 0:
        items = list(blocks)
        per_contrast = all(
            item is None or (not isinstance(item, (str, bytes)) and np.ndim(item) == 1)
            for item in items
        )
        if per_contrast:
            if len(items) != n_contrasts:
                raise ValueError(
                    f"`blocks` must have one row, or one row per contrast "
                    f"({n_contrasts}); got {len(items)} entries."
                )
            return False, [
                None if item is None else _check_blocks(result, item) for item in items
            ]
    return True, [_check_blocks(result, blocks)]


def _contrast_group_codes(
    codes: np.ndarray, lut_a: np.ndarray, lut_b: np.ndarray
) -> np.ndarray:
    """Collapse condition codes to representative codes for group a, group b, other."""
    in_a = lut_a[codes]
    in_b = lut_b[codes]
    rep_a = int(np.flatnonzero(lut_a)[0])
    rep_b = int(np.flatnonzero(lut_b)[0])
    outside = ~(in_a | in_b)
    other = int(codes[outside][0]) if outside.any() else rep_a
    return np.where(in_a, rep_a, np.where(in_b, rep_b, other)).astype(codes.dtype)


def _check_strata(
    result: TrajectoryResult, strata: Any, per_subject: bool
) -> np.ndarray:
    """Return ``strata`` as one value per trajectory, nested in subjects if asked."""
    strata = np.asarray(strata)
    if strata.shape != result.subjects.shape:
        raise ValueError(
            f"`strata` must hold one value per trajectory "
            f"{result.subjects.shape}; got shape {strata.shape}."
        )
    if per_subject:
        subjects_per_stratum = pd.Series(result.subjects).groupby(strata).nunique()
        if subjects_per_stratum.max() > 1:
            raise ValueError(
                "per_subject=True needs strata nested in subjects, so every "
                "permutation keeps each subject's trials per group."
            )
    return strata


def _check_swappable(
    codes: np.ndarray,
    codes_a: np.ndarray,
    codes_b: np.ndarray,
    strata: np.ndarray,
    what: str,
) -> None:
    """Raise when a stratum holds contrast trials no permutation can move.

    A trial of the contrast leaves its group only by swapping with a trial of
    the other group, or of a condition outside the contrast, in its stratum.
    """
    group = np.where(
        np.isin(codes, codes_a), 0, np.where(np.isin(codes, codes_b), 1, 2)
    )
    per_stratum = pd.DataFrame({"stratum": strata, "group": group}).groupby(
        "stratum", sort=False
    )["group"]
    fixed = per_stratum.nunique().lt(2) & per_stratum.min().lt(2)
    if fixed.any():
        names = fixed.index[fixed].tolist()
        raise ValueError(
            f"{len(names)} strata hold trials of {what} whose group no permutation "
            f"can change, such as {names[:5]}: a stratum needs trials of both "
            "groups, or of a group and another condition. Check `strata`; for "
            "example subject x condition leaves every label fixed."
        )


def _check_finite(observed: float, null: np.ndarray, what: str) -> None:
    """Raise when a separation AUC is NaN, which leaves the p-value undefined."""
    if np.isnan(observed) or np.isnan(null).any():
        raise ValueError(
            f"The separation AUC of {what} is NaN: its trajectories have missing "
            "time points inside the window, so the p-value is undefined."
        )


def permutation_null_separation_auc(
    result: TrajectoryResult,
    group_a: Sequence,
    group_b: Sequence,
    n_perm: int = 200,
    rng: np.random.Generator | None = None,
    method: str = "centroid",
    window: tuple[float, float] | None = None,
    strata: Sequence | None = None,
    per_subject: bool = False,
) -> tuple[float, np.ndarray, float]:
    """Label-permutation test of between-group separation AUC.

    Parameters
    ----------
    result : TrajectoryResult
        The TrajectoryResult container holding trajectories and metadata.
    group_a, group_b : Sequence
        The condition labels to compare, as stored in ``result.conditions``
        (names or integers).
    n_perm : int, default=200
    rng : np.random.Generator, optional
    method : str, default="centroid"
        Separation method passed to :func:`trajectory_separation`. Any method
        that function supports may be used, e.g. ``"mahalanobis"``.
    window : tuple of float, optional
        Time window (tmin, tmax) to restrict the AUC calculation.
    strata : sequence, optional
        One stratum per trajectory; labels are permuted only inside a stratum
        (:func:`~coco_pipe.utils.permute_labels_within_strata`). Choose them so
        that only the tested factor moves: ``result.subjects`` for a
        within-subject test, or subject x class x side to test speed among
        speed x class x side conditions. By default labels are shuffled across
        all trajectories.
    per_subject : bool, default=False
        Average the separation curves of the subjects instead of separating
        the pooled trials. Needs strata nested in subjects.

    Returns
    -------
    observed_auc : float
    null_aucs : np.ndarray of shape (n_perm,)
        AUC values under ``n_perm`` random label permutations.
    p_value : float
        ``(1 + #(null_aucs >= observed_auc)) / (n_perm + 1)``.

    Raises
    ------
    ValueError
        If a label in ``group_a`` or ``group_b`` is not a condition of
        ``result``, ``strata`` does not fit or leaves trials of the contrast
        unable to change group, an AUC is NaN, or the null has zero spread.

    See Also
    --------
    permutation_familywise_separation_auc : Max-statistic correction over
        several results and contrasts.

    Notes
    -----
    By default the statistic is the separation of the pooled trials, for
    example the distance between the centroids of all group-a and all group-b
    trials. With ``per_subject=True`` it is the mean of the subjects' own
    separation curves, the subject as the unit; with few trials per subject
    that mean is biased upward by noise. Both are valid under permutation but
    measure different things.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if per_subject and strata is None:
        raise ValueError("per_subject=True needs strata nested in subjects.")

    codes_a = result._condition_codes_of(group_a)
    codes_b = result._condition_codes_of(group_b)
    _, codes = result._condition_coding()
    if strata is not None:
        strata = _check_strata(result, strata, per_subject)
    _check_swappable(
        codes,
        codes_a,
        codes_b,
        np.zeros(codes.size) if strata is None else strata,
        "the contrast",
    )
    mask = window_mask(result.times, window)
    n_cond = int(codes.max()) + 1
    codes_small = codes.astype(np.min_scalar_type(n_cond - 1))
    perms = (
        np.array([rng.permutation(codes_small) for _ in range(n_perm)])
        if strata is None
        else permute_labels_within_strata(
            codes_small, strata, random_state=rng, n_permutations=n_perm
        )
    )
    if method == "centroid" and np.isfinite(result.trajectories[:, mask, :]).all():
        luts = [_contrast_luts(n_cond, codes_a, codes_b)]
        observed = float(
            _centroid_member_aucs(
                result, mask, luts, [codes_small[None]], per_subject, 1
            )[0, 0]
        )
        null = _centroid_member_aucs(result, mask, luts, [perms], per_subject, 1)[:, 0]
    else:
        observed = _separation_auc(
            result, codes, codes_a, codes_b, method, mask, per_subject
        )
        null = np.array(
            [
                _separation_auc(result, p, codes_a, codes_b, method, mask, per_subject)
                for p in perms
            ],
            dtype=float,
        )
    _check_finite(observed, null, "the contrast")
    if np.ptp(null) == 0:
        raise ValueError(
            "The null has zero spread: no permutation changes the AUC. Check `strata`."
        )
    return observed, null, float((1 + np.sum(null >= observed)) / (n_perm + 1))


def _prepare_familywise_design(
    members: Sequence[tuple[Hashable, TrajectoryResult]],
    contrasts: Sequence[tuple[Any, Any]],
    strata: Any,
    blocks: Any,
    per_subject: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[tuple[str, np.ndarray, np.ndarray]],
    list[tuple[np.ndarray, np.ndarray]],
    bool,
    list[np.ndarray],
    list[np.ndarray | None],
]:
    reference = members[0][1]
    for key, member in members[1:]:
        if not (
            np.array_equal(member.subjects, reference.subjects)
            and np.array_equal(member.conditions, reference.conditions)
        ):
            raise ValueError(
                f"Result {key!r} does not hold the subjects and conditions of "
                f"{members[0][0]!r} in the same order."
            )
    strata_rows = np.asarray(strata)
    shared_strata = strata_rows.ndim == 1
    if not shared_strata and strata_rows.shape[0] != len(contrasts):
        raise ValueError(
            f"`strata` must have one row, or one row per contrast "
            f"({len(contrasts)}); got shape {strata_rows.shape}."
        )
    strata_per_contrast = [
        _check_strata(reference, row, per_subject)
        for row in (strata_rows[None] if shared_strata else strata_rows)
    ]
    shared_blocks, blocks_per_contrast = _parse_blocks(
        reference, blocks, len(contrasts)
    )
    shared = shared_strata and shared_blocks
    if not shared:
        if shared_strata:
            strata_per_contrast = strata_per_contrast * len(contrasts)
        if shared_blocks:
            blocks_per_contrast = blocks_per_contrast * len(contrasts)
    _, codes = reference._condition_coding()
    n_cond = int(codes.max()) + 1
    codes_small = codes.astype(np.min_scalar_type(n_cond - 1))
    coded = [
        (
            _contrast_name(group_a, group_b),
            reference._condition_codes_of(group_a),
            reference._condition_codes_of(group_b),
        )
        for group_a, group_b in contrasts
    ]
    for (name, a, b), row in zip(
        coded,
        strata_per_contrast * len(coded) if shared else strata_per_contrast,
        strict=True,
    ):
        _check_swappable(codes, a, b, row, repr(name))
    luts = [_contrast_luts(n_cond, a, b) for _, a, b in coded]
    return (
        codes,
        codes_small,
        coded,
        luts,
        shared,
        strata_per_contrast,
        blocks_per_contrast,
    )


def _draw_familywise_permutations(
    codes_small: np.ndarray,
    luts: Sequence[tuple[np.ndarray, np.ndarray]],
    shared: bool,
    strata_per_contrast: Sequence[np.ndarray],
    blocks_per_contrast: Sequence[np.ndarray | None],
    n_perm: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    if shared:
        b_row = blocks_per_contrast[0]
        perm_y = (
            _contrast_group_codes(codes_small, *luts[0])
            if b_row is not None and len(luts) == 1
            else codes_small
        )
        permuters = [label_permuter(perm_y, strata_per_contrast[0], b_row)[0]]
    else:
        permuters = [
            label_permuter(
                codes_small
                if b_row is None
                else _contrast_group_codes(codes_small, lut_a, lut_b),
                s_row,
                b_row,
            )[0]
            for (lut_a, lut_b), s_row, b_row in zip(
                luts, strata_per_contrast, blocks_per_contrast, strict=True
            )
        ]
    perm_draws = [
        np.empty((n_perm, codes_small.size), dtype=codes_small.dtype) for _ in permuters
    ]
    for i in range(n_perm):
        for s, draw in enumerate(permuters):
            perm_draws[s][i] = draw(rng)
    return perm_draws * len(luts) if shared else perm_draws


def _eval_non_centroid_perm(
    i: int,
    member: TrajectoryResult,
    mask: np.ndarray,
    coded: Sequence[tuple[str, np.ndarray, np.ndarray]],
    perm_labels: Sequence[np.ndarray],
    method: str,
    per_subject: bool,
) -> list[float]:
    return [
        _separation_auc(member, perm_labels[c][i], a, b, method, mask, per_subject)
        for c, (_, a, b) in enumerate(coded)
    ]


def _evaluate_familywise_aucs(
    members: Sequence[tuple[Hashable, TrajectoryResult]],
    masks: Mapping[Hashable, np.ndarray],
    codes: np.ndarray,
    codes_small: np.ndarray,
    coded: Sequence[tuple[str, np.ndarray, np.ndarray]],
    luts: Sequence[tuple[np.ndarray, np.ndarray]],
    perm_labels: Sequence[np.ndarray],
    method: str,
    per_subject: bool,
    n_perm: int,
    n_workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    obs_labels = [codes_small[None]] * len(coded)
    observed = np.empty((len(members), len(coded)), dtype=float)
    null_aucs = np.empty((n_perm, len(members), len(coded)), dtype=float)
    for m, (key, member) in enumerate(members):
        mask = masks[key]
        if method == "centroid" and np.isfinite(member.trajectories[:, mask, :]).all():
            observed[m] = _centroid_member_aucs(
                member, mask, luts, obs_labels, per_subject, 1
            )[0]
            null_aucs[:, m, :] = _centroid_member_aucs(
                member, mask, luts, perm_labels, per_subject, n_workers
            )
        else:
            observed[m] = [
                _separation_auc(member, codes, a, b, method, mask, per_subject)
                for _, a, b in coded
            ]
            worker = partial(
                _eval_non_centroid_perm,
                member=member,
                mask=mask,
                coded=coded,
                perm_labels=perm_labels,
                method=method,
                per_subject=per_subject,
            )
            null_aucs[:, m, :] = _run_threaded(range(n_perm), worker, n_workers)
    for m, (key, _) in enumerate(members):
        for c, (name, _, _) in enumerate(coded):
            _check_finite(observed[m, c], null_aucs[:, m, c], f"{key!r}, {name!r}")
    return observed, null_aucs


def permutation_familywise_separation_auc(
    results: Mapping[Hashable, TrajectoryResult],
    contrasts: Sequence[tuple[Any, Any]],
    strata: Any,
    n_perm: int = 1000,
    rng: np.random.Generator | None = None,
    method: str = "centroid",
    window: tuple[float, float] | None = None,
    per_subject: bool = False,
    standardize: bool = True,
    n_jobs: int = 1,
    blocks: Any | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Family-wise max-statistic test of separation AUC over results and contrasts.

    Each permutation relabels the trials inside ``strata`` and applies the
    same relabelling to every result. The null of the family is the maximum
    statistic over all results and contrasts per permutation, and each
    observed statistic gets a p-value corrected for the family-wise error
    rate. The trajectories are used as given: a reducer that produced them is
    not refit.

    Parameters
    ----------
    results : mapping of key to TrajectoryResult
        The family, such as one result per frequency band. Every result holds
        the same subjects and conditions in the same row order.
    contrasts : sequence of (group_a, group_b)
        Pairs of condition groups, each a label or a list of labels as stored
        in ``conditions``, such as ``(["famous", "unfamiliar"], "scrambled")``.
    strata : array-like of shape (n_trials,) or (n_contrasts, n_trials)
        Labels are permuted only inside a stratum. Choose them so that only
        the tested factor moves: subject x class x side to test speed among
        speed x class x side conditions. One row is shared by every contrast,
        and each permutation draws one relabelling for all of them. One row
        per contrast lets contrasts of different factors use their own strata;
        each permutation then draws one relabelling per contrast, which still
        controls the family-wise error, more conservatively.
    n_perm : int, default=1000
        Number of permutations.
    rng : np.random.Generator, optional
        Generator for the relabellings. Defaults to ``default_rng(0)``.
    method : str, default="centroid"
        Separation method passed to :func:`trajectory_separation`.
    window : tuple of float, optional
        Time window (tmin, tmax) of the AUC.
    per_subject : bool, default=False
        Average the separation curves of the subjects instead of separating
        the pooled trials. Needs strata nested in subjects.
    standardize : bool, default=True
        Take the maximum over ``z = (AUC - null mean) / null sd``, each
        (result, contrast) standardised by its own null, so results on
        different scales, such as one PCA per band, weigh equally. With
        ``False`` the maximum is over raw AUCs, which suits results on one
        scale.
    n_jobs : int, default=1
        Number of parallel worker threads (``-1`` uses all CPUs).
    blocks : array-like or sequence of array-like or None, optional
        Block id per trajectory (for example a run id) passed to
        :func:`~coco_pipe.utils.permute_labels_within_strata` so whole blocks
        swap labels inside each stratum instead of individual trials. Pass one
        1D array shared across all contrasts, or a sequence of length
        ``len(contrasts)`` whose entries are each a 1D block array or ``None``
        for trial-level shuffling on that contrast. When blocks apply to a
        single contrast, condition labels are collapsed to that contrast's
        group membership so each block only needs a single contrast group.

    Returns
    -------
    table : pd.DataFrame
        One row per (key, contrast): ``key``, ``contrast`` (``"A_vs_B"``, the
        labels of a group joined by ``"+"``), ``observed_auc``, ``null_mean``,
        ``null_sd``, ``z`` and ``p_fwer``,
        ``(1 + #(max_null >= statistic)) / (n_perm + 1)`` with the statistic
        ``z`` or ``observed_auc``.
    max_null : np.ndarray of shape (n_perm,)
        Maximum statistic over the family under each permutation.
    null_aucs : np.ndarray of shape (n_perm, n_results, n_contrasts)
        AUC of every result and contrast under each permutation.

    Raises
    ------
    ValueError
        If ``results`` or ``contrasts`` is empty, the results do not hold the
        same subjects and conditions in the same order, ``strata`` does not
        fit or leaves trials of a contrast unable to change group, a contrast
        names an unknown condition, an AUC is NaN, or a null has zero spread.

    See Also
    --------
    permutation_null_separation_auc : One result and one contrast.

    Notes
    -----
    The statistic is that of :func:`permutation_null_separation_auc`: the
    separation of the pooled trials by default, the mean of the subjects'
    separation curves with ``per_subject=True``.
    """
    if not results or not contrasts:
        raise ValueError("`results` and `contrasts` must each hold at least one entry.")
    n_workers = resolve_n_jobs(n_jobs)
    if rng is None:
        rng = np.random.default_rng(0)
    members = list(results.items())
    (
        codes,
        codes_small,
        coded,
        luts,
        shared,
        strata_per_contrast,
        blocks_per_contrast,
    ) = _prepare_familywise_design(members, contrasts, strata, blocks, per_subject)
    masks = {key: window_mask(member.times, window) for key, member in members}
    perm_labels = _draw_familywise_permutations(
        codes_small, luts, shared, strata_per_contrast, blocks_per_contrast, n_perm, rng
    )
    observed, null_aucs = _evaluate_familywise_aucs(
        members,
        masks,
        codes,
        codes_small,
        coded,
        luts,
        perm_labels,
        method,
        per_subject,
        n_perm,
        n_workers,
    )
    null_mean = null_aucs.mean(axis=0)
    null_sd = null_aucs.std(axis=0, ddof=1)
    constant = np.argwhere(null_sd == 0)
    if constant.size:
        m, c = constant[0]
        raise ValueError(
            f"The null of {members[m][0]!r}, {coded[c][0]!r} has zero spread: no "
            "permutation changes its AUC. Check `strata`."
        )
    z = (observed - null_mean) / null_sd
    if standardize:
        statistic = z
        max_null = ((null_aucs - null_mean) / null_sd).max(axis=(1, 2))
    else:
        statistic = observed
        max_null = null_aucs.max(axis=(1, 2))
    table = pd.DataFrame(
        [
            {
                "key": key,
                "contrast": name,
                "observed_auc": observed[m, c],
                "null_mean": null_mean[m, c],
                "null_sd": null_sd[m, c],
                "z": z[m, c],
                "p_fwer": (1 + np.sum(max_null >= statistic[m, c])) / (n_perm + 1),
            }
            for m, (key, _) in enumerate(members)
            for c, (name, _, _) in enumerate(coded)
        ]
    )
    return table, max_null, null_aucs


def _contrast_name(group_a: Any, group_b: Any) -> str:
    """Name a contrast ``"A_vs_B"``, joining the labels of a group by ``"+"``."""

    def _join(group: Any) -> str:
        return "+".join(str(label) for label in np.atleast_1d(np.asarray(group)))

    return f"{_join(group_a)}_vs_{_join(group_b)}"


_LAG_TIE_TOL = 1e-12
_COVARIATE_PERM_BATCH_SIZE = 512


def _unit_norm_rows(arr: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-norm rows along axis 1; non-finite or flat slices stay NaN."""
    finite = np.all(np.isfinite(arr), axis=1, keepdims=True)
    safe = np.where(finite, arr, 0.0)
    centered = safe - np.mean(safe, axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    ok = finite & (norm > 0.0)
    return np.where(ok, centered / np.where(ok, norm, 1.0), np.nan)


def leave_one_out_lag(
    curves: np.ndarray,
    times: np.ndarray,
    *,
    window: tuple[float, float],
    max_lag_s: float,
) -> dict[str, np.ndarray]:
    """Leave-one-subject-out Pearson cross-correlation lag against the remaining mean.

    Correlates ``y_i(t + lag)`` with ``T_{-i}(t)``, the mean curve of the other
    subjects, over ``t`` in ``window``, for every lag on the time grid in
    ``[-max_lag_s, max_lag_s]``. A positive lag means that the subject's curve
    occurs later than the mean of the others.

    Parameters
    ----------
    curves : np.ndarray of shape (n_subjects, n_times, n_targets)
        One curve per subject and target, such as a component or a region.
    times : np.ndarray of shape (n_times,)
        Evenly spaced time coordinates, in seconds.
    window : tuple of (float, float)
        Inclusive ``(tmin, tmax)`` of the template. ``times`` must cover it
        with ``max_lag_s`` added on both sides.
    max_lag_s : float
        Largest lag tried in each direction, in seconds.

    Returns
    -------
    dict of str to np.ndarray of shape (n_subjects, n_targets)
        ``lags``: lag of the largest correlation, in seconds (the first one
        when tied). ``peak_correlation``: that correlation. ``at_edge``: the
        largest correlation is at ``-max_lag_s`` or ``max_lag_s``. ``tied``:
        several lags share it. ``valid``: it is finite, not at an edge and not
        tied. Lag and correlation are NaN when no lag has a finite correlation.

    Raises
    ------
    ValueError
        If ``curves`` is not 3D or holds fewer than 2 subjects, ``times`` does
        not match it or does not increase, ``max_lag_s`` is shorter than one
        time step, or ``window`` holds fewer than 3 samples or leaves ``times``
        once extended by ``max_lag_s``.
    """
    arr = np.asarray(curves, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"`curves` must be 3D; got shape {arr.shape}.")
    n_sub, n_times, n_targets = arr.shape
    if n_sub < 2:
        raise ValueError(f"`curves` needs at least 2 subjects; got {n_sub}.")
    t_arr = np.asarray(times, dtype=float)
    if t_arr.ndim != 1 or t_arr.shape[0] != n_times or n_times < 3:
        raise ValueError(
            "`times` must be 1D with length matching `curves` axis 1 (>=3)."
        )
    step = float(np.median(np.diff(t_arr)))
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"`times` must be strictly increasing; got step {step!r}.")
    if not np.isfinite(max_lag_s) or max_lag_s <= 0.0:
        raise ValueError(f"`max_lag_s` must be positive; got {max_lag_s!r}.")
    max_steps = round(float(max_lag_s) / step)
    if max_steps < 1:
        raise ValueError("`max_lag_s` must cover at least one time step.")
    win_idx = np.flatnonzero(window_mask(t_arr, window, tol=1e-9))
    if win_idx.size < 3:
        raise ValueError("`window` must contain at least 3 time samples.")
    if win_idx[0] - max_steps < 0 or win_idx[-1] + max_steps >= n_times:
        raise ValueError("`window` expanded by `max_lag_s` falls outside `times`.")

    win_vals = arr[:, win_idx, :]
    finite_win = np.all(np.isfinite(win_vals), axis=1)
    safe_win = np.where(finite_win[:, None, :], win_vals, 0.0)
    loo_count = finite_win.sum(axis=0)[None, :] - finite_win
    loo_sum = safe_win.sum(axis=0)[None, :, :] - safe_win
    denom = np.where(loo_count[:, None, :] > 0, loo_count[:, None, :], 1.0)
    u_tmpl = _unit_norm_rows(
        np.where(loo_count[:, None, :] > 0, loo_sum / denom, np.nan)
    )
    offsets = np.arange(-max_steps, max_steps + 1, dtype=int)
    lag_grid = np.round(offsets * step, 6)
    corrs = np.empty((offsets.size, n_sub, n_targets), dtype=float)
    for k_idx, offset in enumerate(offsets):
        corrs[k_idx] = np.sum(
            _unit_norm_rows(arr[:, win_idx + offset, :]) * u_tmpl, axis=1
        )

    finite_c = np.isfinite(corrs)
    any_fin = finite_c.any(axis=0)
    best_r = np.where(
        any_fin, np.max(np.where(finite_c, corrs, -np.inf), axis=0), np.nan
    )
    is_peak = finite_c & (corrs >= best_r[None, :, :] - _LAG_TIE_TOL)
    tied = is_peak.sum(axis=0) > 1
    at_edge = any_fin & (is_peak[0] | is_peak[-1])
    lags = np.where(any_fin, lag_grid[np.argmax(is_peak, axis=0)], np.nan)
    return {
        "lags": lags,
        "peak_correlation": best_r,
        "valid": any_fin & (~tied) & (~at_edge),
        "at_edge": at_edge,
        "tied": tied,
    }


@dataclass(frozen=True)
class _CovariateClusterState:
    x0: np.ndarray
    mask_f: np.ndarray
    yc: np.ndarray
    ss_y: np.ndarray
    n_u: np.ndarray
    df_u: np.ndarray
    t_crit: np.ndarray
    adj: sparse.csr_matrix


def _covariate_t_stats(
    x_mat: np.ndarray, state: _CovariateClusterState
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized OLS slopes and t-statistics for rows of ``x_mat`` against ``yc``."""
    sum_x = x_mat @ state.mask_f
    sum_x2 = (x_mat * x_mat) @ state.mask_f
    n_safe = np.where(state.n_u > 0, state.n_u, 1.0)
    ss_x = np.maximum(sum_x2 - (sum_x * sum_x) / n_safe, 0.0)
    s_xy = x_mat @ state.yc
    denom = ss_x * state.ss_y
    ok = (state.n_u >= 3) & (denom > 0.0)
    slope = np.where(ss_x > 0.0, s_xy / np.where(ss_x > 0.0, ss_x, 1.0), np.nan)
    r2 = np.where(ok, np.clip((s_xy * s_xy) / np.where(ok, denom, 1.0), 0.0, 1.0), 0.0)
    t_vals = np.where(
        ok,
        np.sign(s_xy) * np.sqrt(state.df_u * r2 / np.maximum(1.0 - r2, 1e-15)),
        0.0,
    )
    return slope, t_vals


def _signed_spatial_clusters(
    t_row: np.ndarray,
    t_crit: np.ndarray,
    adj: sparse.csr_matrix,
) -> list[tuple[np.ndarray, float]]:
    """Sign-separated clusters above ``t_crit``, returning ``(members, mass)``."""
    found: list[tuple[np.ndarray, float]] = []
    for mask in (t_row > t_crit, t_row < -t_crit):
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        if idx.size == 1:
            found.append((idx, float(t_row[idx[0]])))
            continue
        n_comp, comp_labels = connected_components(adj[idx][:, idx], directed=False)
        for comp in range(n_comp):
            members = idx[comp_labels == comp]
            found.append((members, float(t_row[members].sum())))
    return found


def _covariate_placeholder(
    n_sub: int, forming_p: float, forming_t: float
) -> pd.DataFrame:
    """Single ``cluster_idx=0`` row for covariate spatial cluster tables."""
    return pd.DataFrame(
        [
            {
                "n_subjects": n_sub,
                "cluster_forming_p": float(forming_p),
                "cluster_forming_t": float(forming_t),
                "cluster_idx": 0,
                "n_regions": 0,
                "peak_region": "",
                "regions": "",
                "mean_slope": float("nan"),
                "cluster_mass": float("nan"),
                "p_cluster": float("nan"),
            }
        ]
    )


def _validate_covariate_inputs(
    y: np.ndarray,
    x: np.ndarray,
    adjacency: Any,
    space_labels: Sequence[str] | None,
    valid_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, sparse.csr_matrix, list[str], np.ndarray]:
    """Validate input shapes for :func:`permutation_covariate_cluster_table`."""
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float).ravel()
    if y_arr.ndim != 2 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError("`y` must be 2D with axis 0 matching 1D `x`.")
    adj = sparse.csr_matrix(adjacency)
    n_space = y_arr.shape[1]
    if adj.shape != (n_space, n_space):
        raise ValueError(
            f"`adjacency` shape {adj.shape} must match ({n_space}, {n_space})."
        )
    labels = (
        [str(i) for i in range(n_space)]
        if space_labels is None
        else [str(s) for s in space_labels]
    )
    if len(labels) != n_space:
        raise ValueError("`space_labels` length must match `y` axis 1.")
    v_mask = (
        np.ones(n_space, dtype=bool)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=bool)
    )
    if v_mask.shape != (n_space,):
        raise ValueError("`valid_mask` length must match `y` axis 1.")
    return y_arr, x_arr, adj, labels, v_mask


def _permute_covariate_max_mass(
    state: _CovariateClusterState,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Null distribution of maximum absolute sign-separated spatial cluster mass."""
    n_sub = state.x0.size
    max_null = np.zeros(n_perm, dtype=float)
    for start in range(0, n_perm, _COVARIATE_PERM_BATCH_SIZE):
        size = min(_COVARIATE_PERM_BATCH_SIZE, n_perm - start)
        x_perm = rng.permuted(np.broadcast_to(state.x0, (size, n_sub)), axis=1)
        _, t_perm = _covariate_t_stats(x_perm, state)
        hits = (np.abs(t_perm) > state.t_crit[None, :]).any(axis=1)
        for r_i in np.flatnonzero(hits):
            cl = _signed_spatial_clusters(t_perm[r_i], state.t_crit, state.adj)
            if cl:
                max_null[start + r_i] = max(abs(mass) for _, mass in cl)
    return max_null


def permutation_covariate_cluster_table(
    y: np.ndarray,
    x: np.ndarray,
    *,
    adjacency: Any,
    space_labels: Sequence[str] | None = None,
    null_slope: float = 0.0,
    valid_mask: np.ndarray | None = None,
    cluster_forming_p: float = 0.05,
    n_permutations: int = 10_000,
    random_state: int | np.random.Generator | None = 0,
) -> pd.DataFrame:
    """Spatial cluster permutation test for between-subject OLS slopes on a covariate.

    Removes ``null_slope * x`` from ``y``, regresses the result on ``x`` at every
    spatial target, and groups adjacent targets whose slope t-statistics exceed
    the two-sided cluster-forming threshold with the same sign. Each permutation
    shuffles ``x`` across subjects, one shuffle shared by all targets, and keeps
    the largest absolute cluster mass (sum of t).

    Parameters
    ----------
    y : np.ndarray of shape (n_subjects, n_space)
        Outcome per subject and spatial target. Non-finite values are left out
        of their target.
    x : np.ndarray of shape (n_subjects,)
        Covariate. Subjects with a non-finite value are left out.
    adjacency : array-like or sparse matrix of shape (n_space, n_space)
        Non-zero entries join neighbouring targets.
    space_labels : sequence of str, optional
        Names of the spatial targets. Defaults to their positions.
    null_slope : float, default=0.0
        Slope under the null hypothesis.
    valid_mask : np.ndarray of shape (n_space,), optional
        ``True`` for the targets to test. All by default.
    cluster_forming_p : float, default=0.05
        Two-sided p-value of the cluster-forming threshold.
    n_permutations : int, default=10_000
        Number of permutations.
    random_state : int, numpy.random.Generator or None, default=0
        Seed or generator for the permutations.

    Returns
    -------
    pd.DataFrame
        One row per cluster: ``n_subjects``, ``cluster_forming_p``,
        ``cluster_forming_t`` (median threshold over the tested targets),
        ``cluster_idx`` (from 1), ``n_regions``, ``peak_region``, ``regions``
        (labels joined by ``";"``), ``mean_slope`` (of ``y`` on ``x``, before
        ``null_slope`` is removed), ``cluster_mass`` and ``p_cluster``,
        ``(1 + #(max_null >= |mass|)) / (n_permutations + 1)``. Without a
        cluster, a single row has ``cluster_idx`` 0 and NaN statistics; its
        ``cluster_forming_t`` is also NaN when nothing can be tested (fewer
        than 3 subjects, constant ``x``, or no target with 3 finite values).

    Raises
    ------
    ValueError
        If ``y`` is not 2D with one row per value of ``x``, or ``adjacency``,
        ``space_labels`` or ``valid_mask`` does not match its columns.
    """
    y_arr, x_arr, adj, labels, v_mask = _validate_covariate_inputs(
        y, x, adjacency, space_labels, valid_mask
    )
    x_ok = np.isfinite(x_arr)
    x_use = x_arr[x_ok]
    y_use = y_arr[x_ok]
    n_sub = int(x_use.size)
    y_adj = y_use - float(null_slope) * x_use[:, None]
    finite_y = np.isfinite(y_adj) & v_mask[None, :]
    n_u = finite_y.sum(axis=0)
    testable = v_mask & (n_u >= 3)
    if n_sub < 3 or np.ptp(x_use) == 0.0 or not testable.any():
        return _covariate_placeholder(n_sub, cluster_forming_p, np.nan)

    df_u = np.where(testable, n_u - 2.0, 1.0)
    t_crit = np.where(testable, t.ppf(1.0 - cluster_forming_p / 2.0, df_u), np.inf)
    rep_thresh = float(np.median(t_crit[testable]))
    mask_f = finite_y.astype(float)
    y_mean = np.where(
        testable,
        np.where(finite_y, y_adj, 0.0).sum(axis=0) / np.where(testable, n_u, 1.0),
        0.0,
    )
    yc = np.where(finite_y, y_adj - y_mean[None, :], 0.0)
    state = _CovariateClusterState(
        x0=x_use - x_use.mean(),
        mask_f=mask_f,
        yc=yc,
        ss_y=(yc * yc).sum(axis=0),
        n_u=n_u,
        df_u=df_u,
        t_crit=t_crit,
        adj=adj,
    )
    obs_adj_slope, t_obs = _covariate_t_stats(state.x0[None, :], state)
    obs_slopes = obs_adj_slope[0] + float(null_slope)
    t_obs_1d = np.where(testable, t_obs[0], 0.0)
    observed = _signed_spatial_clusters(t_obs_1d, t_crit, adj)
    if not observed:
        return _covariate_placeholder(n_sub, cluster_forming_p, rep_thresh)

    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    n_perm = int(n_permutations)
    max_null = _permute_covariate_max_mass(state, n_perm, rng)
    rows = [
        {
            "n_subjects": n_sub,
            "cluster_forming_p": float(cluster_forming_p),
            "cluster_forming_t": rep_thresh,
            "cluster_idx": cl_idx,
            "n_regions": int(members.size),
            "peak_region": labels[
                int(members[int(np.argmax(np.abs(t_obs_1d[members])))])
            ],
            "regions": ";".join(labels[m] for m in members),
            "mean_slope": float(np.nanmean(obs_slopes[members])),
            "cluster_mass": float(mass),
            "p_cluster": float((1 + np.sum(max_null >= abs(mass))) / (n_perm + 1)),
        }
        for cl_idx, (members, mass) in enumerate(observed, start=1)
    ]
    return pd.DataFrame(rows)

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
window_mask
    Boolean mask selecting time points inside an inclusive window.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .result import TrajectoryResult

from collections.abc import Hashable, Mapping, Sequence
from functools import partial
from itertools import combinations
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, ttest_rel
from threadpoolctl import threadpool_limits

from coco_pipe.utils import (
    label_permuter,
    permute_labels_within_strata,
    resolve_n_jobs,
)

from .geometry import trajectory_separation

__all__ = [
    "grouped_condition_stats",
    "paired_condition_stats",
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

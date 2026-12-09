"""Linear basis projection, explained variance, and component stability."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from ..analysis import match_components

__all__ = [
    "component_stability",
    "leave_one_out_stability",
    "project_basis",
    "projected_explained_variance",
    "split_half_stability",
]


def _validate_basis_inputs(
    X: np.ndarray,
    components: np.ndarray,
    mean: np.ndarray,
    *,
    dtype: np.dtype[Any] | type[np.floating[Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate shapes and cast inputs for basis projection and variance."""
    arr = np.asarray(X, dtype=dtype)
    comp = np.asarray(components, dtype=dtype)
    mu = np.asarray(mean, dtype=dtype)
    if comp.ndim != 2 or comp.size == 0:
        raise ValueError(f"`components` must be non-empty 2D; got {comp.shape}.")
    n_feat = comp.shape[1]
    if mu.shape != (n_feat,) or arr.ndim < 1 or arr.shape[-1] != n_feat:
        raise ValueError(
            f"Expected `mean` shape ({n_feat},) and `X` trailing dim {n_feat}; "
            f"got {mu.shape} and {arr.shape}."
        )
    return arr, comp, mu


def _stability_summary(abs_cos: np.ndarray) -> dict[str, np.ndarray]:
    """Return median, 5th-percentile, and minimum absolute cosines across pairs."""
    return {
        "median_abs_cos": np.median(abs_cos, axis=0),
        "q05_abs_cos": np.quantile(abs_cos, 0.05, axis=0),
        "min_abs_cos": np.min(abs_cos, axis=0),
    }


def project_basis(
    X: np.ndarray, components: np.ndarray, mean: np.ndarray
) -> np.ndarray:
    """Project ``X`` onto centered basis vectors ``components``.

    Centers ``X`` ``(..., n_features)`` on ``mean`` ``(n_features,)`` and
    projects along the rows of ``components`` ``(n_components, n_features)``.
    Any trailing-axis row containing a non-finite value (``NaN`` or ``±inf``)
    yields all ``NaN`` in the output; finite rows compute
    ``(X - mean) @ components.T``.

    Parameters
    ----------
    X : np.ndarray
        Input array of shape ``(..., n_features)``. Floating dtypes are
        preserved (e.g. ``float32`` stays ``float32``); non-floating dtypes
        promote to ``float64``.
    components : np.ndarray
        Basis vectors per row (typically orthonormal) with shape
        ``(n_components, n_features)``.
    mean : np.ndarray
        Feature-wise center of shape ``(n_features,)`` subtracted before
        projection.

    Returns
    -------
    np.ndarray
        Projected coordinates of shape ``(..., n_components)`` with the
        resolved floating dtype.
    """
    raw = np.asarray(X)
    dtype = raw.dtype if np.issubdtype(raw.dtype, np.floating) else np.float64
    arr, comp, mu = _validate_basis_inputs(raw, components, mean, dtype=dtype)
    n_comp, n_feat = comp.shape
    flat = arr.reshape(-1, n_feat)
    finite = np.all(np.isfinite(flat), axis=1)
    if finite.all():
        proj = (flat - mu) @ comp.T
    else:
        proj = np.full((flat.shape[0], n_comp), np.nan, dtype=dtype)
        if finite.any():
            proj[finite] = (flat[finite] - mu) @ comp.T
    return proj.reshape(*arr.shape[:-1], n_comp)


def projected_explained_variance(
    X: np.ndarray, components: np.ndarray, mean: np.ndarray
) -> np.ndarray:
    """Fraction of squared deviation of ``X`` around ``mean`` along ``components``.

    Leading axes of ``X`` ``(..., n_features)`` are flattened and rows with any
    non-finite value are excluded. ``components`` ``(n_components, n_features)``
    holds orthonormal basis vectors per row; ``mean`` has shape ``(n_features,)``.

    Returns
    -------
    np.ndarray
        1-D array of shape ``(n_components,)`` giving each component's fraction
        of ``sum((X - mean) ** 2)``, or all ``NaN`` when no finite rows remain
        or total squared deviation is zero.
    """
    arr, comp, mu = _validate_basis_inputs(X, components, mean, dtype=np.float64)
    n_comp, n_feat = comp.shape
    flat = arr.reshape(-1, n_feat)
    centered = flat[np.all(np.isfinite(flat), axis=1)] - mu
    total_ss = float(np.sum(centered**2))
    if total_ss <= 0.0:
        return np.full(n_comp, np.nan)
    return np.sum((centered @ comp.T) ** 2, axis=0) / total_ss


def component_stability(
    pairs: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    n_reference: int | None = None,
) -> dict[str, np.ndarray]:
    """Match ``(reference, candidate)`` component pairs and summarize stability.

    Applies :func:`~coco_pipe.dim_reduction.analysis.match_components` to each
    pair in ``pairs``, optionally restricting matching to the leading
    ``n_reference`` reference rows.

    Returns
    -------
    dict[str, np.ndarray]
        Stacked ``abs_cosines``, ``matched_indices``, ``rank_shifts``, and ``signs``
        of shape ``(n_pairs, k)``, plus ``median_abs_cos``, ``q05_abs_cos``, and
        ``min_abs_cos`` of shape ``(k,)`` across pairs.
    """
    matches = [
        match_components(ref, cand, n_reference=n_reference) for ref, cand in pairs
    ]
    if not matches:
        raise ValueError("`pairs` must contain at least one pair.")
    abs_cos = np.stack([m["abs_cosines"] for m in matches], axis=0)
    return {
        "abs_cosines": abs_cos,
        "matched_indices": np.stack([m["matched_indices"] for m in matches], axis=0),
        "rank_shifts": np.stack([m["rank_shifts"] for m in matches], axis=0),
        "signs": np.stack([m["signs"] for m in matches], axis=0),
        **_stability_summary(abs_cos),
    }


def leave_one_out_stability(
    X: np.ndarray,
    fit_fn: Callable[[np.ndarray], np.ndarray],
    reference: np.ndarray,
    *,
    n_reference: int | None = None,
) -> dict[str, np.ndarray]:
    """Match leave-one-group-out refits against ``reference`` components.

    For each group ``i`` along axis 0 of ``X`` ``(n_groups, ...)``, computes the
    leave-one-out mean ``(sum(X, axis=0) - X[i]) / (n_groups - 1)`` in
    ``float64``, passes it to ``fit_fn`` to obtain candidate loadings, and
    summarizes alignment with :func:`component_stability`.

    Parameters
    ----------
    X : np.ndarray
        Per-group arrays of shape ``(n_groups, ...)`` with ``n_groups >= 3``.
    fit_fn : callable
        Callable taking one averaged array of shape ``X.shape[1:]`` and
        returning a 2-D component loading matrix ``(n_components, n_features)``.
    reference : np.ndarray
        Reference component loading matrix of shape ``(k_ref, n_features)``.
    n_reference : int, optional
        Number of leading reference components to match. Defaults to all rows
        of ``reference``.

    Returns
    -------
    dict[str, np.ndarray]
        Output of :func:`component_stability` across the ``n_groups`` refits.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[0] < 3:
        raise ValueError(
            f"`X` must have shape (n_groups, ...) with n_groups >= 3; got {arr.shape}."
        )
    n_groups = arr.shape[0]
    total = arr.sum(axis=0, dtype=np.float64)
    return component_stability(
        (
            (reference, fit_fn((total - arr[i]) / (n_groups - 1)))
            for i in range(n_groups)
        ),
        n_reference=n_reference,
    )


def split_half_stability(
    X: np.ndarray,
    fit_fn: Callable[[np.ndarray], np.ndarray],
    *,
    reference: np.ndarray | None = None,
    n_splits: int = 200,
    n_reference: int | None = None,
    random_state: int | None = 0,
) -> dict[str, np.ndarray]:
    """Estimate component stability across random split-half refits.

    Draws ``n_splits`` random permutations of the ``n_groups`` entries along
    axis 0 of ``X``, splits each permutation at ``n_groups // 2``, averages each
    half in ``float64``, and fits candidate loadings with ``fit_fn``.

    When ``reference`` is ``None``, the two halves are matched directly with
    :func:`component_stability`. When ``reference`` is provided, both halves are
    matched to ``reference`` via
    :func:`~coco_pipe.dim_reduction.analysis.match_components`, aligned to the
    reference orientation, and compared row-wise between halves so index ``i``
    always corresponds to reference component ``i``.

    Parameters
    ----------
    X : np.ndarray
        Per-group arrays of shape ``(n_groups, ...)`` with ``n_groups >= 4``.
    fit_fn : callable
        Callable taking one averaged array of shape ``X.shape[1:]`` and
        returning a 2-D component loading matrix ``(n_components, n_features)``.
    reference : np.ndarray, optional
        Reference component loadings of shape ``(k_ref, n_features)`` used to
        align both halves before comparing them.
    n_splits : int, default=200
        Number of random split-half partitions (must be >= 1).
    n_reference : int, optional
        Number of leading reference components to match (or leading rows of the
        first half when ``reference is None``).
    random_state : int, optional
        Seed passed to :func:`numpy.random.default_rng`.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with ``abs_cosines`` ``(n_splits, k)``, ``signs``
        ``(n_splits, k)``, ``median_abs_cos`` ``(k,)``, ``q05_abs_cos``
        ``(k,)``, ``min_abs_cos`` ``(k,)``, and ``splits``
        ``(n_splits, n_groups)`` (``int32``). When ``reference is None``,
        ``matched_indices`` and ``rank_shifts`` have shape ``(n_splits, k)``;
        when ``reference`` is given, they have shape ``(n_splits, k, 2)``
        (``int64``) holding half 1 and half 2 matches to ``reference``.
    """
    arr = np.asarray(X)
    if arr.ndim < 2 or arr.shape[0] < 4:
        raise ValueError(
            f"`X` must have shape (n_groups, ...) with n_groups >= 4; got {arr.shape}."
        )
    if n_splits < 1:
        raise ValueError(f"`n_splits` must be >= 1; got {n_splits}.")
    n_groups = arr.shape[0]
    half = n_groups // 2
    rng = np.random.default_rng(random_state)
    splits = np.array(
        [rng.permutation(n_groups) for _ in range(n_splits)], dtype=np.int32
    )

    if reference is None:
        out = component_stability(
            (
                (
                    fit_fn(arr[perm[:half]].mean(axis=0, dtype=np.float64)),
                    fit_fn(arr[perm[half:]].mean(axis=0, dtype=np.float64)),
                )
                for perm in splits
            ),
            n_reference=n_reference,
        )
        out["splits"] = splits
        return out

    abs_cos_rows: list[np.ndarray] = []
    matched_rows: list[np.ndarray] = []
    shift_rows: list[np.ndarray] = []
    sign_rows: list[np.ndarray] = []
    for perm in splits:
        c1 = np.asarray(
            fit_fn(arr[perm[:half]].mean(axis=0, dtype=np.float64)), dtype=np.float64
        )
        c2 = np.asarray(
            fit_fn(arr[perm[half:]].mean(axis=0, dtype=np.float64)), dtype=np.float64
        )
        m1 = match_components(reference, c1, n_reference=n_reference)
        m2 = match_components(reference, c2, n_reference=n_reference)
        u = m1["signs"][:, None] * c1[m1["matched_indices"]]
        v = m2["signs"][:, None] * c2[m2["matched_indices"]]
        u_hat = u / np.linalg.norm(u, axis=1, keepdims=True)
        v_hat = v / np.linalg.norm(v, axis=1, keepdims=True)
        dot = np.sum(u_hat * v_hat, axis=1)
        abs_cos_rows.append(np.clip(np.abs(dot), 0.0, 1.0))
        sign_rows.append(np.where(dot >= 0.0, 1.0, -1.0))
        matched_rows.append(
            np.stack([m1["matched_indices"], m2["matched_indices"]], axis=-1)
        )
        shift_rows.append(np.stack([m1["rank_shifts"], m2["rank_shifts"]], axis=-1))

    abs_cos = np.stack(abs_cos_rows, axis=0)
    return {
        "abs_cosines": abs_cos,
        "matched_indices": np.stack(matched_rows, axis=0).astype(np.int64, copy=False),
        "rank_shifts": np.stack(shift_rows, axis=0).astype(np.int64, copy=False),
        "signs": np.stack(sign_rows, axis=0),
        **_stability_summary(abs_cos),
        "splits": splits,
    }

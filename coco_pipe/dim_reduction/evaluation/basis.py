"""Linear basis explained variance and component stability."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..analysis import match_components

__all__ = ["component_stability", "projected_explained_variance"]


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
    comp = np.asarray(components, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    arr = np.asarray(X, dtype=np.float64)
    if comp.ndim != 2 or comp.size == 0:
        raise ValueError(f"`components` must be non-empty 2D; got {comp.shape}.")
    n_comp, n_feat = comp.shape
    if mu.shape != (n_feat,) or arr.ndim < 1 or arr.shape[-1] != n_feat:
        raise ValueError(
            f"Expected `mean` shape ({n_feat},) and `X` trailing dim {n_feat}; "
            f"got {mu.shape} and {arr.shape}."
        )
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

    Applies :func:`~coco_pipe.dim_reduction.match_components` to each pair in
    ``pairs``, optionally restricting matching to the leading ``n_reference``
    reference rows.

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
        "median_abs_cos": np.median(abs_cos, axis=0),
        "q05_abs_cos": np.quantile(abs_cos, 0.05, axis=0),
        "min_abs_cos": np.min(abs_cos, axis=0),
    }

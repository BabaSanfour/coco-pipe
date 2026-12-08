"""
Trajectory geometry metrics and smoothing utilities.

This module provides small, generic helpers for analyzing ordered trajectories
in embedded spaces. The functions are reducer-agnostic and operate on standard
NumPy arrays rather than domain-specific container types.

Functions
---------
moving_average
    Smooth a one-dimensional timecourse with a valid-mode moving average.
smooth_trajectory
    Smooth trajectories along time with a zero-phase Gaussian kernel.
trajectory_acceleration
    Compute instantaneous acceleration magnitude from second-order derivatives.
trajectory_jerk
    Compute instantaneous jerk magnitude (derivative of acceleration).
trajectory_speed
    Compute instantaneous speed from first-order trajectory differences.
trajectory_curvature
    Compute geometric curvature from first- and second-order derivatives.
trajectory_dispersion
    Compute within-group trajectory spread across time.
trajectory_displacement
    Compute displacement from the initial trajectory state across time.
trajectory_path_length
    Compute total or cumulative path length.
trajectory_separation
    Compute time-resolved group separation across time using a selected method.
trajectory_tortuosity
    Compute the ratio between path length and net displacement.
trajectory_turn_time
    Estimate trajectory turn-time latency by two-segment piecewise-linear regression.
trajectory_turning_angle
    Compute local turning angles between consecutive trajectory segments.

Notes
-----
A NaN coordinate marks a missing time point. It propagates: every value
computed from it is NaN, so a gap never counts as zero length, zero speed or a
straight step. Handle gaps (drop the trajectory, interpolate) before calling
these functions when a finite value is needed.

Author: Hamza Abdelhedi (hamza.abdelhedi@umontreal.ca)
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = [
    "moving_average",
    "smooth_trajectory",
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
]


def _uniform_time_step(time: np.ndarray) -> float:
    """Return the uniform positive step of a 1D strictly increasing time axis."""
    time_arr = np.asarray(time, dtype=float)
    if time_arr.ndim != 1 or time_arr.size < 2:
        raise ValueError("`time` must be a 1D array with at least two time points.")
    diffs = np.diff(time_arr)
    if not np.all(np.isfinite(diffs)) or np.any(diffs <= 0):
        raise ValueError("`time` must be finite and strictly increasing.")
    if not np.allclose(diffs, diffs[0], rtol=1e-4, atol=1e-9):
        raise ValueError("`time` must be uniformly spaced for this metric.")
    return float(diffs[0])


def _validate_trajectory_array(traj: np.ndarray, min_timepoints: int = 2) -> np.ndarray:
    """Validate generic trajectory inputs with time on axis ``-2``."""
    traj = np.asarray(traj, dtype=float)
    if traj.ndim < 2:
        raise ValueError("`traj` must be at least 2D with shape (..., time, dims).")
    if traj.shape[-2] < min_timepoints:
        msg = f"Trajectory must contain at least {min_timepoints} time points."
        raise ValueError(msg)
    return traj


def _validate_trial_trajectory_labels(
    traj: np.ndarray,
    labels: np.ndarray | None = None,
    min_unique_labels: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Validate trial-wise trajectories and optional trial labels."""
    traj = np.asarray(traj, dtype=float)
    if traj.ndim != 3:
        raise ValueError("`traj` must have shape (n_trials, n_times, n_dims).")

    if labels is None:
        return traj, None, np.array([])

    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1:
        raise ValueError("`labels` must be a 1D array of trial labels.")
    if labels_arr.shape[0] != traj.shape[0]:
        raise ValueError("`labels` must have one entry per trial in `traj`.")

    unique_labels = np.unique(labels_arr)
    if unique_labels.size < min_unique_labels:
        raise ValueError(
            f"At least {min_unique_labels} unique labels are required for this metric."
        )
    return traj, labels_arr, unique_labels


def _centroid_dispersion(samples: np.ndarray) -> np.ndarray:
    """Return RMS distance to the centroid at each time point."""
    centroid = np.mean(samples, axis=0)
    sq_dist = np.sum((samples - centroid) ** 2, axis=-1)
    return np.sqrt(np.mean(sq_dist, axis=0))


def _pairwise_distances(points_a: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    """Compute Euclidean pairwise distances between two point clouds."""
    diffs = points_a[:, None, :] - points_b[None, :, :]
    return np.linalg.norm(diffs, axis=-1)


def _mean_self_pairwise_distance(points: np.ndarray) -> float:
    """Return the mean pairwise distance within one point cloud."""
    if points.shape[0] == 0:
        return 0.0
    distances = _pairwise_distances(points, points)
    return float(np.mean(distances))


def _nearest_within_distances(points: np.ndarray) -> np.ndarray:
    """Return nearest-neighbor distances within one label group."""
    if points.shape[0] <= 1:
        return np.zeros(points.shape[0], dtype=float)
    distances = _pairwise_distances(points, points)
    np.fill_diagonal(distances, np.inf)
    return np.min(distances, axis=1)


def _pairwise_label_timecourses(
    traj: np.ndarray,
    labels: np.ndarray,
    pair_reducer,
    **kwargs,
) -> dict[tuple[Any, Any], Any]:
    """Apply a pairwise reducer to each label pair across time."""
    traj, labels, unique_labels = _validate_trial_trajectory_labels(
        traj,
        labels,
        min_unique_labels=2,
    )

    outputs = {}
    for label_a, label_b in itertools.combinations(unique_labels.tolist(), 2):
        samples_a = traj[labels == label_a]
        samples_b = traj[labels == label_b]
        outputs[(label_a, label_b)] = pair_reducer(samples_a, samples_b, **kwargs)
    return outputs


def _centroid_separation_timecourse(
    samples_a: np.ndarray, samples_b: np.ndarray
) -> np.ndarray:
    """Compute Euclidean centroid separation for one label pair."""
    centroid_a = np.mean(samples_a, axis=0)
    centroid_b = np.mean(samples_b, axis=0)
    return np.linalg.norm(centroid_a - centroid_b, axis=-1)


def _within_between_ratio_timecourse(
    samples_a: np.ndarray, samples_b: np.ndarray, eps: float = 1e-8
) -> np.ndarray:
    """Compute within/between normalized separation for one label pair."""
    between = _centroid_separation_timecourse(samples_a, samples_b)
    within_a = _centroid_dispersion(samples_a)
    within_b = _centroid_dispersion(samples_b)
    return between / (within_a + within_b + eps)


def _mahalanobis_separation_timecourse(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    regularization: float = 1e-6,
) -> np.ndarray:
    """Compute Mahalanobis separation for one label pair."""
    n_times = samples_a.shape[1]
    n_dims = samples_a.shape[2]
    timecourse = np.full(n_times, np.nan, dtype=float)

    # the pseudo-inverse cannot take NaN; a missing point leaves it undefined
    valid = ~(
        np.isnan(samples_a).any(axis=(0, 2)) | np.isnan(samples_b).any(axis=(0, 2))
    )
    if not np.any(valid):
        return timecourse

    va = samples_a[:, valid, :]
    vb = samples_b[:, valid, :]
    centroid_a = np.mean(va, axis=0)
    centroid_b = np.mean(vb, axis=0)
    diff = centroid_a - centroid_b

    centered_a = va - centroid_a[None, :, :]
    centered_b = vb - centroid_b[None, :, :]
    scatter = np.einsum("nti,ntj->tij", centered_a, centered_a) + np.einsum(
        "nti,ntj->tij", centered_b, centered_b
    )
    dof = float(max(samples_a.shape[0] + samples_b.shape[0] - 2, 1))
    reg_eye = regularization * np.eye(n_dims, dtype=float)[None, :, :]
    covariance = scatter / dof + reg_eye

    inv_covariance = np.linalg.pinv(covariance)
    mahal_sq = np.einsum("ti,tij,tj->t", diff, inv_covariance, diff)
    timecourse[valid] = np.sqrt(np.maximum(mahal_sq, 0.0))
    return timecourse


def _distributional_separation_timecourse(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    metric: str = "energy",
) -> np.ndarray:
    """Compute distribution-level separation for one label pair."""
    if metric != "energy":
        raise ValueError("Only metric='energy' is currently supported.")

    timecourse = np.zeros(samples_a.shape[1], dtype=float)
    for t_idx in range(samples_a.shape[1]):
        points_a = samples_a[:, t_idx, :]
        points_b = samples_b[:, t_idx, :]
        cross = np.mean(_pairwise_distances(points_a, points_b))
        within_a = _mean_self_pairwise_distance(points_a)
        within_b = _mean_self_pairwise_distance(points_b)
        timecourse[t_idx] = max(2.0 * cross - within_a - within_b, 0.0)
    return timecourse


def _margin_separation_timecourse(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    agg: str = "median",
) -> np.ndarray:
    """Compute nearest-neighbor margin separation for one label pair."""
    if agg not in {"median", "mean"}:
        raise ValueError("`agg` must be either 'median' or 'mean'.")

    aggregate = np.median if agg == "median" else np.mean
    timecourse = np.zeros(samples_a.shape[1], dtype=float)
    for t_idx in range(samples_a.shape[1]):
        points_a = samples_a[:, t_idx, :]
        points_b = samples_b[:, t_idx, :]

        cross = _pairwise_distances(points_a, points_b)
        nearest_cross_a = np.min(cross, axis=1)
        nearest_cross_b = np.min(cross, axis=0)
        nearest_within_a = _nearest_within_distances(points_a)
        nearest_within_b = _nearest_within_distances(points_b)

        point_margins = np.concatenate(
            [
                nearest_cross_a - nearest_within_a,
                nearest_cross_b - nearest_within_b,
            ]
        )
        timecourse[t_idx] = float(aggregate(point_margins))
    return timecourse


def moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    """
    Smooth a one-dimensional array with a valid-mode moving average.

    Parameters
    ----------
    arr : np.ndarray of shape (n_samples,)
        Input array to smooth.
    window : int
        Size of the smoothing window. Must be a positive integer no larger than
        the array length.

    Returns
    -------
    np.ndarray
        Smoothed array. The output length is ``n_samples - window + 1``.
        If ``window == 1``, a copy of the input is returned.

    Raises
    ------
    ValueError
        If ``arr`` is not one-dimensional, if ``window`` is not positive, or
        if ``window`` is larger than the input length.

    See Also
    --------
    trajectory_speed : First-order trajectory dynamics without smoothing.
    trajectory_turning_angle : Local directional changes along a trajectory.

    Examples
    --------
    >>> import numpy as np
    >>> moving_average(np.array([1, 2, 3, 4, 5]), window=3)
    array([2., 3., 4.])
    """
    arr = np.asarray(arr)

    if arr.ndim != 1:
        raise ValueError("`arr` must be a 1D array.")
    if window <= 0:
        raise ValueError("`window` must be a positive integer.")
    if window > arr.shape[0]:
        raise ValueError("`window` cannot be larger than the input length.")
    if window == 1:
        return arr.copy()

    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(arr, kernel, mode="valid")


def trajectory_acceleration(traj: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """
    Calculate instantaneous acceleration magnitude.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array. The second-to-last axis is interpreted as time and
        the last axis as coordinates.
    dt : float, default=1.0
        Uniform time step between consecutive samples.

    Returns
    -------
    np.ndarray of shape (..., n_times)
        Acceleration-magnitude timecourse aligned with the input time axis.

    Raises
    ------
    ValueError
        If ``traj`` has fewer than two dimensions, contains fewer than three
        time points, or if ``dt <= 0``.

    See Also
    --------
    trajectory_speed : First-order trajectory dynamics.
    trajectory_curvature : Geometric bending of a trajectory.
    trajectory_turning_angle : Local directional changes between segments.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 2.0, 3)
    >>> traj = np.stack([t**2, np.zeros_like(t)], axis=1)
    >>> trajectory_acceleration(traj, dt=1.0).shape
    (3,)
    """
    traj = _validate_trajectory_array(traj, min_timepoints=3)
    if dt <= 0:
        raise ValueError("`dt` must be > 0.")

    velocity = np.gradient(traj, dt, axis=-2)
    acceleration = np.gradient(velocity, dt, axis=-2)
    return np.linalg.norm(acceleration, axis=-1)


def trajectory_jerk(traj: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """
    Calculate instantaneous jerk magnitude (derivative of acceleration).

    Jerk is the third derivative of position with respect to time, or
    equivalently the first derivative of the acceleration vector. A sudden
    spike in jerk means the trajectory "snapped" into a new movement,
    often correlating with discrete cognitive decisions or abrupt state
    transitions.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array. The second-to-last axis is interpreted as time and
        the last axis as coordinates.
    dt : float, default=1.0
        Uniform time step between consecutive samples.

    Returns
    -------
    np.ndarray of shape (..., n_times)
        Jerk-magnitude timecourse aligned with the input time axis.

    Raises
    ------
    ValueError
        If ``traj`` has fewer than two dimensions, contains fewer than four
        time points, or if ``dt <= 0``.

    See Also
    --------
    trajectory_acceleration : Second-order trajectory dynamics.
    trajectory_speed : First-order trajectory dynamics.
    trajectory_curvature : Geometric bending of a trajectory.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 3.0, 4)
    >>> traj = np.stack([t**3, np.zeros_like(t)], axis=1)
    >>> trajectory_jerk(traj, dt=1.0).shape
    (4,)
    """
    traj = _validate_trajectory_array(traj, min_timepoints=4)
    if dt <= 0:
        raise ValueError("`dt` must be > 0.")

    velocity = np.gradient(traj, dt, axis=-2)
    acceleration = np.gradient(velocity, dt, axis=-2)
    jerk = np.gradient(acceleration, dt, axis=-2)
    return np.linalg.norm(jerk, axis=-1)


def trajectory_speed(
    traj: np.ndarray,
    dt: float = 1.0,
    time: np.ndarray | None = None,
) -> np.ndarray:
    """
    Calculate instantaneous trajectory speed.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array. The second-to-last axis is interpreted as time and
        the last axis as coordinates.
    dt : float, default=1.0
        Uniform time step between consecutive samples.  Ignored when ``time``
        is provided.
    time : np.ndarray of shape (n_times,), optional
        Real timestamps (e.g. milliseconds) for non-uniform sampling.  When
        provided, per-step ``dt`` values are derived from ``np.diff(time)``
        and the output has shape ``(..., n_times - 1)`` — no padding is
        applied because the associated time axis is ``time[:-1]``.

    Returns
    -------
    np.ndarray
        - ``time=None``: shape ``(..., n_times)``, last value padded.
        - ``time`` provided: shape ``(..., n_times - 1)``, no padding.

    Raises
    ------
    ValueError
        If ``traj`` has fewer than two dimensions, fewer than two time points,
        ``dt <= 0`` (uniform mode), or ``time`` length mismatches ``traj``.

    Notes
    -----
    Speed is the Euclidean norm of the first difference divided by the time
    step.

    See Also
    --------
    trajectory_acceleration : Second-order trajectory dynamics.
    trajectory_path_length : Total or cumulative traveled distance.
    trajectory_displacement : Distance from the initial state across time.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    >>> trajectory_speed(traj)
    array([1., 1., 1.])
    >>> trajectory_speed(traj, time=np.array([0.0, 100.0, 250.0]))
    array([0.01      , 0.00666667])
    """
    traj = _validate_trajectory_array(traj, min_timepoints=2)
    step_dist = np.linalg.norm(np.diff(traj, axis=-2), axis=-1)

    if time is not None:
        time = np.asarray(time, dtype=float)
        if time.ndim != 1 or len(time) != traj.shape[-2]:
            raise ValueError(
                "`time` must be a 1D array with length equal to the "
                "time axis of `traj`."
            )
        dt_arr = np.diff(time)
        with np.errstate(divide="ignore", invalid="ignore"):
            return step_dist / np.where(dt_arr > 0, dt_arr, np.nan)

    if dt <= 0:
        raise ValueError("`dt` must be > 0.")
    speed = step_dist / dt
    padding = np.take(speed, [-1], axis=-1)
    return np.concatenate([speed, padding], axis=-1)


def trajectory_curvature(traj: np.ndarray, method: str = "cosine") -> np.ndarray:
    """
    Calculate geometric curvature of a trajectory.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array. The second-to-last axis is interpreted as time and
        the last axis as coordinates.
    method : {"cosine", "gradient"}, default="cosine"
        Formula used to compute curvature.

        ``"cosine"`` — discrete turning-angle formula: the angle between
        consecutive step vectors divided by the step length.  Output shape
        is ``(..., n_times - 2)`` because two differencing operations are
        required.

        ``"gradient"`` — continuous formula using first and second
        derivatives: ``sqrt(||v||^2 ||a||^2 - (v·a)^2) / ||v||^3``.
        Assumes uniformly spaced samples.  Output shape is
        ``(..., n_times)``.

    Returns
    -------
    np.ndarray
        - ``method="cosine"``:  shape ``(..., n_times - 2)``
        - ``method="gradient"``: shape ``(..., n_times)``

    Raises
    ------
    ValueError
        If ``traj`` has fewer than two dimensions, insufficient time points,
        or an unsupported ``method`` is given.

    Notes
    -----
    Curvature divides a turning angle by a step length, so on a nearly
    stationary stretch it grows without bound and noise dominates it. Smooth
    the trajectory along time (for example with :func:`moving_average`) before
    computing it, the more so at high sampling rates. Curvature is undefined
    where the path stops: with ``"cosine"`` the angles and curvatures that use
    a zero-length step are NaN, and with ``"gradient"`` curvature is NaN where
    the velocity is exactly zero. No speed threshold applies, as curvature
    does not depend on how fast the path is traversed.

    See Also
    --------
    trajectory_turning_angle : Discrete local turning angles (no curvature scaling).
    trajectory_tortuosity : Path inefficiency relative to net displacement.
    trajectory_speed : First-order trajectory dynamics.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0, 2 * np.pi, 100)
    >>> traj = np.stack([np.cos(t), np.sin(t)], axis=1)
    >>> trajectory_curvature(traj, method="gradient").shape
    (100,)
    >>> trajectory_curvature(traj, method="cosine").shape
    (98,)
    """
    if method == "cosine":
        traj = _validate_trajectory_array(traj, min_timepoints=3)
        steps = np.diff(traj, axis=-2)  # (..., n_times-1, n_dims)
        v1 = steps[..., :-1, :]  # (..., n_times-2, n_dims)
        v2 = steps[..., 1:, :]  # (..., n_times-2, n_dims)
        step_dist = np.linalg.norm(steps, axis=-1)  # (..., n_times-1)
        step_dist_inner = step_dist[..., 1:]  # (..., n_times-2)

        norm_v1 = np.linalg.norm(v1, axis=-1)
        norm_v2 = np.linalg.norm(v2, axis=-1)

        # a zero-length step has no direction: 0 / 0 leaves its angle NaN
        with np.errstate(divide="ignore", invalid="ignore"):
            cosang = np.clip(np.sum(v1 * v2, axis=-1) / (norm_v1 * norm_v2), -1, 1)
            return np.arccos(cosang) / step_dist_inner

    if method == "gradient":
        traj = _validate_trajectory_array(traj, min_timepoints=2)

        vel = np.gradient(traj, axis=-2)
        acc = np.gradient(vel, axis=-2)

        v_norm_sq = np.sum(vel**2, axis=-1)
        a_norm_sq = np.sum(acc**2, axis=-1)
        v_dot_a = np.sum(vel * acc, axis=-1)

        numerator_sq = np.maximum(v_norm_sq * a_norm_sq - v_dot_a**2, 0.0)
        # zero velocity leaves 0 / 0, so curvature is NaN only where the path
        # stops; it does not depend on speed, so no threshold applies
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.sqrt(numerator_sq) / v_norm_sq**1.5

    raise ValueError(f"Unsupported method '{method}'. Choose 'cosine' or 'gradient'.")


def trajectory_path_length(traj: np.ndarray, *, cumulative: bool = False) -> np.ndarray:
    """
    Calculate trajectory path length.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array. The second-to-last axis is interpreted as time and
        the last axis as coordinates.
    cumulative : bool, default=False
        If ``True``, return cumulative path length aligned with the input time
        axis. Otherwise return total path length for each trajectory.

    Returns
    -------
    np.ndarray
        Total path length with shape ``(...)`` when ``cumulative=False``, or
        cumulative path length with shape ``(..., n_times)`` when
        ``cumulative=True``.

    Notes
    -----
    A step touching a NaN coordinate has NaN length, so the total and the
    cumulative length from that step on are NaN: a gap is not zero length.

    See Also
    --------
    trajectory_displacement : Distance from the initial state across time.
    trajectory_tortuosity : Ratio of path length to net displacement.
    trajectory_speed : First-order local motion magnitude.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    >>> trajectory_path_length(traj)
    np.float64(2.0)
    """
    traj = _validate_trajectory_array(traj, min_timepoints=2)
    segment_lengths = np.linalg.norm(np.diff(traj, axis=-2), axis=-1)

    if cumulative:
        cumulative_lengths = np.cumsum(segment_lengths, axis=-1)
        zeros = np.zeros((*cumulative_lengths.shape[:-1], 1), dtype=float)
        return np.concatenate([zeros, cumulative_lengths], axis=-1)
    return np.sum(segment_lengths, axis=-1)


def trajectory_displacement(traj: np.ndarray, *, final: bool = False) -> np.ndarray:
    """
    Calculate displacement from the initial state.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array. The second-to-last axis is interpreted as time and
        the last axis as coordinates.
    final : bool, default=False
        If ``False`` (default), return the displacement timecourse from the
        first point at every time index — shape ``(..., n_times)``.
        If ``True``, return only the scalar net displacement from the first
        to the last point — shape ``(...)``.

    Returns
    -------
    np.ndarray
        - ``final=False``: shape ``(..., n_times)``
        - ``final=True``:  shape ``(...)``

    See Also
    --------
    trajectory_path_length : Total or cumulative traveled distance.
    trajectory_tortuosity : Ratio of traveled distance to final displacement.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    >>> trajectory_displacement(traj)
    array([0.        , 1.        , 1.41421356])
    >>> trajectory_displacement(traj, final=True)
    np.float64(1.4142135623730951)
    """
    traj = _validate_trajectory_array(traj, min_timepoints=1)
    if final:
        return np.linalg.norm(traj[..., -1, :] - traj[..., 0, :], axis=-1)
    origin = traj[..., :1, :]
    return np.linalg.norm(traj - origin, axis=-1)


def trajectory_tortuosity(traj: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Calculate trajectory tortuosity.

    Tortuosity is defined as total path length divided by net displacement from
    the initial to the final state.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array. The second-to-last axis is interpreted as time and
        the last axis as coordinates.
    eps : float, default=1e-8
        Small constant used to identify near-zero displacement.

    Returns
    -------
    np.ndarray of shape (...)
        Tortuosity for each trajectory. Stationary trajectories return ``1.0``;
        trajectories with nonzero path length but near-zero net displacement
        return ``np.inf``.

    See Also
    --------
    trajectory_path_length : Total traveled distance along the path.
    trajectory_displacement : Net displacement from start to end.
    trajectory_curvature : Local geometric bending.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    >>> trajectory_tortuosity(traj)
    array(1.)
    """
    traj = _validate_trajectory_array(traj, min_timepoints=2)
    total_length = trajectory_path_length(traj, cumulative=False)
    net_displacement = np.linalg.norm(traj[..., -1, :] - traj[..., 0, :], axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        tortuosity = total_length / net_displacement
    stationary = net_displacement < eps
    tortuosity = np.where(stationary & (total_length < eps), 1.0, tortuosity)
    tortuosity = np.where(stationary & (total_length >= eps), np.inf, tortuosity)
    return tortuosity


def trajectory_turning_angle(traj: np.ndarray) -> np.ndarray:
    """
    Calculate local turning angles between consecutive trajectory segments.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array. The second-to-last axis is interpreted as time and
        the last axis as coordinates.

    Returns
    -------
    np.ndarray of shape (..., n_times - 2)
        Turning-angle timecourse in radians.  The output is shorter than the
        input by two points because each angle requires one predecessor and
        one successor segment. An angle that uses a zero-length step is NaN:
        a pause has no direction.

    See Also
    --------
    trajectory_curvature : Curvature computed from turning angles (cosine method).
    trajectory_speed : Local motion magnitude.
    trajectory_path_length : Total or cumulative traveled distance.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    >>> trajectory_turning_angle(traj)
    array([1.57079633])
    """
    traj = _validate_trajectory_array(traj, min_timepoints=3)
    steps = np.diff(traj, axis=-2)
    step_prev = steps[..., :-1, :]
    step_next = steps[..., 1:, :]

    prev_norm = np.linalg.norm(step_prev, axis=-1)
    next_norm = np.linalg.norm(step_next, axis=-1)
    denom = prev_norm * next_norm

    # a zero-length step has no direction: 0 / 0 leaves its angles NaN
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_angle = np.sum(step_prev * step_next, axis=-1) / denom
    return np.arccos(np.clip(cos_angle, -1.0, 1.0))


def trajectory_dispersion(
    traj: np.ndarray, labels: np.ndarray | None = None
) -> dict[str, np.ndarray] | np.ndarray:
    """
    Calculate within-group trajectory dispersion across time.

    Parameters
    ----------
    traj : np.ndarray of shape (n_trials, n_times, n_dims)
        Trial trajectory tensor.
    labels : np.ndarray of shape (n_trials,), optional
        Optional group label for each trial. If omitted, a single global
        dispersion timecourse is returned.

    Returns
    -------
    np.ndarray or dict[str, np.ndarray]
        Global dispersion timecourse when ``labels`` is omitted, otherwise a
        mapping from label to dispersion timecourse.

    See Also
    --------
    trajectory_separation : Unified separation entrypoint.
    trajectory_separation : Use ``method="within_between_ratio"`` for
        normalized separation.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.zeros((2, 3, 2))
    >>> traj[1, :, 0] = 1.0
    >>> trajectory_dispersion(traj)
    array([0.5, 0.5, 0.5])
    """
    traj, labels_arr, unique_labels = _validate_trial_trajectory_labels(
        traj,
        labels,
        min_unique_labels=0,
    )

    if labels_arr is None:
        return _centroid_dispersion(traj)

    return {
        label: _centroid_dispersion(traj[labels_arr == label])
        for label in unique_labels.tolist()
    }


def trajectory_separation(
    traj: np.ndarray,
    labels: np.ndarray,
    method: str = "centroid",
    **kwargs,
) -> dict[tuple[str, str], np.ndarray]:
    """
    Calculate time-resolved separation between labeled trajectory groups.

    Parameters
    ----------
    traj : np.ndarray of shape (n_trials, n_times, n_dims)
        Trajectory tensor containing one trajectory per trial.
    labels : np.ndarray of shape (n_trials,)
        Class label for each trial.
    method : {"centroid", "within_between_ratio", "mahalanobis",
        "distributional", "margin"}, default="centroid"
        Separation definition to compute.
    **kwargs : dict
        Additional keyword arguments forwarded to the selected separation
        method.

    Returns
    -------
    dict[tuple[str, str], np.ndarray]
        Mapping from label pairs to separation timecourses of shape ``(n_times,)``.

    Raises
    ------
    ValueError
        If the inputs are invalid or if an unsupported separation method is
        requested.

    Notes
    -----
    This is the high-level separation entrypoint for trajectory-group
    comparison. It dispatches to the more specific separation primitives in
    this module.

    Supported methods:

    - ``"centroid"``: Euclidean distance between label centroids.
    - ``"within_between_ratio"``: Between-centroid distance normalized by
      within-group dispersion.
    - ``"mahalanobis"``: Covariance-aware centroid separation.
    - ``"distributional"``: Energy-distance separation between trial clouds.
    - ``"margin"``: Nearest-cross minus nearest-within margin separation.

    See Also
    --------
    trajectory_dispersion : Within-group spread used by some separation methods.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.zeros((4, 5, 2))
    >>> labels = np.array(["A", "A", "B", "B"])
    >>> sep = trajectory_separation(traj, labels, method="centroid")
    >>> list(sep.keys())
    [('A', 'B')]
    """
    reducers = {
        "centroid": _centroid_separation_timecourse,
        "within_between_ratio": _within_between_ratio_timecourse,
        "mahalanobis": _mahalanobis_separation_timecourse,
        "distributional": _distributional_separation_timecourse,
        "margin": _margin_separation_timecourse,
    }
    if method not in reducers:
        supported = ", ".join(reducers)
        raise ValueError(
            f"Unsupported separation method '{method}'. Supported methods: {supported}."
        )
    return _pairwise_label_timecourses(traj, labels, reducers[method], **kwargs)


def trajectory_distance_from_center(traj: np.ndarray) -> np.ndarray:
    """
    Compute each point's Euclidean distance from the trajectory's own spatial centroid.

    The centroid is the mean position across all time points of a single
    trajectory.  This is distinct from :func:`trajectory_dispersion`, which
    measures spread *across trials* at each fixed time point.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array.  The second-to-last axis is interpreted as time and
        the last axis as coordinates.

    Returns
    -------
    np.ndarray of shape (..., n_times)
        Per-point distance from the temporal centroid.

    See Also
    --------
    trajectory_cohesion : Mean of this timecourse (compactness scalar).
    trajectory_intra_spread : Std of this timecourse (variability scalar).
    trajectory_dispersion : Across-trial spread at each time point.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
    >>> trajectory_distance_from_center(traj)
    array([0.66666667, 1.33333333, 0.66666667])
    """
    traj = _validate_trajectory_array(traj, min_timepoints=1)
    centroid = np.mean(traj, axis=-2, keepdims=True)  # (..., 1, n_dims)
    return np.linalg.norm(traj - centroid, axis=-1)  # (..., n_times)


def trajectory_cohesion(traj: np.ndarray) -> np.ndarray:
    """
    Mean distance from the trajectory's own spatial centroid.

    A small value means the trajectory stays near its average position (compact
    loop or oscillation); a large value means it sweeps far from its center.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array.  The second-to-last axis is interpreted as time and
        the last axis as coordinates.

    Returns
    -------
    np.ndarray of shape (...)
        Cohesion scalar for each trajectory in the batch.

    See Also
    --------
    trajectory_distance_from_center : Full per-point timecourse.
    trajectory_intra_spread : Complementary variability measure.

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
    >>> trajectory_cohesion(traj)
    np.float64(0.888...)
    """
    return np.mean(trajectory_distance_from_center(traj), axis=-1)


def trajectory_intra_spread(traj: np.ndarray) -> np.ndarray:
    """
    Standard deviation of distances from the trajectory's own spatial centroid.

    Measures how variable the distance-from-center is across time: a trajectory
    that uniformly orbits its centroid has low intra-spread; one that starts
    close and ends far away has high intra-spread.

    Not to be confused with :func:`trajectory_separation`, which compares the
    centroids of *two separate trial groups*.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array.  The second-to-last axis is interpreted as time and
        the last axis as coordinates.

    Returns
    -------
    np.ndarray of shape (...)
        Intra-spread scalar for each trajectory in the batch.

    See Also
    --------
    trajectory_distance_from_center : Full per-point timecourse.
    trajectory_cohesion : Complementary mean measure.
    trajectory_separation : Between-group separation (different concept).

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
    >>> trajectory_intra_spread(traj)
    np.float64(0.314...)
    """
    return np.std(trajectory_distance_from_center(traj), axis=-1)


def trajectory_auc_speed(
    traj: np.ndarray,
    dt: float = 1.0,
    time: np.ndarray | None = None,
) -> np.ndarray:
    """
    Area under the instantaneous speed curve (trapezoidal integration).

    Integrates speed over time, giving a measure of total kinetic activity that
    weights fast periods more heavily than :func:`trajectory_path_length`.
    Units are ``[spatial_units · time_units]`` when ``time`` is provided, or
    ``[spatial_units · samples]`` with uniform ``dt=1``.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array.  The second-to-last axis is interpreted as time and
        the last axis as coordinates.
    dt : float, default=1.0
        Uniform time step.  Ignored when ``time`` is provided.
    time : np.ndarray of shape (n_times,), optional
        Real timestamps for non-uniform integration.  When provided, per-step
        ``dt`` values are derived from ``np.diff(time)`` and the speed is
        integrated against ``time[:-1]``.

    Returns
    -------
    np.ndarray of shape (...)
        AUC-speed scalar for each trajectory in the batch.

    Raises
    ------
    ValueError
        If ``traj`` has fewer than two time points, ``dt <= 0`` (uniform mode),
        or ``time`` length mismatches ``traj``.

    See Also
    --------
    trajectory_speed : Per-step speed timecourse.
    trajectory_path_length : Total path length (uniform speed weighting).

    Examples
    --------
    >>> import numpy as np
    >>> traj = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    >>> trajectory_auc_speed(traj, dt=1.0)
    np.float64(1.0)
    >>> trajectory_auc_speed(traj, time=np.array([0.0, 100.0, 200.0]))
    np.float64(1.0)
    """
    traj = _validate_trajectory_array(traj, min_timepoints=2)
    step_dist = np.linalg.norm(np.diff(traj, axis=-2), axis=-1)  # (..., n_times-1)

    if time is not None:
        time = np.asarray(time, dtype=float)
        if time.ndim != 1 or len(time) != traj.shape[-2]:
            raise ValueError(
                "`time` must be a 1D array with length equal to the "
                "time axis of `traj`."
            )
        dt_arr = np.diff(time)
        with np.errstate(divide="ignore", invalid="ignore"):
            speed = step_dist / np.where(dt_arr > 0, dt_arr, np.nan)
        return np.trapezoid(speed, time[:-1], axis=-1)

    if dt <= 0:
        raise ValueError("`dt` must be > 0.")
    speed = step_dist / dt
    return np.trapezoid(speed, dx=dt, axis=-1)


def smooth_trajectory(
    traj: np.ndarray,
    sigma: float,
    *,
    time: np.ndarray | None = None,
    dt: float = 1.0,
) -> np.ndarray:
    """
    Smooth trajectories along time with a zero-phase Gaussian kernel.

    Applies :func:`scipy.ndimage.gaussian_filter1d` along axis ``-2`` with
    ``mode="nearest"``, preserving the input trajectory length.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array with time on axis ``-2`` and coordinates on axis ``-1``.
    sigma : float
        Gaussian standard deviation in the units of ``time`` (or ``dt`` when
        ``time`` is omitted). ``0`` returns a copy of ``traj``.
    time : np.ndarray of shape (n_times,), optional
        Uniformly spaced, strictly increasing timestamps with at least two time
        points, used to convert ``sigma`` to samples.
    dt : float, default=1.0
        Uniform positive time step used when ``time`` is omitted.

    Returns
    -------
    np.ndarray of shape (..., n_times, n_dims)
        Smoothed trajectory array.

    Raises
    ------
    ValueError
        If ``traj`` has fewer than two dimensions, ``sigma`` is negative or
        non-finite, ``time`` does not match the time axis or is not uniformly
        spaced with at least two points, or ``dt`` is non-positive or
        non-finite.

    Notes
    -----
    A NaN sample spreads across neighboring time points within the truncated
    Gaussian kernel support (``int(4.0 * sigma / dt + 0.5)`` samples on each
    side, matching ``lw = int(truncate * sd + 0.5)`` with default
    ``truncate=4.0`` in :func:`scipy.ndimage.gaussian_filter1d`), leaving time
    points outside that reach finite.

    See Also
    --------
    moving_average : One-dimensional valid-mode boxcar smoother.
    trajectory_speed : First-order trajectory dynamics.
    trajectory_curvature : Geometric bending of a trajectory.

    Examples
    --------
    >>> import numpy as np
    >>> times = np.linspace(0.0, 1.0, 101)
    >>> traj = np.stack([np.sin(2 * np.pi * times), np.cos(2 * np.pi * times)], axis=1)
    >>> smooth_trajectory(traj, sigma=0.05, time=times).shape
    (101, 2)
    """
    traj = _validate_trajectory_array(traj, min_timepoints=1)
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("`sigma` must be finite and non-negative.")
    if time is not None:
        time_arr = np.asarray(time, dtype=float)
        if time_arr.ndim != 1 or time_arr.size != traj.shape[-2]:
            raise ValueError(
                "`time` must be a 1D array matching the time axis of `traj`."
            )
        step = _uniform_time_step(time_arr)
    else:
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("`dt` must be finite and > 0.")
        step = float(dt)
    if sigma == 0.0:
        return traj.copy()
    sigma_samples = float(sigma) / step
    return gaussian_filter1d(traj, sigma=sigma_samples, axis=-2, mode="nearest")


def trajectory_turn_time(
    traj: np.ndarray,
    time: np.ndarray,
    *,
    window: tuple[float, float] | None = None,
    margin: float = 0.0,
    step: float | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Estimate trajectory turn-time latency by two-segment piecewise-linear regression.

    Fits a continuous two-segment linear model joined at a single unknown break
    point ``tau`` [1]_, searching candidate knots on a grid to minimize the
    total residual sum of squares across all trajectory coordinates [2]_.

    Parameters
    ----------
    traj : np.ndarray of shape (..., n_times, n_dims)
        Trajectory array with time on axis ``-2`` and coordinates on axis ``-1``.
    time : np.ndarray of shape (n_times,)
        Strictly increasing finite timestamps matching the time axis of ``traj``.
    window : tuple of (float, float), optional
        Closed time interval ``(tmin, tmax)`` over which the segmented model is
        fitted. Defaults to ``(time[0], time[-1])``.
    margin : float, default=0.0
        Minimum time margin kept on each side of ``window`` when forming the
        candidate break-point grid, restricting knots to
        ``[tmin + margin, tmax - margin]``.
    step : float, optional
        Uniform spacing for the candidate break-point grid inside
        ``[tmin + margin, tmax - margin]``. When ``None``, candidate knots are
        the sample timestamps inside that interval.

    Returns
    -------
    turn_time : np.ndarray of shape (...)
        Best-fitting break point ``tau`` for each trajectory (NaN when any
        sample of the trajectory inside ``window`` is non-finite).
    details : dict of str to np.ndarray
        Fit diagnostics per trajectory:

        - ``"turn_angle"`` : shape ``(...)``, angle in radians between the
          pre-break and post-break velocity vectors (NaN if either slope is zero).
        - ``"r2"`` : shape ``(...)``, total variance explained across coordinates.
        - ``"sse"`` : shape ``(...)``, minimum residual sum of squares.
        - ``"slope_before"`` : shape ``(..., n_dims)``, fitted slope vector for
          ``t <= tau``.
        - ``"slope_after"`` : shape ``(..., n_dims)``, fitted slope vector for
          ``t >= tau``.

    Raises
    ------
    ValueError
        If ``traj`` has fewer than two dimensions or fewer than three time
        points, ``time`` is not finite and strictly increasing or does not match
        ``traj``, ``window`` is invalid or has fewer than 4 samples, ``margin``
        is negative or leaves no interior range, ``step`` is non-positive or
        non-finite, or no candidate knot has at least 2 samples on each side.

    Notes
    -----
    For each candidate break point :math:`\\tau`, the multivariate continuous
    hinge model is

    .. math::

        \\mathbf{x}(t) = \\mathbf{a}
            + \\mathbf{b}_1 \\min(t - \\tau, 0)
            + \\mathbf{b}_2 \\max(t - \\tau, 0),

    fitted by ordinary least squares over all samples inside ``window`` via
    reduced QR factorization of the 3-column design matrix. The break point
    :math:`\\hat{\\tau}` minimizes the sum of squared residuals summed across
    all ``n_dims`` coordinates, estimating the time at which the trajectory
    changes velocity rate or direction (works in 1D as well as higher
    dimensions).

    Candidate knots lie in ``[tmin + margin, tmax - margin]``—either on the
    observed sample timestamps (``step=None``) or on the uniform grid
    ``tmin + margin + k * step``. Only knots with at least two observed samples
    strictly before ``tau`` and at least two strictly after ``tau`` are
    evaluated, ensuring full column rank for the 3-column design matrix.

    References
    ----------
    .. [1] Hudson, D. J. (1966). "Fitting segmented curves whose join points
       have to be estimated". *Journal of the American Statistical Association*,
       61(316), 1097-1129. https://doi.org/10.1080/01621459.1966.10482198
    .. [2] Lerman, P. M. (1980). "Fitting segmented regression models by grid
       search". *Journal of the Royal Statistical Society: Series C (Applied
       Statistics)*, 29(1), 77-84.

    See Also
    --------
    smooth_trajectory : Zero-phase Gaussian smoothing before derivative or turn fits.
    trajectory_turning_angle : Local discrete turning angles between segments.
    trajectory_curvature : Local geometric curvature.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0.0, 2.0, 201)
    >>> traj = np.column_stack([np.minimum(t - 1.0, 0.0), np.maximum(t - 1.0, 0.0)])
    >>> tau, details = trajectory_turn_time(traj, t, margin=0.2, step=0.1)
    >>> float(tau)
    1.0
    """
    traj = _validate_trajectory_array(traj, min_timepoints=3)
    time_arr = np.asarray(time, dtype=float)
    if time_arr.ndim != 1 or time_arr.size != traj.shape[-2]:
        raise ValueError("`time` must be a 1D array matching the time axis of `traj`.")
    if not np.all(np.isfinite(time_arr)) or np.any(np.diff(time_arr) <= 0):
        raise ValueError("`time` must be finite and strictly increasing.")

    if window is None:
        wmin, wmax = float(time_arr[0]), float(time_arr[-1])
    else:
        wmin, wmax = float(window[0]), float(window[1])
        if wmax <= wmin:
            raise ValueError("`window` must satisfy tmin < tmax.")

    win_mask = (time_arr >= wmin - 1e-9) & (time_arr <= wmax + 1e-9)
    t_win = time_arr[win_mask]
    batch_shape = traj.shape[:-2]
    n_dims = traj.shape[-1]
    flat = traj.reshape(-1, traj.shape[-2], n_dims)
    n_batch = flat.shape[0]

    if t_win.size < 4:
        raise ValueError("Hinge fit requires at least 4 samples inside `window`.")
    if margin < 0 or not np.isfinite(margin):
        raise ValueError("`margin` must be finite and non-negative.")
    kmin, kmax = wmin + float(margin), wmax - float(margin)
    if kmax < kmin - 1e-9:
        raise ValueError("`margin` leaves no interior break-point range in `window`.")
    if step is None:
        raw_knots = t_win[(t_win >= kmin - 1e-9) & (t_win <= kmax + 1e-9)]
    else:
        if step <= 0 or not np.isfinite(step):
            raise ValueError("`step` must be finite and > 0.")
        n_knots = int(np.floor((kmax - kmin) / float(step) + 1e-9)) + 1
        raw_knots = kmin + np.arange(n_knots, dtype=float) * float(step)
        raw_knots = raw_knots[raw_knots <= kmax + 1e-9]

    # Keep knots with at least two samples strictly before and after so
    # the 3-column hinge design has full column rank.
    knots = np.array(
        [
            tau
            for tau in raw_knots
            if np.sum(t_win < tau) >= 2 and np.sum(t_win > tau) >= 2
        ],
        dtype=float,
    )
    if knots.size == 0:
        raise ValueError("No valid break points with at least 2 samples on each side.")

    y_win = flat[:, win_mask, :]
    finite_traj = np.all(np.isfinite(y_win), axis=(1, 2))
    turn_time = np.full(n_batch, np.nan, dtype=float)
    turn_angle = np.full(n_batch, np.nan, dtype=float)
    r2 = np.full(n_batch, np.nan, dtype=float)
    sse_min = np.full(n_batch, np.nan, dtype=float)
    slope_before = np.full((n_batch, n_dims), np.nan, dtype=float)
    slope_after = np.full((n_batch, n_dims), np.nan, dtype=float)

    if np.any(finite_traj):
        y_fin = y_win[finite_traj]
        y_centered = y_fin - np.mean(y_fin, axis=1, keepdims=True)
        ss_tot = np.sum(y_centered**2, axis=(1, 2))

        qr_factors = []
        sse_grid = np.empty((knots.size, y_fin.shape[0]), dtype=float)
        ones = np.ones_like(t_win)
        for k_idx, tau in enumerate(knots):
            design = np.column_stack(
                [ones, np.minimum(t_win - tau, 0.0), np.maximum(t_win - tau, 0.0)]
            )
            q_mat, r_mat = np.linalg.qr(design, mode="reduced")
            qr_factors.append((q_mat, r_mat))
            proj = np.einsum("tk,ntd->nkd", q_mat, y_centered)
            sse_grid[k_idx] = np.maximum(ss_tot - np.sum(proj**2, axis=(1, 2)), 0.0)

        best_idx = np.argmin(sse_grid, axis=0)
        fin_positions = np.flatnonzero(finite_traj)
        for local_i, batch_i in enumerate(fin_positions):
            k_best = int(best_idx[local_i])
            turn_time[batch_i] = knots[k_best]
            sse_val = float(sse_grid[k_best, local_i])
            sse_min[batch_i] = sse_val
            if ss_tot[local_i] > np.finfo(float).eps:
                r2[batch_i] = 1.0 - sse_val / float(ss_tot[local_i])
            q_mat, r_mat = qr_factors[k_best]
            coef = np.linalg.solve(r_mat, q_mat.T @ y_fin[local_i])
            b1, b2 = coef[1], coef[2]
            slope_before[batch_i] = b1
            slope_after[batch_i] = b2
            n1, n2 = float(np.linalg.norm(b1)), float(np.linalg.norm(b2))
            if n1 > 0.0 and n2 > 0.0:
                cos_ang = float(np.clip(np.dot(b1, b2) / (n1 * n2), -1.0, 1.0))
                turn_angle[batch_i] = float(np.arccos(cos_ang))

    return turn_time.reshape(batch_shape), {
        "turn_angle": turn_angle.reshape(batch_shape),
        "r2": r2.reshape(batch_shape),
        "sse": sse_min.reshape(batch_shape),
        "slope_before": slope_before.reshape(*batch_shape, n_dims),
        "slope_after": slope_after.reshape(*batch_shape, n_dims),
    }


def trajectory_curve_summary(
    curve: np.ndarray, time: np.ndarray
) -> dict[str, np.ndarray | float]:
    """Summarize curves ``(..., n_times)`` over finite, strictly increasing ``time``.

    Returns
    -------
    dict[str, float | np.ndarray]
        ``"mean"``, ``"peak"``, ``"peak_time"`` (earliest tie), and ``"auc"``
        (trapezoidal area under the curve) as floats for 1-D input or arrays of
        shape ``curve.shape[:-1]``; rows with any non-finite value yield ``NaN``.
    """
    t = np.asarray(time, dtype=float)
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("`time` must be non-empty, finite, and strictly increasing.")
    arr = np.asarray(curve, dtype=float)
    if arr.ndim < 1 or arr.shape[-1] != t.size:
        raise ValueError(f"`curve` last axis must have length {t.size}.")
    flat = arr.reshape(-1, t.size)
    valid = np.isfinite(flat).all(axis=1)
    out = {k: np.full(len(flat), np.nan) for k in ("mean", "peak", "peak_time", "auc")}
    if valid.any():
        sub = flat[valid]
        idx = np.argmax(sub, axis=1)
        out["mean"][valid] = sub.mean(axis=1)
        out["peak"][valid] = sub[np.arange(len(sub)), idx]
        out["peak_time"][valid] = t[idx]
        out["auc"][valid] = np.trapezoid(sub, t, axis=1)
    if arr.ndim == 1:
        return {k: float(v[0]) for k, v in out.items()}
    return {k: v.reshape(arr.shape[:-1]) for k, v in out.items()}


def trajectory_equal_n_separation_speed(
    traj: np.ndarray,
    labels: np.ndarray,
    time: np.ndarray,
    *,
    smooth_sigma: float = 0.0,
    n_draws: int = 50,
    random_state: int | None = 0,
) -> dict[tuple[Any, Any], dict[str, np.ndarray]]:
    """Equal-count pairwise centroid separation and Gaussian-smoothed speeds.

    Subsamples the larger class ``n_draws`` times without replacement (once when
    counts match) on uniformly spaced ``time``; speeds smooth draw means by
    ``smooth_sigma`` in ``time`` units.

    Returns
    -------
    dict[tuple[Any, Any], dict[str, np.ndarray]]
        Per-pair unsmoothed ``"separation"`` ``(n_times,)`` and smoothed
        ``"speed_a"``, ``"speed_b"`` ``(n_times - 1,)``.
    """
    if n_draws < 1:
        raise ValueError(f"`n_draws` must be >= 1; got {n_draws}.")
    t = np.asarray(time, dtype=float)
    rng = np.random.default_rng(random_state)

    def _pair(sa: np.ndarray, sb: np.ndarray) -> dict[str, np.ndarray]:
        m = min(len(sa), len(sb))
        means, speeds = [], []
        for s in (sa, sb):
            if len(s) == m:
                mu = s.mean(axis=0, keepdims=True)
            else:
                idx = [rng.choice(len(s), m, replace=False) for _ in range(n_draws)]
                mu = np.stack([s[i].mean(axis=0) for i in idx])
            means.append(mu)
            sm = smooth_trajectory(mu, smooth_sigma, time=t)
            speeds.append(trajectory_speed(sm, time=t).mean(axis=0))
        return {
            "separation": np.linalg.norm(means[0] - means[1], axis=-1).mean(axis=0),
            "speed_a": speeds[0],
            "speed_b": speeds[1],
        }

    return _pairwise_label_timecourses(traj, labels, _pair)


def trajectory_cv_separation_speed(
    traj: np.ndarray,
    labels: np.ndarray,
    time: np.ndarray,
    *,
    smooth_sigma: float = 0.0,
    n_splits: int = 20,
    random_state: int | None = 0,
) -> dict[tuple[Any, Any], dict[str, np.ndarray]]:
    """Cross-validated split-half squared separation and squared speeds.

    Averages cross-half inner products over ``n_splits`` random trial halves on
    uniformly spaced ``time``; velocities smooth half means by ``smooth_sigma``.

    Returns
    -------
    dict[tuple[Any, Any], dict[str, np.ndarray]]
        Per-pair unsmoothed ``"separation_sq"`` ``(n_times,)`` and smoothed
        ``"speed_sq_a"``, ``"speed_sq_b"`` ``(n_times - 1,)``; values can be
        negative, and a group with fewer than two trials gives ``NaN``.
    """
    if n_splits < 1:
        raise ValueError(f"`n_splits` must be >= 1; got {n_splits}.")
    t = np.asarray(time, dtype=float)
    rng = np.random.default_rng(random_state)

    def _pair(sa: np.ndarray, sb: np.ndarray) -> dict[str, np.ndarray]:
        halves, speeds = [], []
        for s in (sa, sb):
            if len(s) < 2:
                h = np.full((2, 1, *s.shape[1:]), np.nan)
            else:
                k = len(s) // 2
                perms = [rng.permutation(len(s)) for _ in range(n_splits)]
                h1 = [s[p[:k]].mean(axis=0) for p in perms]
                h2 = [s[p[k:]].mean(axis=0) for p in perms]
                h = np.stack([h1, h2])
            sm = smooth_trajectory(h, smooth_sigma, time=t)
            vel = np.diff(sm, axis=-2) / np.diff(t)[:, None]
            halves.append(h)
            speeds.append(np.sum(vel[0] * vel[1], axis=-1).mean(axis=0))
        diff = halves[0] - halves[1]
        return {
            "separation_sq": np.sum(diff[0] * diff[1], axis=-1).mean(axis=0),
            "speed_sq_a": speeds[0],
            "speed_sq_b": speeds[1],
        }

    return _pairwise_label_timecourses(traj, labels, _pair)

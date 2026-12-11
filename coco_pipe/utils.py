"""
Shared package utilities.

This module holds small helpers that are not specific to one subpackage.
"""

import contextlib
import datetime as dt
import functools
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

PACKAGE_VERSIONS: Mapping[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "pydantic": "pydantic",
    "jinja2": "jinja2",
    "umap-learn": "umap-learn",
    "trimap": "trimap",
    "phate": "phate",
    "pacmap": "pacmap",
    "faiss-cpu": "faiss-cpu",
    "dask": "dask",
    "dask-ml": "dask-ml",
    "tensorflow": "tensorflow",
    "keras": "keras",
    "torch": "torch",
    "skorch": "skorch",
    "gudhi": "gudhi",
    "pydmd": "pydmd",
    "mne": "mne",
    "mne-bids": "mne-bids",
    "meegkit": "meegkit",
    "specparam": "specparam",
    "antropy": "antropy",
    "neurokit2": "neurokit2",
    "braindecode": "braindecode",
    "huggingface-hub": "huggingface-hub",
    "accelerate": "accelerate",
    "peft": "peft",
}

__all__ = [
    "PACKAGE_VERSIONS",
    "balanced_sample_weights",
    "benjamini_hochberg",
    "get_environment_info",
    "get_git_revision_hash",
    "get_package_version",
    "get_package_version_with_commit",
    "holm",
    "import_optional_dependency",
    "label_permuter",
    "permute_labels_within_strata",
    "resolve_n_jobs",
    "run_task_batch",
    "slug",
    "stable_hash",
]


def benjamini_hochberg(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg adjusted p-values and rejections; NaN stays NaN."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if valid.any():
        adjusted[valid] = false_discovery_control(values[valid], method="bh")
    return adjusted, adjusted <= alpha


def holm(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Holm-adjusted p-values and rejections; NaN stays NaN.

    Holm's step-down procedure [1]_ controls the familywise error rate: the
    i-th smallest of m finite p-values is multiplied by m - i + 1, the running
    maximum is taken, and values above 1 are set to 1.

    References
    ----------
    .. [1] Holm, S. (1979). A simple sequentially rejective multiple test
       procedure. Scandinavian Journal of Statistics, 6(2), 65-70.
    """
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    finite = values[valid]
    order = np.argsort(finite)
    multipliers = finite.size - np.arange(finite.size)
    stepped = np.maximum.accumulate(multipliers * finite[order])
    finite_adjusted = np.empty(finite.size)
    finite_adjusted[order] = np.minimum(stepped, 1.0)
    adjusted[valid] = finite_adjusted
    return adjusted, adjusted <= alpha


def balanced_sample_weights(
    y: Sequence[Any], groups: Sequence[Any] | None = None
) -> np.ndarray:
    """Return sample weights that give each class, and each group in it, one share.

    Each sample weighs one over the number of samples of its class or, with
    ``groups``, of its group within its class; each class is then scaled to
    the same total. A group (e.g. a subject) thus counts once within each
    class, however many samples (e.g. windows) it has there. Without
    ``groups``, the weights equal scikit-learn's ``class_weight="balanced"``.

    Parameters
    ----------
    y : sequence of shape (n_samples,)
        Class labels.
    groups : sequence of shape (n_samples,), optional
        The group of each sample.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        The weights, averaging 1, so that an estimator's regularisation keeps
        its scale.
    """
    _, class_index = np.unique(np.asarray(y), return_inverse=True)
    class_index = class_index.reshape(-1)
    cells = class_index
    if groups is not None:
        pairs = np.column_stack([np.asarray(groups).astype(str), class_index])
        cells = np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)
    weights = 1.0 / np.bincount(cells)[cells]
    weights /= np.bincount(class_index, weights=weights)[class_index]
    return weights * len(weights) / weights.sum()


def stable_hash(value: Any, *, length: int = 64) -> str:
    """Return a deterministic SHA-256 prefix for a JSON-compatible value.

    Dictionaries are serialized with sorted keys and compact separators. Values
    such as paths that are not directly JSON serializable fall back to ``str``.
    """
    if not 1 <= length <= 64:
        raise ValueError("length must be between 1 and 64.")
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def import_optional_dependency(
    loader: Any,
    feature: str,
    dependency: str,
    install_hint: str | None = None,
) -> Any:
    """
    Lazily import an optional dependency with clearer failure modes.

    Parameters
    ----------
    loader : callable
        Zero-argument callable returning the imported dependency.
    feature : str
        Feature or component name using the dependency.
    dependency : str
        Human-readable dependency name.
    install_hint : str, optional
        Installation hint shown on ImportError.

    Returns
    -------
    Any
        Imported dependency returned by ``loader``.

    Raises
    ------
    ImportError
        If the dependency is not installed.
    RuntimeError
        If the dependency is installed but fails during initialization.
    """
    try:
        return loader()
    except ImportError as exc:
        msg = f"{dependency} is required for {feature}."
        if install_hint:
            msg += f" Install it with '{install_hint}'."
        raise ImportError(msg) from exc
    except Exception as exc:
        raise RuntimeError(
            f"{dependency} failed to initialize for {feature}: {exc}"
        ) from exc


def get_git_revision_hash(
    cwd: str | os.PathLike[str] | None = None,
    *,
    short: bool = True,
) -> str:
    """Return the current git commit hash, or ``"Unknown"`` when unavailable.

    Parameters
    ----------
    cwd : path-like, optional
        Working directory in which to query git. Defaults to the current
        working directory.
    short : bool, default=True
        Return the abbreviated hash (``git rev-parse --short HEAD``) when
        ``True``, or the full 40-character hash (``git rev-parse HEAD``) when
        ``False``.
    """
    cmd = (
        ["git", "rev-parse", "--short", "HEAD"]
        if short
        else ["git", "rev-parse", "HEAD"]
    )
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1,
            cwd=cwd,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (
        FileNotFoundError,
        NotADirectoryError,
        PermissionError,
        subprocess.TimeoutExpired,
    ):
        # Gracefully fallback to "Unknown" if git is unavailable or fails
        pass
    return "Unknown"


def _is_git_dirty(cwd: str | os.PathLike[str] | None = None) -> bool | None:
    """Return whether tracked files have uncommitted changes, or ``None``."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=cwd,
            check=False,
        )
        if result.returncode == 0:
            return bool(result.stdout.strip())
    except (
        FileNotFoundError,
        NotADirectoryError,
        PermissionError,
        subprocess.TimeoutExpired,
    ):
        return None
    return None


def get_package_version(package_name: str) -> str:
    """Return an installed distribution version, or ``"Unknown"``."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "Unknown"


def get_package_version_with_commit(package_name: str) -> str:
    """Return an installed distribution version plus VCS commit, or ``"Unknown"``.

    For packages installed from a VCS URL (PEP 610 ``direct_url.json`` with
    ``vcs_info.commit_id``), returns ``"<version> (git <commit_id>)"``. Non-VCS
    and editable installs return the version alone.
    """
    try:
        dist = importlib.metadata.distribution(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "Unknown"
    version = dist.version or "Unknown"
    payload = None
    with contextlib.suppress(OSError, json.JSONDecodeError):
        raw = dist.read_text("direct_url.json")
        if raw:
            payload = json.loads(raw)
    vcs_info = payload.get("vcs_info") if isinstance(payload, dict) else None
    commit_id = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
    if isinstance(commit_id, str) and (commit_id := commit_id.strip()):
        return f"{version} (git {commit_id})"
    return version


def _collect_environment_info(
    cwd: str | os.PathLike[str] | None,
    packages: Mapping[str, str],
    *,
    short_hash: bool = True,
) -> dict[str, Any]:
    return {
        "os_platform": platform.platform(),
        "python_version": platform.python_version(),
        "command": shlex.join(sys.argv),
        "git_hash": get_git_revision_hash(cwd=cwd, short=short_hash),
        "git_dirty": _is_git_dirty(cwd=cwd),
        "coco_pipe_version": get_package_version_with_commit("coco-pipe"),
        "versions": {
            label: get_package_version_with_commit(distribution)
            for label, distribution in packages.items()
        },
    }


@functools.lru_cache(maxsize=2)
def _cached_default_environment_info(short_hash: bool) -> dict[str, Any]:
    return _collect_environment_info(
        cwd=None, packages=PACKAGE_VERSIONS, short_hash=short_hash
    )


def get_environment_info(
    cwd: str | os.PathLike[str] | None = None,
    packages: Mapping[str, str] | None = None,
    *,
    short_hash: bool = True,
) -> dict[str, Any]:
    """Capture runtime provenance metadata for reports and experiment results.

    Parameters
    ----------
    cwd : path-like, optional
        Directory queried for ``git_hash`` and ``git_dirty``. Defaults to the
        current working directory.
    packages : mapping of str to str, optional
        Mapping ``{label: distribution_name}`` reported under ``versions``.
        Defaults to :data:`PACKAGE_VERSIONS`.
    short_hash : bool, default=True
        Forwarded to :func:`get_git_revision_hash` as ``short``.

    Returns
    -------
    dict[str, Any]
        Provenance dictionary containing ``timestamp_utc``, ``os_platform``,
        ``python_version``, ``command``, ``git_hash``, ``git_dirty`` (``bool``
        when ``cwd`` is inside a git repository, else ``None``),
        ``coco_pipe_version``, and ``versions``.
    """
    if cwd is None and packages is None:
        base = _cached_default_environment_info(bool(short_hash))
    else:
        base = _collect_environment_info(
            cwd=cwd,
            packages=packages or PACKAGE_VERSIONS,
            short_hash=short_hash,
        )
    return {
        "timestamp_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        **base,
        "versions": dict(base["versions"]),
    }


def slug(value: object, *, max_len: int = 80) -> str:
    """Return a filesystem-safe slug from an arbitrary value.

    Collapses runs of non-alphanumeric characters (except ``.``, ``_``, ``=``,
    ``-``) into a single ``-``, strips leading/trailing punctuation, and
    truncates at *max_len*.

    Parameters
    ----------
    value:
        Any object; ``str(value)`` is used as the source text.
    max_len:
        Maximum character length of the returned slug.
    """
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9._=-]+", "-", text)
    text = text.strip("-._")
    if not text:
        text = "none"
    return text[:max_len]


class NoDataError(RuntimeError):
    """Nothing matches what was asked for, and nothing failed to load."""


def resolve_device(device: str) -> str:
    """Resolve a torch device: ``"auto"`` picks CUDA, MPS or the CPU.

    Raises :class:`RuntimeError` for a CUDA device when CUDA is not available.
    """
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"device is {device!r}, but CUDA is not available.")
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_n_jobs(n_jobs: int) -> int:
    """Resolve ``n_jobs`` to a concrete positive integer.

    ``-1`` maps to ``joblib.cpu_count()``.  Any other value must
    already be a positive integer, or :class:`ValueError` is raised.
    """
    if n_jobs == -1:
        return joblib.cpu_count()
    if n_jobs < 1:
        raise ValueError("n_jobs must be -1 or a positive integer.")
    return n_jobs


def run_task_batch(
    tasks: Sequence[Any],
    worker_fn: Callable[[Any], Any],
    max_workers: int,
) -> list[Any]:
    """Execute *tasks* with *worker_fn*, optionally in parallel.

    When *max_workers* is 1 the tasks are run serially in the current process.
    For any larger value :func:`joblib.Parallel` is used with
    ``n_jobs=min(max_workers, len(tasks))`` so the pool size never exceeds the
    actual work to do.

    Parameters
    ----------
    tasks:
        Sequence of opaque task objects passed one-by-one to *worker_fn*.
    worker_fn:
        Single-argument callable that processes one task and returns a result.
    max_workers:
        Maximum number of parallel workers.  Pass ``1`` for serial execution.

    Returns
    -------
    list
        Results in the same order as *tasks*.
    """
    if not tasks:
        return []
    if max_workers == 1:
        return [worker_fn(task) for task in tasks]
    return joblib.Parallel(n_jobs=min(max_workers, len(tasks)))(
        joblib.delayed(worker_fn)(task) for task in tasks
    )


def label_permuter(
    y: np.ndarray,
    strata: np.ndarray,
    blocks: np.ndarray | None = None,
) -> tuple[Callable[[np.random.Generator], np.ndarray], np.ndarray]:
    """Build a draw of permuted labels that never crosses a stratum.

    Without *blocks*, the labels of the samples of each stratum are shuffled
    among those samples, so each stratum keeps its class counts. With *blocks*,
    a block is one value of *blocks* within one stratum; it must carry a single
    label, and the block labels of each stratum are shuffled among its blocks.

    Returns the draw, a callable taking a generator, and the exchangeable unit
    of every sample: its position without blocks, its block id with them.
    """
    y = np.asarray(y)
    strata = np.asarray(strata)
    frame = pd.DataFrame({"stratum": strata})
    if frame["stratum"].isna().any():
        raise ValueError(
            f"{int(frame['stratum'].isna().sum())} samples have no stratum; every "
            "sample needs one for a stratified permutation."
        )
    if blocks is None:
        rows = list(frame.groupby("stratum", sort=False).indices.values())
        exchange_ids = np.arange(len(y))
        informative = any(np.unique(y[r]).size > 1 for r in rows)

        def draw(rng: np.random.Generator) -> np.ndarray:
            out = y.copy()
            for r in rows:
                out[r] = y[rng.permutation(r)]
            return out

    else:
        frame["block"] = np.asarray(blocks)
        if frame["block"].isna().any():
            raise ValueError(
                f"{int(frame['block'].isna().sum())} samples have no block; every "
                "sample needs one for a block permutation."
            )
        by_block = frame.groupby(["stratum", "block"], sort=False)
        exchange_ids = by_block.ngroup().to_numpy()
        strata_blocks: dict[Any, list[np.ndarray]] = {}
        for (stratum, block), r in by_block.indices.items():
            labels = pd.unique(y[r])
            if len(labels) > 1:
                block, stratum = (
                    v.item() if isinstance(v, np.generic) else v
                    for v in (block, stratum)
                )
                raise ValueError(
                    f"Block {block!r} of stratum {stratum!r} holds more than one "
                    f"label ({sorted(labels.tolist())}); "
                    "a block permutation moves labels block by block, so each "
                    "block needs a single label."
                )
            strata_blocks.setdefault(stratum, []).append(r)
        layout = [
            (block_rows, np.array([y[r[0]] for r in block_rows]))
            for block_rows in strata_blocks.values()
        ]
        informative = any(np.unique(labels).size > 1 for _, labels in layout)

        def draw(rng: np.random.Generator) -> np.ndarray:
            out = y.copy()
            for block_rows, labels in layout:
                for r, label in zip(
                    block_rows, labels[rng.permutation(len(labels))], strict=True
                ):
                    out[r] = label
            return out

    if not informative:
        raise ValueError(
            "No stratum holds two exchangeable "
            + ("samples" if blocks is None else "blocks")
            + " with different labels, so every permutation returns the observed "
            "labels and the null is degenerate."
        )
    return draw, exchange_ids


_label_permuter = label_permuter


def permute_labels_within_strata(
    y: Sequence[Any],
    strata: Sequence[Any],
    *,
    blocks: Sequence[Any] | None = None,
    random_state: int | np.random.Generator | None = None,
    n_permutations: int | None = None,
) -> np.ndarray:
    """Permute labels without moving any of them across a stratum.

    Without *blocks*, sample labels are shuffled inside each stratum, which
    keeps each stratum's class counts. With *blocks*, each block (one value of
    *blocks* within one stratum) must carry a single label, and block labels
    are shuffled between the blocks of each stratum. This is the draw the
    decoding full-pipeline permutation test makes for
    ``permutation_scheme="within_strata"`` and ``"blocks_within_strata"``, and
    the one the trajectory separation tests of dim_reduction make within
    subjects.

    Parameters
    ----------
    y : sequence
        One label per sample.
    strata : sequence
        One stratum per sample (e.g. the subject).
    blocks : sequence, optional
        One block per sample (e.g. the run), for a blocked design.
    random_state : int or numpy.random.Generator, optional
        Seed or generator for the draw.
    n_permutations : int, optional
        Number of permutations to draw reusing the stratum layout once.
        When ``None`` (default), returns shape ``(n_samples,)``; when an
        integer ``>= 1``, returns shape ``(n_permutations, n_samples)``.

    Returns
    -------
    y_perm : np.ndarray
        The permuted labels, aligned with *y* (1-D, or 2-D with leading axis
        ``n_permutations`` when ``n_permutations`` is given).

    Raises
    ------
    ValueError
        If a block holds more than one label, no stratum holds two
        exchangeable units with different labels, or ``n_permutations < 1``.

    Examples
    --------
    >>> from coco_pipe.utils import permute_labels_within_strata
    >>> y = [0, 1, 0, 1, 0, 1]
    >>> subjects = ["S1", "S1", "S1", "S2", "S2", "S2"]
    >>> y_perm = permute_labels_within_strata(y, subjects, random_state=0)
    """
    y_arr = np.asarray(y)
    draw, _ = label_permuter(
        y_arr,
        np.asarray(strata),
        None if blocks is None else np.asarray(blocks),
    )
    rng = np.random.default_rng(random_state)
    if n_permutations is None:
        return draw(rng)
    if (
        isinstance(n_permutations, bool)
        or not isinstance(n_permutations, int | np.integer)
        or n_permutations < 1
    ):
        raise ValueError(
            f"`n_permutations` must be an integer >= 1; got {n_permutations!r}."
        )
    out = np.empty((int(n_permutations), y_arr.size), dtype=y_arr.dtype)
    for i in range(int(n_permutations)):
        out[i] = draw(rng)
    return out


def _sample_variance_and_participation_ratio(
    X: np.ndarray,
    *,
    mean: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return total sample variance and full-spectrum participation ratio.

    For centered data ``X_c`` of shape ``(n_samples, n_features)``, the sample
    covariance eigenvalues ``lambda_i`` satisfy
    ``sum(lambda_i) = tr(G) / (n - 1)`` and
    ``sum(lambda_i**2) = ||G||_F**2 / (n - 1)**2`` where ``G = X_c.T @ X_c``
    (or ``X_c @ X_c.T``, whichever is smaller). This computes both quantities
    without materializing the larger matrix or truncating to ``n_components``.
    A numerically zero variance spectrum has participation ratio ``0.0``.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0:
        return 0.0, 0.0
    center = arr.mean(axis=0) if mean is None else np.asarray(mean, dtype=np.float64)
    centered = arr - center
    gram = (
        centered.T @ centered
        if centered.shape[1] <= centered.shape[0]
        else centered @ centered.T
    )
    dof = float(centered.shape[0] - 1)
    total_sample_variance = float(np.trace(gram)) / dof
    sum_squared_eigenvalues = float(np.sum(gram * gram)) / (dof * dof)
    if total_sample_variance <= 0.0 or sum_squared_eigenvalues <= np.finfo(float).eps:
        return total_sample_variance, 0.0
    participation_ratio = float(
        (total_sample_variance * total_sample_variance) / sum_squared_eigenvalues
    )
    return total_sample_variance, participation_ratio

"""Resumable decoding-run artifact utilities."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from coco_pipe.utils import stable_hash

_SENSITIVE_KEY_PARTS = ("token", "password", "secret", "api_key", "apikey")


def resolve_primary_metric_name(
    available: Sequence[str],
    metrics: Sequence[str] | None = None,
) -> str | None:
    """Pick the primary metric name from available ``<metric>_mean`` columns.

    Preference order: ``balanced_accuracy`` (the group-robust default), then the
    first configured metric that has a ``_mean`` column, then the first available
    ``*_mean`` column. Returns ``None`` when no scalar metric column is present.
    A ``<metric>_by_<column>`` score (``CVConfig.score_by``) is never primary.
    """
    mean_metrics = [
        str(col)[:-5]
        for col in available
        if str(col).endswith("_mean") and "_by_" not in str(col)
    ]
    if not mean_metrics:
        return None
    if "balanced_accuracy" in mean_metrics:
        return "balanced_accuracy"
    for metric in metrics or ():
        if metric in mean_metrics:
            return metric
    return mean_metrics[0]


def stamp_primary_metric(
    record: dict[str, Any],
    metrics: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Add ``primary_metric_name`` + ``primary_metric`` to a summary record in place.

    Keeps every downstream consumer (leaderboards, head-to-head, reports) on one
    metric contract instead of re-deriving it. No-op when the record carries no
    scalar ``*_mean`` metric column. With ``CVConfig.score_by``, the same metric
    scored by that column is added as ``primary_metric_by_<column>``.
    """
    name = resolve_primary_metric_name(record.keys(), metrics)
    if name is not None:
        record["primary_metric_name"] = name
        record["primary_metric"] = record[f"{name}_mean"]
        for key in [k for k in record if str(k).startswith(f"{name}_by_")]:
            if str(key).endswith("_mean"):
                record[f"primary_metric{str(key)[len(name) : -5]}"] = record[key]
    return record


def redact_sensitive(value: Any) -> Any:
    """Recursively redact credentials before persisting configs or reports."""
    if isinstance(value, Mapping):
        return {
            str(key): (
                "<redacted>"
                if any(part in str(key).lower() for part in _SENSITIVE_KEY_PARTS)
                else redact_sensitive(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_sensitive(item) for item in value]
    return value


def config_hash(config: Mapping[str, Any]) -> str:
    """Return a stable short hash for a run configuration."""
    return stable_hash(config, length=16)


def data_digest(*values: Any) -> str:
    """Short SHA-256 over array-likes: dtype, shape and contents (``None`` allowed).

    The decoding runner uses it for a unit's input-data fingerprint (part of the
    resume hash) and for the sample-set signature paired comparisons must share.
    """
    digest = hashlib.sha256()
    for value in values:
        if value is None:
            digest.update(b"<none>\x1e")
            continue
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(f"{array.dtype.str}{array.shape}".encode())
        if array.dtype.kind in "OUS":
            digest.update("\x1f".join(map(str, array.ravel().tolist())).encode())
        else:
            digest.update(array.tobytes())
        digest.update(b"\x1e")
    return digest.hexdigest()[:16]


def make_serializable(obj: Any) -> Any:
    """Recursively convert NumPy types to JSON-safe Python primitives."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.int64, np.int32, np.int16, np.integer)):
        return int(obj)
    if isinstance(obj, (np.float64, np.float32, np.floating)):
        return float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_serializable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def completed_for_config(
    records: Sequence[Mapping[str, Any]] | None,
    config: Mapping[str, Any],
    *,
    label: str = "",
) -> bool:
    """Return whether inventory ``records`` hold a successful matching fit."""
    if not records:
        return False
    successful = [r for r in records if r.get("status") == "success"]
    if not successful:
        return False
    expected = config_hash(config)
    actual = successful[0].get("config_hash")
    if actual != expected:
        where = f" {label}" if label else ""
        raise RuntimeError(
            "Config hash mismatch (config or input data changed) for completed "
            f"output{where}: "
            f"existing={actual}, requested={expected}. Use overwrite to replace it."
        )
    return True


def load_completed_result_records(
    records: Sequence[Mapping[str, Any]],
    context: Mapping[str, Any],
    *,
    metrics: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Rehydrate aggregate rows for a safely resumed fit from inventory records."""
    if not records or not any(r.get("status") == "success" for r in records):
        raise RuntimeError("Completed fit has no summary to resume from.")
    resumed: list[dict[str, Any]] = []
    for source in records:
        if source.get("status") != "success":
            resumed.append(
                stamp_primary_metric({**dict(source), **dict(context)}, metrics)
            )
            continue
        row = {
            **dict(source),
            **dict(context),
            "status": "success",
            "reason": "resumed",
        }
        resumed.append(stamp_primary_metric(row, metrics))
    return resumed


def write_run_status(root: str | Path, status: str) -> Path:
    """Write exactly one run-level success, partial, or failure marker."""
    normalized = status.upper()
    if normalized not in {"SUCCESS", "PARTIAL", "FAILED"}:
        raise ValueError("status must be SUCCESS, PARTIAL, or FAILED.")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("_SUCCESS", "_PARTIAL", "_FAILED"):
        (root / name).unlink(missing_ok=True)
    marker = root / f"_{normalized}"
    marker.write_text("", encoding="utf-8")
    return marker

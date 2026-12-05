"""Shared foundation-backend loading and signal adaptation."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._specs import FoundationModelSpec, SignalMetadata
from ..registry import get_foundation_model_spec
from ._loader import load

__all__ = ["PreparedBackend", "prepare_backend"]

# Bounded LRU cache of resampled windows for one (source_sfreq, target_sfreq)
# pair, keyed by window content: each fold, seed, fit and predict resamples a
# window once instead of on every call. Switching rate pairs replaces the cache,
# and an LRU byte budget keeps memory bounded across sequential datasets in one
# process even when ``clear_frozen_embedding_cache()`` is not called.
_ADAPT_CACHE_MAX_BYTES = 512 * 1024 * 1024
_ADAPT_CACHE: dict[str, Any] = {"rates": None, "rows": OrderedDict(), "nbytes": 0}


def clear_adapt_cache() -> None:
    """Empty the shared adapted-window cache."""
    _ADAPT_CACHE.update(rates=None, rows=OrderedDict(), nbytes=0)


def _adapt_cache_put(key: tuple[tuple[int, ...], str], row: np.ndarray) -> None:
    """Insert a copied window into ``_ADAPT_CACHE``, evicting LRU entries as needed."""
    cached_row = np.array(row, copy=True)
    row_bytes = int(cached_row.nbytes)
    if row_bytes > _ADAPT_CACHE_MAX_BYTES:
        return
    rows: OrderedDict = _ADAPT_CACHE["rows"]
    existing = rows.pop(key, None)
    if existing is not None:
        _ADAPT_CACHE["nbytes"] -= int(existing.nbytes)
    while rows and _ADAPT_CACHE["nbytes"] + row_bytes > _ADAPT_CACHE_MAX_BYTES:
        _, evicted = rows.popitem(last=False)
        _ADAPT_CACHE["nbytes"] -= int(evicted.nbytes)
    rows[key] = cached_row
    _ADAPT_CACHE["nbytes"] += row_bytes


@dataclass
class PreparedBackend:
    """A loaded backend plus deterministic input adaptation metadata."""

    backend: Any
    spec: FoundationModelSpec
    source_sfreq: float
    target_sfreq: float
    ch_names: list[str]
    model_n_times: int

    def adapt(self, X: np.ndarray, *, cache: bool = False) -> np.ndarray:
        """Convert values to float32 and resample to the model rate.

        With ``cache``, resampled windows are memoized in a bounded LRU cache
        (see ``_ADAPT_CACHE``) for estimators that see the same windows across
        folds, seeds, fit and predict. Extraction and cached frozen embeddings
        do not use it.
        """
        values = np.asarray(X, dtype=np.float32)
        if self.source_sfreq == self.target_sfreq:
            return values
        if not cache or not len(values):
            return self._resample(values)
        rates = (self.source_sfreq, self.target_sfreq)
        if _ADAPT_CACHE["rates"] != rates:
            _ADAPT_CACHE.update(rates=rates, rows=OrderedDict(), nbytes=0)
        rows: OrderedDict = _ADAPT_CACHE["rows"]
        keys = [
            (row.shape, hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest())
            for row in values
        ]
        batch_rows: dict[tuple[tuple[int, ...], str], np.ndarray] = {}
        missing: list[int] = []
        seen_missing: set[tuple[tuple[int, ...], str]] = set()
        for i, key in enumerate(keys):
            cached = rows.get(key)
            if cached is not None:
                rows.move_to_end(key)
                batch_rows[key] = cached
            elif key not in seen_missing:
                seen_missing.add(key)
                missing.append(i)
        if missing:
            for key_index, row in zip(
                missing, self._resample(values[missing]), strict=True
            ):
                key = keys[key_index]
                batch_rows[key] = row
                _adapt_cache_put(key, row)
        return np.stack([batch_rows[key] for key in keys])

    def _resample(self, values: np.ndarray) -> np.ndarray:
        from mne.filter import resample

        # mne.filter.resample only accepts float64.
        return resample(
            np.asarray(values, dtype=np.float64),
            up=self.target_sfreq,
            down=self.source_sfreq,
            axis=-1,
        ).astype(np.float32)

    def channel_adaptation(self) -> dict[str, Any]:
        """Return backend-observed channel adaptation details."""
        if hasattr(self.backend, "get_channel_adaptation"):
            return dict(self.backend.get_channel_adaptation())
        return {
            "source_channels": list(self.ch_names),
            "target_channels": list(self.ch_names),
            "interpolated_channels": [],
            "zero_filled_channels": [],
            "dropped_channels": [],
        }


def prepare_backend(
    model_key: str,
    X: np.ndarray,
    *,
    backend: str = "auto",
    device: str = "auto",
    train_mode: str = "frozen",
    n_outputs: int | None = None,
    sfreq: float | None = None,
    ch_names: Sequence[str] | None = None,
    pooling: str = "mean",
    backend_kwargs: Mapping[str, Any] | None = None,
    model: Any | None = None,
) -> PreparedBackend:
    """Load and bind one backend using a common adaptation path.

    ``sfreq`` and ``ch_names`` are required, ``ch_names`` already normalized by
    the caller (see ``normalize_channel_names``). Foundation-model embeddings
    depend on the time scale and the montage, so neither is guessed: no rate is
    assumed and no generic placeholder names are made up.
    """
    values = np.asarray(X)
    if values.ndim != 3:
        raise ValueError("Foundation model input must be (sample, channel, time).")
    if not ch_names:
        raise ValueError(
            "prepare_backend requires ch_names: foundation-model embeddings are "
            "montage dependent, so channel names must be provided explicitly "
            "(e.g. signal_metadata.ch_names), already normalized."
        )
    if not sfreq:
        raise ValueError(
            "prepare_backend requires sfreq: the input is resampled from it to "
            "the model's rate, so the sampling rate of X must be provided "
            "explicitly (e.g. signal_metadata.sfreq)."
        )
    spec = get_foundation_model_spec(model_key)
    resolved_names = list(ch_names)
    source_sfreq = float(sfreq)
    target_sfreq = float(spec.pretrained_sfreq)
    model_n_times = round(values.shape[-1] * target_sfreq / source_sfreq)
    kwargs = dict(backend_kwargs or {})
    kwargs.setdefault("sfreq", target_sfreq)
    kwargs.setdefault("n_times", model_n_times)
    kwargs.setdefault("revision", spec.checkpoint_revision)
    if spec.checkpoint_filename is not None:
        kwargs.setdefault("filename", spec.checkpoint_filename)
    metadata = SignalMetadata(sfreq=target_sfreq, ch_names=resolved_names)
    if model is None:
        # Declared at load time — no separate binding step.
        model = load(
            model_key,
            backend=backend,
            n_outputs=n_outputs,
            device=device,
            train_mode=train_mode,
            pooling=pooling,
            electrode_names=resolved_names,
            signal_metadata=metadata,
            **kwargs,
        )
    else:
        # a model given by the caller (e.g. a test double) gets the input's
        model.signal_metadata_ = metadata
    return PreparedBackend(
        backend=model,
        spec=spec,
        source_sfreq=source_sfreq,
        target_sfreq=target_sfreq,
        ch_names=resolved_names,
        model_n_times=model_n_times,
    )

"""Shared foundation-backend loading and metadata binding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._specs import FoundationModelSpec, SignalMetadata
from ..registry import get_foundation_model_spec
from ._loader import load

__all__ = ["PreparedBackend", "prepare_backend"]


def _model_input_sfreq(model: Any, default_sfreq: float) -> float:
    """Return the input sampling rate a preloaded backend accepts."""
    inner = getattr(model, "_model", None)
    getter = getattr(inner, "get_base_model", None)
    base = getter() if getter is not None else inner
    for candidate in (
        getattr(base, "_input_sfreq", None),
        getattr(base, "sfreq", None),
        getattr(getattr(model, "signal_metadata_", None), "sfreq", None),
    ):
        if candidate is not None:
            return float(candidate)
    return float(default_sfreq)


@dataclass
class PreparedBackend:
    """A loaded backend plus signal metadata."""

    backend: Any
    spec: FoundationModelSpec
    source_sfreq: float
    target_sfreq: float
    ch_names: list[str]
    model_n_times: int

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
    resample: bool = True,
    backend_kwargs: Mapping[str, Any] | None = None,
    model: Any | None = None,
) -> PreparedBackend:
    """Load and bind one backend using a common adaptation path.

    ``sfreq`` and ``ch_names`` are required, ``ch_names`` already normalized by
    the caller (see ``normalize_channel_names``). Foundation-model embeddings
    depend on the time scale and the montage, so neither is guessed: no rate is
    assumed and no generic placeholder names are made up. When ``resample`` is
    true and ``sfreq`` differs from the model's pretrained rate, the backend
    attaches in-model resampling via braindecode's ``adapt_input(sfreq=...)``.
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
    will_resample = resample and source_sfreq != target_sfreq
    model_n_times = (
        round(values.shape[-1] * target_sfreq / source_sfreq)
        if will_resample
        else int(values.shape[-1])
    )
    kwargs = dict(backend_kwargs or {})
    kwargs.setdefault("sfreq", target_sfreq)
    kwargs.setdefault("n_times", model_n_times)
    if will_resample:
        kwargs.setdefault("input_sfreq", source_sfreq)
    kwargs.setdefault("revision", spec.checkpoint_revision)
    if spec.checkpoint_filename is not None:
        kwargs.setdefault("filename", spec.checkpoint_filename)
    metadata = SignalMetadata(sfreq=source_sfreq, ch_names=resolved_names)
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
        # Preloaded backends cannot attach adapt_input(sfreq=...) retroactively.
        built_sfreq = _model_input_sfreq(model, target_sfreq)
        if source_sfreq != built_sfreq:
            raise ValueError(
                f"Given model expects {built_sfreq:g} Hz input, "
                f"got sfreq={source_sfreq:g} Hz."
            )
        model.signal_metadata_ = metadata
    return PreparedBackend(
        backend=model,
        spec=spec,
        source_sfreq=source_sfreq,
        target_sfreq=target_sfreq,
        ch_names=resolved_names,
        model_n_times=model_n_times,
    )

"""Clone-safe sklearn estimators backed by lazily loaded foundation models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.utils.metadata_routing import AutoRequestMixin
from sklearn.utils.validation import check_is_fitted

from ._base import validate_precision
from ._channels import normalize_channel_names
from ._prepare import clear_adapt_cache, prepare_backend

# The embeddings of one frozen backbone, by window content: each fold of a
# cross-validation, and each head on that backbone, embeds a window once instead
# of once per fold. Another backbone replaces them, so the cache holds at most
# one embedding per window.
_FROZEN_EMBEDDING_CACHE: dict[str, Any] = {"fingerprint": None, "rows": {}}


def clear_frozen_embedding_cache() -> None:
    """Empty the shared frozen-backbone embedding and adapted-window caches."""
    _FROZEN_EMBEDDING_CACHE.update(fingerprint=None, rows={})
    clear_adapt_cache()


def _trained_state(module: Any) -> dict[str, Any]:
    """Return the state a fit can change: trainable parameters and buffers.

    Frozen weights are left out: they come back when the model is loaded
    again, the checkpoint's or the same random ones from their seed. A 4-bit
    (QLoRA) backbone is frozen, so its quantized weights, which a plain
    ``load_state_dict`` cannot read back, are left out.
    """
    keep = {name for name, p in module.named_parameters() if p.requires_grad}
    keep |= {name for name, _ in module.named_buffers()}
    return {key: value for key, value in module.state_dict().items() if key in keep}


def _release_fitted_backend(estimator: Any) -> None:
    """Release a fitted foundation estimator's torch backend after scoring.

    Drops the estimator's references to its loaded backend/backbone so the
    garbage collector can reclaim the model between CV folds. The estimator is
    unusable for prediction afterwards, so this must only run once the fold's
    predictions and metadata have been extracted.
    """
    backend = getattr(estimator, "backend_", None)
    if backend is not None and hasattr(backend, "release_memory"):
        backend.release_memory()
    if hasattr(estimator, "backend_"):
        estimator.backend_ = None
    if hasattr(estimator, "prepared_"):
        estimator.prepared_ = None


class FrozenBackboneTransformer(BaseEstimator, TransformerMixin):
    """Target-independent frozen feature extractor suitable for sklearn pipelines."""

    backend_ = None
    prepared_ = None

    def __init__(
        self,
        model_key: str,
        backend: str = "auto",
        device: str = "auto",
        pooling: str = "mean",
        sfreq: float | None = None,
        ch_names: list[str] | None = None,
        cache_embeddings: bool = False,
        backend_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model_key = model_key
        self.backend = backend
        self.device = device
        self.pooling = pooling
        self.sfreq = sfreq
        self.ch_names = ch_names
        self.cache_embeddings = cache_embeddings
        self.backend_kwargs = backend_kwargs

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        self.prepared_ = prepare_backend(
            self.model_key,
            backend=self.backend,
            X=X,
            n_outputs=None,
            device=self.device,
            train_mode="frozen",
            pooling=self.pooling,
            sfreq=self.sfreq,
            ch_names=normalize_channel_names(self.ch_names or []),
            backend_kwargs=self.backend_kwargs,
        )
        self.backend_ = self.prepared_.backend
        return self

    def _fingerprint(self) -> str:
        """Stable identity of this deterministic window->embedding mapping.

        The cache is shared by every transformer in the process, so the key
        holds everything that changes the embedding: the backend, its sampling
        rates, and its keyword arguments (checkpoint revision, channel
        interpolation, ...) too.
        """
        return json.dumps(
            [
                self.model_key,
                self.backend,
                self.pooling,
                self.prepared_.source_sfreq,
                self.prepared_.target_sfreq,
                self.prepared_.ch_names,
                self.backend_kwargs or {},
            ],
            sort_keys=True,
            default=str,
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self)
        if not self.cache_embeddings:
            adapted = self.prepared_.adapt(X, cache=True)
            values = np.asarray(self.backend_.transform(adapted))
            return values.reshape(len(values), -1)

        values = np.asarray(X, dtype=np.float32)
        fingerprint = self._fingerprint()
        if _FROZEN_EMBEDDING_CACHE["fingerprint"] != fingerprint:
            _FROZEN_EMBEDDING_CACHE.update(fingerprint=fingerprint, rows={})
        cache = _FROZEN_EMBEDDING_CACHE["rows"]
        keys = [
            (row.shape, hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest())
            for row in values
        ]
        missing = list(
            {key: i for i, key in enumerate(keys) if key not in cache}.values()
        )
        if missing:
            # Skip the window resampling cache: the smaller embeddings are
            # already cached here, so avoid hashing and storing windows twice.
            adapted = self.prepared_.adapt(values[missing], cache=False)
            computed = np.asarray(self.backend_.transform(adapted))
            computed = computed.reshape(len(computed), -1)
            for offset, index in enumerate(missing):
                cache[keys[index]] = computed[offset]
        return np.stack([cache[key] for key in keys])

    def release_memory(self) -> None:
        """Release the fitted backend's torch modules (see BackendBase)."""
        _release_fitted_backend(self)


class FoundationClassifier(AutoRequestMixin, ClassifierMixin, BaseEstimator):
    """Lazy trainable foundation-model classifier with grouped validation."""

    backend_ = None
    prepared_ = None
    checkpoint_path_ = None

    def __init__(
        self,
        model_key: str,
        backend: str = "auto",
        train_mode: str = "full",
        device: str = "auto",
        n_outputs: int | None = None,
        sfreq: float | None = None,
        ch_names: list[str] | None = None,
        trainer: dict[str, Any] | None = None,
        lora: dict[str, Any] | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        checkpoints: dict[str, Any] | None = None,
        class_weight: str | dict[Any, float] | None = "balanced",
        random_state: int = 42,
    ) -> None:
        self.model_key = model_key
        self.backend = backend
        self.train_mode = train_mode
        self.device = device
        self.n_outputs = n_outputs
        self.sfreq = sfreq
        self.ch_names = ch_names
        self.trainer = trainer
        self.lora = lora
        self.backend_kwargs = backend_kwargs
        self.checkpoints = checkpoints
        self.class_weight = class_weight
        self.random_state = random_state

    def get_metadata_routing(self):
        """Ask for each window's group in ``fit`` (its sample weight is asked for
        through ``AutoRequestMixin``)."""
        requests = super().get_metadata_routing()
        requests.fit.add_auto_request("groups")
        return requests

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ):
        """Fine-tune the model on labelled windows.

        Parameters
        ----------
        X : np.ndarray of shape (n_windows, n_channels, n_times)
            Windows in microvolts.
        y : np.ndarray of shape (n_windows,)
            Class labels.
        groups : np.ndarray of shape (n_windows,), optional
            The group (e.g. subject) of each window: the validation split keeps
            each group on one side.
        sample_weight : np.ndarray of shape (n_windows,), optional
            Weights of each window's loss, rescaled to average 1, e.g.
            :func:`coco_pipe.utils.balanced_sample_weights`. Needs
            ``class_weight=None``.

        Returns
        -------
        self : FoundationClassifier

        Raises
        ------
        ValueError
            If ``sample_weight`` is given with a ``class_weight``.
        """
        import torch

        if sample_weight is not None and self.class_weight is not None:
            raise ValueError("sample_weight needs class_weight=None.")
        trainer = dict(self.trainer or {})
        precision = validate_precision(trainer.get("precision", "fp32"))
        # Seed torch so random_state controls head init, dropout, and batch
        # shuffling — not just the group split.
        torch.manual_seed(self.random_state)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if self.n_outputs is not None and self.n_outputs != len(self.classes_):
            raise ValueError(
                f"n_outputs={self.n_outputs} must equal the number of classes "
                f"({len(self.classes_)})."
            )
        n_outputs = self.n_outputs or len(self.classes_)
        class_weights = None
        if self.class_weight == "balanced":
            from sklearn.utils.class_weight import compute_class_weight

            class_weights = compute_class_weight("balanced", classes=self.classes_, y=y)
        elif isinstance(self.class_weight, dict):
            class_weights = np.asarray(
                [self.class_weight.get(c, 1.0) for c in self.classes_],
                dtype=float,
            )
        train_mode = "frozen" if self.train_mode == "linear_probe" else self.train_mode
        backend_kwargs = dict(self.backend_kwargs or {})
        if self.lora:
            backend_kwargs.update(
                {
                    "lora_r": self.lora.get("r", 16),
                    "lora_alpha": self.lora.get("alpha", 32),
                    "lora_dropout": self.lora.get("dropout", 0.0),
                    "lora_target_modules": self.lora.get(
                        "target_modules", "all-linear"
                    ),
                }
            )
        self.prepared_ = prepare_backend(
            self.model_key,
            X=X,
            backend=self.backend,
            n_outputs=n_outputs,
            device=self.device,
            train_mode=train_mode,
            sfreq=self.sfreq,
            ch_names=normalize_channel_names(self.ch_names or []),
            backend_kwargs=backend_kwargs,
        )
        self.backend_ = self.prepared_.backend
        self.backend_.fit(
            self.prepared_.adapt(X, cache=True),
            # the network's outputs are classes_ in order: train on their indices
            np.searchsorted(self.classes_, y),
            groups=groups,
            class_weight=class_weights,
            sample_weight=sample_weight,
            random_state=self.random_state,
            max_epochs=trainer.get("max_epochs", 10),
            batch_size=trainer.get("batch_size", 32),
            validation_fraction=trainer.get("validation_fraction", 0.2),
            lr=trainer.get("lr", 1e-3),
            weight_decay=trainer.get("weight_decay", 0.01),
            head_weight_decay=trainer.get("head_weight_decay"),
            backbone_dropout=trainer.get("backbone_dropout"),
            early_stopping_patience=trainer.get("early_stopping_patience"),
            lr_warmup_epochs=trainer.get("lr_warmup_epochs", 0),
            accumulate_grad_batches=trainer.get("accumulate_grad_batches", 1),
            focal_gamma=trainer.get("focal_gamma"),
            probe_epochs=trainer.get("probe_epochs", 0),
            probe_lr=trainer.get("probe_lr"),
            precision=precision,
        )
        self.checkpoint_path_ = None
        checkpoint = dict(self.checkpoints or {})
        if checkpoint.get("output_dir"):
            import torch

            output_dir = Path(checkpoint["output_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            self.checkpoint_path_ = output_dir / (
                f"{self.model_key}_{self.train_mode}_{uuid4().hex[:12]}.pt"
            )
            components = self._checkpoint_components()
            if components:
                torch.save(
                    {
                        "format_version": 1,
                        "model_key": self.model_key,
                        "train_mode": self.train_mode,
                        "components": {
                            name: _trained_state(component)
                            for name, component in components.items()
                        },
                    },
                    self.checkpoint_path_,
                )
        return self

    def _checkpoint_components(self) -> dict[str, Any]:
        """Return the backend's restorable torch modules (empty if unfitted)."""
        return (
            self.backend_.checkpoint_components() if self.backend_ is not None else {}
        )

    def restore_checkpoint(self, path: str | Path | None = None):
        """Restore every saved backend component into this fitted estimator."""
        import torch

        check_is_fitted(self)
        checkpoint_path = Path(path or self.checkpoint_path_ or "")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        payload = torch.load(
            checkpoint_path,
            map_location=self.backend_.device,
            weights_only=True,
        )
        components = self._checkpoint_components()
        missing = sorted(set(payload["components"]) - set(components))
        if missing:
            raise ValueError(f"Checkpoint components are unavailable: {missing}")
        for name, state in payload["components"].items():
            component = components[name]
            absent = sorted(set(_trained_state(component)) - set(state))
            if absent:
                raise ValueError(
                    f"Checkpoint component {name!r} lacks weights this model "
                    f"trains: {absent[:5]}"
                )
            # the frozen weights stay those of the pretrained checkpoint
            unexpected = component.load_state_dict(state, strict=False).unexpected_keys
            if unexpected:
                raise ValueError(
                    f"Checkpoint component {name!r} holds weights this model "
                    f"lacks: {unexpected[:5]}"
                )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self)
        indices = np.asarray(self.backend_.predict(self.prepared_.adapt(X, cache=True)))
        return self.classes_[indices]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self)
        return np.asarray(
            self.backend_.predict_proba(self.prepared_.adapt(X, cache=True))
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return the window embeddings of the fitted backbone.

        The vector :class:`FrozenBackboneTransformer` gives, here from the
        weights this fit left; for CTNet, Deep4Net, EEGNet and
        ShallowFBCSPNet, the flattened input of their final layer. With
        ``ExperimentConfig(keep_test_embeddings=True)``, each outer fold keeps
        those of its test rows.
        """
        check_is_fitted(self)
        values = np.asarray(
            self.backend_.transform(self.prepared_.adapt(X, cache=True))
        )
        return values.reshape(len(values), -1)

    def release_memory(self) -> None:
        """Release the fitted backend's torch modules (see BackendBase)."""
        _release_fitted_backend(self)

    def get_training_history(self) -> list[dict[str, Any]]:
        return self.backend_.training_history() if self.backend_ is not None else []

    def get_checkpoint_manifest(self) -> dict[str, Any]:
        return {
            "checkpoint_path": (
                str(self.checkpoint_path_)
                if self.checkpoint_path_ is not None
                else None
            )
        }

    def get_model_card_info(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "backend": self.backend,
            "train_mode": self.train_mode,
            "sfreq": self.sfreq,
            "ch_names": self.ch_names,
            "trainer": dict(self.trainer or {}),
            "lora": dict(self.lora or {}),
            "checkpoint_revisions": dict(
                getattr(self.backend_, "checkpoint_revisions", {})
            ),
        }

    def get_artifact_metadata(self) -> dict[str, Any]:
        return {
            "history": self.get_training_history(),
            "checkpoints": self.get_checkpoint_manifest(),
            "model_card": self.get_model_card_info(),
        }

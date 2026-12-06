"""
BrainDecode Backend
===================

Backend that loads pretrained EEG/MEG models from the braindecode library
via ``Model.from_pretrained()``. Supports REVE, CBraMod, BIOT, LaBraM, EEGPT,
SignalJEPA, BENDR, LUNA and ST-EEGFormer (large, largeV2), and builds CTNet,
Deep4Net, EEGNet and ShallowFBCSPNet, which have no checkpoint, from random
weights.

To add a new braindecode model: add one entry to ``_BD_MODEL_MAP`` and one
``FoundationModelSpec`` entry in ``coco_pipe/decoding/_specs.py``.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import warnings
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from .._specs import SignalMetadata
from ._base import BackendBase, check_weights, resolve_revision, seeded

if TYPE_CHECKING:
    from .._specs import FoundationModelSpec

_BD_MODEL_MAP: dict[str, tuple[str, str]] = {
    "reve": ("REVE", "braindecode.models"),
    "cbramod": ("CBraMod", "braindecode.models"),
    "biot": ("BIOT", "braindecode.models"),
    "labram": ("Labram", "braindecode.models"),
    "eegpt": ("EEGPT", "braindecode.models"),
    "signaljepa": ("SignalJEPA_Contextual", "braindecode.models"),
    "bendr": ("BENDR", "braindecode.models"),
    "luna": ("LUNA", "braindecode.models"),
    "steegformer_large": ("STEEGFormer", "braindecode.models"),
    "steegformer_largev2": ("STEEGFormer", "braindecode.models"),
    "ctnet": ("CTNet", "braindecode.models"),
    "deep4net": ("Deep4Net", "braindecode.models"),
    "eegnet": ("EEGNet", "braindecode.models"),
    "shallowfbcspnet": ("ShallowFBCSPNet", "braindecode.models"),
}

# TUEG pretraining.yml (data_max - data_min) in microvolts for BENDR's SCALE.
_BENDR_SCALE_MAX = 3276.7 - (-1583.9258304722666)


def _base_model(model):
    """Unwrap a PEFT wrapper when present."""
    getter = getattr(model, "get_base_model", None)
    return getter() if getter is not None else model


def _channel_target(model_key: str) -> list[dict[str, str]]:
    """Return the fixed target montage for BIOT (16 bipolar) or BENDR (19 EEG)."""
    if model_key == "biot":
        from braindecode.models.biot import BIOT_CHANNEL_ORDER

        return [{"ch_name": name} for name in BIOT_CHANNEL_ORDER[:16]]
    if model_key == "bendr":
        from braindecode.models.bendr import BENDR_CHANNEL_ORDER

        return [{"ch_name": name} for name in BENDR_CHANNEL_ORDER[:-1]]
    raise ValueError(f"{model_key!r} has no fixed channel target.")


def _mne_chs_info(
    electrode_names: list[str], sfreq: float, *, on_missing: str
) -> list[dict]:
    """Attach standard 10-20 3D positions via MNE's colin27_1020 montage."""
    import mne

    info = mne.create_info(electrode_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage("colin27_1020", match_case=False, on_missing=on_missing)
    return info["chs"]


def _biot_normalize(_module, args):
    """Divide each bipolar channel by its 95th abs-percentile (BIOT authors)."""
    import torch

    x = args[0]
    scale = (
        torch.quantile(x.float().abs(), 0.95, dim=-1, keepdim=True).to(x.dtype) + 1e-8
    )
    return (x / scale, *args[1:])


def _eegpt_normalize(_module, args):
    """Average-reference and convert microvolts to millivolts (EEGPT authors)."""
    x = args[0]
    return ((x - x.mean(dim=1, keepdim=True)) * 0.001, *args[1:])


def _bendr_scale(x):
    """Apply dn3 Deep1010 min-max normalization and append the SCALE channel."""
    import torch

    low = x.amin(dim=(1, 2), keepdim=True)
    high = x.amax(dim=(1, 2), keepdim=True)
    ptp = high - low
    safe_ptp = torch.where(ptp > 0, ptp, torch.ones_like(ptp))
    normed = torch.where(ptp > 0, 2.0 * (x - low) / safe_ptp - 1.0, torch.zeros_like(x))
    scale = 2.0 * ((ptp / _BENDR_SCALE_MAX).clamp(max=1.0) - 0.5)
    return torch.cat([normed, scale.expand(-1, 1, x.shape[-1])], dim=1)


class BrainDecodeBackend(BackendBase):
    """Backend that delegates to braindecode.models.<Model>.from_pretrained().

    Covers REVE, CBraMod, BIOT, LaBraM, EEGPT, SignalJEPA, BENDR, LUNA,
    ST-EEGFormer, and CTNet, Deep4Net, EEGNet, ShallowFBCSPNet from random
    weights.

    Training modes: frozen, full, lora.
    QLoRA is not supported (requires HF quantization in from_pretrained).

    BrainDecode's dict output is unwrapped in ``_forward_features`` and
    ``_forward_logits`` — no dict leaks outside those methods.
    """

    def __init__(
        self,
        metadata: FoundationModelSpec,
        model,
        n_outputs: int | None,
        device: str,
        train_mode: str,
        task: str,
        pooling: str = "mean",
    ) -> None:
        self._metadata = metadata
        self._model = model
        self._n_outputs = n_outputs
        self._device = device
        self._train_mode = train_mode
        self._task = task
        self._pooling = pooling
        self._bendr_channel_layer = None
        self.signal_metadata_: SignalMetadata | None = None

    def release_memory(self) -> None:
        """Drop references to loaded torch modules so GC can reclaim them."""
        super().release_memory()
        self._bendr_channel_layer = None

    @classmethod
    def is_available(cls) -> bool:
        """Check whether braindecode and torch are installed.

        Returns
        -------
        available : bool
            ``True`` if both ``braindecode`` and ``torch`` are importable.
        """
        return (
            importlib.util.find_spec("braindecode") is not None
            and importlib.util.find_spec("torch") is not None
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_key: str,
        metadata: FoundationModelSpec,
        n_outputs: int | None,
        device: str,
        train_mode: str,
        task: str = "classification",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_target_modules: str | list[str] = "all-linear",
        lora_dropout: float = 0.05,
        pretrained: bool = True,
        seed: int | None = None,
        **kw,
    ) -> BrainDecodeBackend:
        """Load a pretrained braindecode model and return an initialised backend.

        Parameters
        ----------
        model_key : str
            Registry key for the model (e.g. ``"cbramod"``). Must be present
            in ``_BD_MODEL_MAP``.
        metadata : FoundationModelSpec
            Registry spec providing ``hub_repo`` and signal metadata.
        n_outputs : int or None
            Number of output units. ``None`` = headless feature extractor.
        device : str
            Resolved device string (``"cpu"``, ``"cuda"``, ``"mps"``).
        train_mode : str
            One of ``"frozen"``, ``"full"``, ``"lora"``. ``"qlora"`` raises
            ``NotImplementedError``.
        task : str, default ``"classification"``
            ``"classification"`` or ``"regression"``.
        lora_r : int, default 16
            LoRA rank. Ignored unless ``train_mode="lora"``.
        lora_alpha : int, default 32
            LoRA scaling factor.
        lora_target_modules : str or list of str, default ``"all-linear"``
            Which modules to inject LoRA adapters into.
        lora_dropout : float, default 0.05
            Dropout probability inside LoRA adapters.
        pretrained : bool, default True
            ``False`` keeps the checkpoint's architecture and draws new weights
            from ``seed``.
        seed : int or None
            The seed of random weights; only with ``pretrained=False``.
        **kw
            Extra keyword arguments forwarded to ``Model.from_pretrained``.

        Returns
        -------
        backend : BrainDecodeBackend
            A fully initialised backend instance.

        Raises
        ------
        ImportError
            If braindecode or torch is not installed.
        ValueError
            If ``model_key`` is not in ``_BD_MODEL_MAP``, if the model does not
            support ``train_mode``, or if pretrained weights are asked of a
            model without a checkpoint.
        NotImplementedError
            If ``train_mode="qlora"``.
        """
        if not cls.is_available():
            raise ImportError(
                f"Model '{model_key}' requires braindecode and torch.\n"
                'To install: pip install "coco-pipe[braindecode]"'
            )
        if model_key not in _BD_MODEL_MAP:
            raise ValueError(
                f"BrainDecodeBackend does not support '{model_key}'. "
                f"Supported: {sorted(_BD_MODEL_MAP)}"
            )
        check_weights(pretrained, seed)
        if train_mode == "qlora":
            raise NotImplementedError(
                "QLoRA is not supported by BrainDecodeBackend. "
                "Use train_mode='lora' instead."
            )
        if train_mode not in metadata.supported_train_modes:
            raise ValueError(
                f"{metadata.display_name} supports train_mode in "
                f"{metadata.supported_train_modes}, got {train_mode!r} "
                "('frozen' is the linear probe)."
            )
        if metadata.hub_repo is None and pretrained:
            raise ValueError(
                f"{metadata.display_name} has no pretrained weights: train it from "
                "random weights, with pretrained=False and a seed."
            )

        class_name, module_path = _BD_MODEL_MAP[model_key]
        models_module = importlib.import_module(module_path)
        electrode_names = kw.pop("electrode_names", None)
        pooling = kw.pop("pooling", "mean")
        if model_key == "reve":
            if pooling not in {"mean", "attention"}:
                raise ValueError(
                    f"REVE supports pooling='mean' or 'attention', got {pooling!r}."
                )
        elif pooling != "mean":
            raise ValueError(
                f"braindecode models support pooling='mean', got {pooling!r}."
            )
        sfreq = float(kw.pop("sfreq", metadata.pretrained_sfreq))
        input_sfreq = kw.pop("input_sfreq", None)
        resample_sfreq = (
            float(input_sfreq)
            if input_sfreq is not None and float(input_sfreq) != sfreq
            else None
        )
        n_times = int(kw.pop("n_times", round(sfreq * 2)))
        fill_missing = bool(kw.pop("fill_missing_channels", False))
        revision = kw.pop("revision", metadata.checkpoint_revision)
        if metadata.hub_repo is not None:
            revision = resolve_revision(
                metadata.hub_repo, revision, token=kw.get("token")
            )
        filename = kw.pop("filename", metadata.checkpoint_filename)
        model_cls = getattr(models_module, class_name)
        raw_chs = (
            [{"ch_name": name} for name in electrode_names] if electrode_names else None
        )

        # Per-model construction kwargs: delegate channel mapping to braindecode's
        # adapt_input / ChannelLayer where fixed layouts apply (BIOT, EEGPT, BENDR),
        # keep LaBraM's per-batch ch_names, and supply MNE 10-20 coordinates only
        # where braindecode needs positions on chs_info (LUNA, ST-EEGFormer,
        # SignalJEPA scratch).
        if model_key == "biot":
            if not raw_chs:
                raise ValueError("BIOT requires electrode_names.")
            target = _channel_target("biot")
            kw["chs_info"] = target
            kw["n_chans"] = len(target)
            kw.setdefault("sfreq", sfreq)
            kw.setdefault("n_times", n_times)
        elif model_key == "eegpt":
            if not raw_chs:
                raise ValueError("EEGPT requires electrode_names.")
            from braindecode.models.eegpt import CHANNEL_DICT

            vocab = {name.upper() for name in CHANNEL_DICT}
            kept = [name for name in electrode_names if name.upper() in vocab]
            if not kept:
                raise ValueError(
                    "EEGPT: no input channel is in its 62-channel vocabulary "
                    f"(got {electrode_names})."
                )
            kw.update(
                chs_info=[{"ch_name": name} for name in kept],
                n_chans=len(kept),
                n_times=n_times,
                sfreq=sfreq,
                chan_proj_type="none",
            )
        elif model_key == "bendr":
            if not raw_chs:
                raise ValueError("BENDR requires electrode_names.")
            kw.pop("chs_info", None)
            kw["n_chans"] = 20
            kw.setdefault("sfreq", sfreq)
            kw.setdefault("n_times", n_times)
        elif model_key == "reve":
            if raw_chs and "chs_info" not in kw:
                kw["chs_info"] = raw_chs
            kw.setdefault("sfreq", sfreq)
            kw.setdefault("n_times", n_times)
            kw.setdefault("attention_pooling", True)
            kw.setdefault("on_non_divisible", "crop")
        elif model_key == "labram":
            if electrode_names:
                kw.setdefault("n_chans", len(electrode_names))
            kw.setdefault("sfreq", sfreq)
            kw.setdefault("n_times", n_times)
            kw.setdefault("on_non_divisible", "error")
        elif model_key == "luna":
            if electrode_names:
                kw.setdefault("n_chans", len(electrode_names))
                if "chs_info" not in kw:
                    kw["chs_info"] = _mne_chs_info(
                        electrode_names, sfreq, on_missing="raise"
                    )
            kw.setdefault("sfreq", sfreq)
            kw.setdefault("n_times", n_times)
            kw.setdefault("embed_dim", 64)
            kw.setdefault("num_queries", 4)
            kw.setdefault("depth", 8)
            kw.setdefault("on_non_divisible", "error")
        elif model_key == "signaljepa":
            kw.setdefault("channel_embedding", "pretrain_aligned")
            if electrode_names:
                kw.setdefault("n_chans", len(electrode_names))
                if "chs_info" not in kw:
                    kw["chs_info"] = (
                        _mne_chs_info(electrode_names, sfreq, on_missing="raise")
                        if kw["channel_embedding"] == "scratch"
                        else raw_chs
                    )
            kw.setdefault("sfreq", sfreq)
            kw.setdefault("n_times", n_times)
        elif model_key.startswith("steegformer"):
            if electrode_names:
                kw.setdefault("n_chans", len(electrode_names))
                if "chs_info" not in kw:
                    kw["chs_info"] = _mne_chs_info(
                        electrode_names, sfreq, on_missing="ignore"
                    )
            kw.setdefault("sfreq", sfreq)
            kw.setdefault("n_times", n_times)
            kw.setdefault("on_non_divisible", "error")
        elif model_key == "cbramod":
            if electrode_names:
                kw.setdefault("n_chans", len(electrode_names))
            kw.setdefault("sfreq", sfreq)
            kw.setdefault("n_times", n_times)
        elif metadata.hub_repo is None:
            kw.update(n_chans=len(electrode_names), n_times=n_times, sfreq=sfreq)
            if model_key == "eegnet":
                # the max-norm dense head of the paper; braindecode deprecates False
                kw.setdefault("final_layer_with_constraint", True)

        load_kwargs = dict(kw)
        load_kwargs["revision"] = revision
        if filename is not None:
            load_kwargs["filename"] = filename
        if n_outputs is not None:
            load_kwargs["n_outputs"] = n_outputs
        if metadata.hub_repo is not None:
            with warnings.catch_warnings():
                # LaBraM beyond 16 s: the extra time embeddings would be untrained
                warnings.filterwarnings("error", "The checkpoint holds")
                # ST-EEGFormer without its channel slots (input channel i -> slot i)
                warnings.filterwarnings("error", "STEEGFormer: .*identity")
                model = model_cls.from_pretrained(metadata.hub_repo, **load_kwargs)
        # backbone, LoRA and head all drawn from the seed, on the CPU
        with contextlib.nullcontext() if pretrained else seeded(seed):
            if metadata.hub_repo is None:
                model = model_cls(n_outputs=n_outputs, **kw)
            elif not pretrained:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", "Modifying chs_info argument")
                    model = type(model).from_config(model.get_config())

            bendr_channel_layer = None
            adapt_kw: dict = {}
            if model_key == "biot":
                adapt_kw.update(
                    chs_info=raw_chs,
                    channel_strategy="spline" if fill_missing else "exact",
                )
            elif model_key == "eegpt":
                adapt_kw.update(chs_info=raw_chs, channel_strategy="exact")
            elif model_key == "bendr":
                from braindecode.modules import ChannelLayer

                bendr_channel_layer = ChannelLayer(
                    _channel_target("bendr"),
                    "spline" if fill_missing else "exact",
                    raw_chs,
                )
            if resample_sfreq is not None:
                adapt_kw["sfreq"] = resample_sfreq
            if adapt_kw:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", ".*resampled inside the model")
                    model.adapt_input(**adapt_kw)

            if model_key == "biot":
                model.encoder.register_forward_pre_hook(_biot_normalize)
            elif model_key == "eegpt":
                model.target_encoder.register_forward_pre_hook(_eegpt_normalize)
            elif model_key == "labram" and electrode_names:
                # As in the authors' code, each channel takes the position
                # embedding of its name, so a subset of the pretraining channels
                # is fed as is.
                model.forward = partial(model.forward, ch_names=list(electrode_names))

            if train_mode == "frozen":
                for param in model.parameters():
                    param.requires_grad = False
                model.eval()
            elif train_mode == "lora":
                from peft import LoraConfig, get_peft_model

                lora_cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=lora_target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                )
                model = get_peft_model(model, lora_cfg)
            # full: no changes — all params trainable

            if n_outputs is not None and metadata.hub_repo is not None:
                model.reset_head(n_outputs)
        model = model.to(device)
        if bendr_channel_layer is not None:
            bendr_channel_layer = bendr_channel_layer.to(device)

        backend = cls(
            metadata=metadata,
            model=model,
            n_outputs=n_outputs,
            device=device,
            train_mode=train_mode,
            task=task,
            pooling=pooling,
        )
        backend._bendr_channel_layer = bendr_channel_layer
        if electrode_names:
            backend._expected_n_chans = len(electrode_names)
        if metadata.hub_repo is not None:
            backend.checkpoint_revisions = {metadata.hub_repo: revision}
        backend.weights_seed = None if pretrained else int(seed)
        return backend

    def _native_input(self, X: np.ndarray) -> np.ndarray:
        if self._metadata.name in {"biot", "eegpt"}:
            # Normalized by forward pre-hooks after channel_layer + input_resample.
            return np.asarray(X, dtype=np.float32)
        return super()._native_input(X)

    def _forward_logits(self, model, tensor, model_key: str):
        if model_key == "bendr":
            # The head reads the features of ``transform``, not BENDR's start
            # token (see ``_forward_features``).
            features = self._forward_features(model, tensor, model_key).mean(dim=1)
            return model.final_layer(features)
        out = model(tensor)
        return out["logits"] if isinstance(out, dict) else out

    def _forward_features(self, model, tensor, model_key: str):
        if model_key in {"ctnet", "deep4net", "eegnet", "shallowfbcspnet"}:
            # what their final layer reads, flattened: its last axis is time
            out = model(tensor, return_features=True)
            return out["features"].flatten(start_dim=1)
        if model_key == "bendr":
            # BENDR's own features are the output at the start token, which
            # pretraining never trained (Kostas et al. 2021), so they barely
            # vary between inputs. Return the contextualized time tokens instead.
            resampler = getattr(_base_model(model), "input_resample", None)
            if resampler is not None:
                tensor = resampler(tensor)
            if self._bendr_channel_layer is not None:
                tensor, _ = self._bendr_channel_layer(tensor)
            tensor = _bendr_scale(tensor)
            context = model.contextualizer(model.encoder(tensor))
            return context[:, :, 1:].transpose(1, 2)
        out = model(tensor, return_features=True)
        if not isinstance(out, dict):
            return out
        # BIOT's features are the mean of its tokens
        return out["tokens"] if model_key == "biot" else out["features"]

    def _pool_reve(self, tokens, pooling: str):
        if pooling == "attention":
            return _base_model(self._model)._attention_pooling(tokens)
        if pooling == "mean":
            return tokens.mean(dim=(1, 2))
        raise ValueError(
            f"REVE supports pooling='mean' or 'attention', got {pooling!r}."
        )

    def pool_tokens(self, tokens: np.ndarray, pooling: str) -> np.ndarray:
        """Pool REVE tokens by ``'mean'`` or ``'attention'``."""
        if self._metadata.name != "reve":
            return super().pool_tokens(tokens, pooling)
        import torch

        if pooling not in {"mean", "attention"}:
            raise ValueError(
                f"REVE supports pooling='mean' or 'attention', got {pooling!r}."
            )
        batch_size = self._eval_batch_size()
        chunks = []
        with self._no_grad():
            for start in range(0, len(tokens), batch_size):
                batch = torch.from_numpy(tokens[start : start + batch_size]).to(
                    self._device
                )
                chunks.append(self._from_tensor(self._pool_reve(batch, pooling)))
        return np.concatenate(chunks, axis=0)

    def _get_skorch_module(self):
        import torch.nn as nn

        class _BDSklearnModule(nn.Module):
            def __init__(self, backend, output_dim: int) -> None:
                super().__init__()
                self._backend = backend
                self._output_dim = output_dim
                self.model = backend._model

            def forward(self, X, sample_weight=None):
                # sample_weight goes to the loss (_training._SampleWeightedLoss)
                backend = self._backend
                return backend._forward_logits(self.model, X, backend._metadata.name)

            def train(self, mode: bool = True):
                super().train(mode)
                if mode and self._backend._train_mode == "frozen":
                    self._backend._set_backbone_eval()
                return self

        return _BDSklearnModule

    def _set_backbone_eval(self) -> None:
        self._model.eval()
        for module in self._model.modules():
            if any(
                parameter.requires_grad
                for parameter in module.parameters(recurse=False)
            ):
                module.train()

    def transform(
        self, X: np.ndarray, *, return_tokens: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Extract backbone embeddings without running the classification head.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_channels, n_times)
            EEG/MEG epochs.

        Returns
        -------
        embeddings : np.ndarray of shape (n_samples, embedding_dim)
            Backbone feature vectors.
        """
        self._validate(X)
        X = self._native_input(X)
        batch_size = self._eval_batch_size()
        embedding_chunks = []
        token_chunks = []
        with self._no_grad():
            for start in range(0, len(X), batch_size):
                tensor = self._to_tensor(X[start : start + batch_size])
                tokens = self._forward_features(
                    self._model, tensor, self._metadata.name
                )
                if tokens.ndim < 3:
                    pooled = tokens
                elif self._metadata.name == "reve":
                    pooled = self._pool_reve(tokens, self._pooling)
                else:
                    pooled = tokens.flatten(start_dim=1, end_dim=-2).mean(dim=1)
                embedding_chunks.append(self._from_tensor(pooled))
                if return_tokens:
                    if tokens.ndim < 3:
                        raise NotImplementedError(
                            f"{self._metadata.display_name} exposes only a pooled "
                            "feature tensor; native token extraction is unavailable."
                        )
                    if self._metadata.name == "labram":
                        # one token per channel and time patch, channel-major
                        tokens = tokens.unflatten(1, (tensor.shape[1], -1))
                    elif self._metadata.name.startswith("steegformer"):
                        # one token per time patch and channel, time-major
                        tokens = tokens.unflatten(1, (-1, tensor.shape[1]))
                    token_chunks.append(self._from_tensor(tokens))
        embeddings = np.concatenate(embedding_chunks, axis=0)
        if return_tokens:
            return embeddings, np.concatenate(token_chunks, axis=0)
        return embeddings

    def get_token_output_metadata(self) -> dict[str, object]:
        """Describe the upstream feature tensor.

        LaBraM's tokens, one per channel and time patch in a flat axis, are split
        into those two axes.
        """
        # ST-EEGFormer's patch tokens (its CLS token is not a window token)
        steegformer = {
            "token_source": "return_features.features",
            "token_axes": ["window", "time_patch", "channel", "feature"],
            "token_observation_axes": ["time_patch", "channel"],
            "token_feature_axis": "feature",
        }
        layouts = {
            "reve": {
                "token_source": "return_features.features",
                "token_axes": ["window", "channel", "time_patch", "feature"],
                "token_observation_axes": ["channel", "time_patch"],
                "token_feature_axis": "feature",
            },
            "cbramod": {
                "token_source": "return_features.features",
                "token_axes": ["window", "channel", "time_patch", "feature"],
                "token_observation_axes": ["channel", "time_patch"],
                "token_feature_axis": "feature",
            },
            "biot": {
                "token_source": "return_features.tokens",
                "token_axes": ["window", "channel", "time_patch", "feature"],
                "token_observation_axes": ["channel", "time_patch"],
                "token_feature_axis": "feature",
            },
            "labram": {
                "token_source": "return_features.features",
                "token_axes": ["window", "channel", "time_patch", "feature"],
                "token_observation_axes": ["channel", "time_patch"],
                "token_feature_axis": "feature",
            },
            "steegformer_large": steegformer,
            "steegformer_largev2": steegformer,
            "luna": {
                "token_source": "return_features.features",
                "token_axes": ["window", "time_patch", "feature"],
                "token_observation_axes": ["time_patch"],
                "token_feature_axis": "feature",
            },
            "signaljepa": {
                "token_source": "return_features.features",
                "token_axes": ["window", "context_token", "feature"],
                "token_observation_axes": ["context_token"],
                "token_feature_axis": "feature",
            },
            "eegpt": {
                "token_source": "return_features.features",
                "token_axes": ["window", "time_patch", "summary_feature"],
                "token_observation_axes": ["time_patch"],
                "token_feature_axis": "summary_feature",
            },
            "bendr": {
                "token_source": "contextualizer_output",
                "token_axes": ["window", "context_token", "feature"],
                "token_observation_axes": ["context_token"],
                "token_feature_axis": "feature",
            },
        }
        metadata = layouts.get(self._metadata.name)
        if metadata is None:
            raise NotImplementedError(
                f"{self._metadata.display_name} does not expose a documented "
                "native token representation."
            )
        return metadata

    def checkpoint_components(self) -> dict:
        """BrainDecode keeps one model (LoRA-wrapped when applicable)."""
        return {"model": self._model}

    def get_channel_adaptation(self) -> dict:
        """Describe how the input channels reach the model."""
        meta = self.signal_metadata_
        source = list(meta.ch_names) if meta is not None else []
        layer = getattr(_base_model(self._model), "channel_layer", None)
        if layer is None:
            layer = self._bendr_channel_layer
        if layer is None:
            return {
                "source_channels": source,
                "target_channels": source,
                "interpolated_channels": [],
                "zero_filled_channels": [],
                "dropped_channels": [],
            }
        target = [c["ch_name"] for c in layer.target]
        if self._bendr_channel_layer is not None:
            target = [*target, "SCALE"]
        unobserved = [
            c["ch_name"]
            for c, obs in zip(layer.target, layer.observed.tolist(), strict=True)
            if not obs
        ]
        is_zero = layer.strategy == "zero"
        col_used = (layer.weight.abs().sum(dim=0) > 0).tolist()
        dropped = [
            name for name, used in zip(source, col_used, strict=False) if not used
        ]
        return {
            "source_channels": source,
            "target_channels": target,
            "interpolated_channels": [] if is_zero else unobserved,
            "zero_filled_channels": unobserved if is_zero else [],
            "dropped_channels": dropped,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Run a full forward pass and return predictions.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_channels, n_times)
            EEG/MEG epochs.

        Returns
        -------
        predictions : np.ndarray of shape (n_samples,)
            Predicted class indices (classification) or continuous values
            (regression).
        """
        self._validate(X)
        X = self._native_input(X)
        batch_size = self._eval_batch_size()
        is_regression = getattr(self, "_task", "classification") == "regression"
        chunks = []
        with self._no_grad():
            for start in range(0, len(X), batch_size):
                tensor = self._to_tensor(X[start : start + batch_size])
                logits = self._forward_logits(self._model, tensor, self._metadata.name)
                if is_regression:
                    chunks.append(self._from_tensor(logits).squeeze(-1))
                else:
                    chunks.append(self._from_tensor(logits.argmax(dim=-1)))
        return np.concatenate(chunks, axis=0)

    def reset_head(self, n_outputs: int) -> BrainDecodeBackend:
        """Replace the classification head without modifying backbone weights.

        Parameters
        ----------
        n_outputs : int
            Number of output units for the new head.

        Returns
        -------
        self : BrainDecodeBackend
            The backend with the updated head.
        """
        self._model.reset_head(n_outputs)
        self._model.to(self._device)
        self._n_outputs = n_outputs
        return self

    def configure_peft(self, lora_config: dict) -> BrainDecodeBackend:
        """Apply LoRA adapters to the backbone post-hoc.

        Parameters
        ----------
        lora_config : dict
            Keyword arguments forwarded to ``peft.LoraConfig``.

        Returns
        -------
        self : BrainDecodeBackend
            The backend with LoRA adapters injected and ``train_mode`` set
            to ``"lora"``.
        """
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(**lora_config)
        self._model = get_peft_model(self._model, cfg)
        self._train_mode = "lora"
        return self

    def get_embedding_info(self) -> FoundationModelSpec:
        """Return the registry spec for this model instance.

        Returns
        -------
        spec : FoundationModelSpec
            The spec describing this model's provenance and signal expectations.
        """
        return self._metadata

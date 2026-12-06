"""Opt-in real-checkpoint validation for foundation-model registry entries."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .._specs import SignalMetadata
from ..registry import get_foundation_model_spec
from .estimators import FoundationClassifier
from .extraction import FoundationEmbeddingExtractor

DEFAULT_CHANNELS = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
]


REAL_MODEL_KEYS = (
    "cbramod",
    "labram",
    "reve",
    "luna",
    "biot",
    "eegpt",
    "signaljepa",
    "bendr",
    "steegformer_large",
    "steegformer_largev2",
)


DEGENERATE_SPREAD = 1e-4


def _free_torch_memory() -> None:
    """Reclaim Python and CUDA memory between heavy checkpoint runs."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _evict_ci_hf_cache(repo_id: str | None) -> None:
    """Drop a model's Hugging Face cache entry on CI runners to bound disk use."""
    if not os.environ.get("CI") or not repo_id:
        return
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is None:
        return
    repo_dir = Path(constants.HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"
    shutil.rmtree(repo_dir, ignore_errors=True)
    xet_cache = getattr(constants, "HF_XET_CACHE", None)
    if xet_cache:
        shutil.rmtree(xet_cache, ignore_errors=True)


def _random_walk_windows(n_chans: int, n_times: int, n_windows: int = 8) -> np.ndarray:
    """Return EEG-like windows of about 12 µV with different amplitudes."""
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(n_windows, n_chans, n_times)), axis=-1)
    x -= x.mean(axis=-1, keepdims=True)
    x *= 12.0 / np.median(np.abs(x))
    x *= np.linspace(0.5, 2.0, n_windows)[:, None, None]
    return x.astype(np.float32)


def validate_real_checkpoints(
    model_keys: Sequence[str] = REAL_MODEL_KEYS,
    device: str = "cpu",
    token: str | None = None,
    ch_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Download each checkpoint and embed a few different windows.

    A model whose embeddings barely change between windows is reported as
    ``"degenerate"``: its relative spread (variance across windows over the
    mean squared norm) is below ``DEGENERATE_SPREAD``.

    Parameters
    ----------
    ch_names : sequence of str, optional
        Montage to validate against. Defaults to :data:`DEFAULT_CHANNELS`
        (a representative 19-channel 10-20 set). Pass the study's actual
        channel list to exercise the exact channel adaptation the cohort run
        will use.
    """
    records = []
    channels = list(ch_names) if ch_names else list(DEFAULT_CHANNELS)
    for model_key in model_keys:
        spec = get_foundation_model_spec(model_key)
        n_times = round(spec.pretrained_sfreq * 10)
        backend_kwargs: dict[str, Any] = {}
        if token is not None:
            backend_kwargs["token"] = token
        extractor = None
        try:
            extractor = FoundationEmbeddingExtractor(
                model_key,
                device=device,
                normalize_embeddings=False,
                backend_kwargs=backend_kwargs,
            )
            result = extractor.extract(
                _random_walk_windows(len(channels), n_times),
                signal_metadata=SignalMetadata(
                    sfreq=spec.pretrained_sfreq,
                    ch_names=channels,
                ),
            )
            embeddings = result.window_embeddings
            observed = int(embeddings.shape[1])
            spread = float(
                np.var(embeddings, axis=0).sum()
                / np.mean(np.sum(embeddings**2, axis=1))
            )
            status = "verified"
            if observed != spec.embedding_dim:
                status = "dimension_mismatch"
            elif spread < DEGENERATE_SPREAD:
                status = "degenerate"
            records.append(
                {
                    "model_key": model_key,
                    "status": status,
                    "relative_spread": spread,
                    "expected_embedding_dim": spec.embedding_dim,
                    "observed_embedding_dim": observed,
                    "checkpoint": spec.hub_repo,
                    "checkpoint_revisions": result.metadata["checkpoint_revisions"],
                    "checkpoint_filename": spec.checkpoint_filename,
                    "channel_adaptation": result.metadata["channel_adaptation"],
                }
            )
        except Exception as exc:
            records.append(
                {
                    "model_key": model_key,
                    "status": "failed",
                    "expected_embedding_dim": spec.embedding_dim,
                    "checkpoint": spec.hub_repo,
                    "checkpoint_revision": spec.checkpoint_revision,
                    "checkpoint_filename": spec.checkpoint_filename,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            if extractor is not None and extractor.model is not None:
                if hasattr(extractor.model, "release_memory"):
                    extractor.model.release_memory()
                extractor.model = None
            extractor = None
            _free_torch_memory()
            _evict_ci_hf_cache(spec.hub_repo)
    return records


def validate_real_training(
    model_keys: Sequence[str] = REAL_MODEL_KEYS,
    train_modes: Sequence[str] = ("linear_probe", "full", "lora"),
    device: str = "cpu",
    token: str | None = None,
    max_epochs: int = 1,
    ch_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Run tiny grouped training and checkpoint-reload smoke tests.

    ``ch_names`` defaults to :data:`DEFAULT_CHANNELS`; pass the study montage
    to train against the exact channel adaptation used in cohort runs.
    """
    channels = list(ch_names) if ch_names else list(DEFAULT_CHANNELS)
    records: list[dict[str, Any]] = []
    for model_key in model_keys:
        spec = get_foundation_model_spec(model_key)
        n_times = round(spec.pretrained_sfreq * 10)
        rng = np.random.default_rng(42)
        X = rng.normal(size=(8, len(channels), n_times)).astype(np.float32)
        y = np.repeat([0, 1], 4)
        groups = np.asarray([f"group-{index}" for index in range(4) for _ in range(2)])
        backend_kwargs: dict[str, Any] = {}
        if token is not None:
            backend_kwargs["token"] = token
        for train_mode in train_modes:
            registry_mode = "frozen" if train_mode == "linear_probe" else train_mode
            if registry_mode not in spec.supported_train_modes:
                records.append(
                    {
                        "model_key": model_key,
                        "train_mode": train_mode,
                        "status": "unsupported",
                    }
                )
                continue
            classifier = None
            try:
                with tempfile.TemporaryDirectory(
                    prefix=f"coco-{model_key}-{train_mode}-"
                ) as checkpoint_dir:
                    classifier = FoundationClassifier(
                        model_key,
                        train_mode=train_mode,
                        device=device,
                        sfreq=spec.pretrained_sfreq,
                        ch_names=channels,
                        trainer={
                            "max_epochs": max_epochs,
                            "batch_size": 2,
                            "validation_fraction": 0.25,
                        },
                        lora={"target_modules": "all-linear"},
                        backend_kwargs=backend_kwargs,
                        checkpoints={"output_dir": checkpoint_dir},
                    ).fit(X, y, groups=groups)
                    probabilities = classifier.predict_proba(X[:2])
                    checkpoint_path = classifier.checkpoint_path_
                    if checkpoint_path is None or not checkpoint_path.exists():
                        raise RuntimeError("Training did not produce a checkpoint.")
                    classifier.restore_checkpoint()
                    components = classifier._checkpoint_components()
                    trainable = sum(
                        parameter.numel()
                        for component in components.values()
                        for parameter in component.parameters()
                        if parameter.requires_grad
                    )
                    records.append(
                        {
                            "model_key": model_key,
                            "train_mode": train_mode,
                            "status": "verified",
                            "checkpoint_reload": True,
                            "probability_shape": list(probabilities.shape),
                            "trainable_parameters": int(trainable),
                            "training_history_rows": len(
                                classifier.get_training_history()
                            ),
                        }
                    )
            except Exception as exc:
                records.append(
                    {
                        "model_key": model_key,
                        "train_mode": train_mode,
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
            finally:
                if classifier is not None:
                    classifier.release_memory()
                    classifier = None
                _free_torch_memory()
        _evict_ci_hf_cache(spec.hub_repo)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["cbramod", "labram", "reve", "luna"],
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--token", default=None)
    parser.add_argument(
        "--channels",
        nargs="+",
        default=None,
        help="Montage to validate against (default: representative 19-ch 10-20). "
        "Pass the study's real channel list to exercise the exact adaptation.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--training",
        action="store_true",
        help="Run grouped training/checkpoint smoke tests instead of extraction.",
    )
    parser.add_argument(
        "--train-modes",
        nargs="+",
        default=["linear_probe", "full", "lora"],
    )
    args = parser.parse_args()
    records = (
        validate_real_training(
            args.models,
            args.train_modes,
            device=args.device,
            token=args.token,
            ch_names=args.channels,
        )
        if args.training
        else validate_real_checkpoints(
            args.models,
            device=args.device,
            token=args.token,
            ch_names=args.channels,
        )
    )
    payload = json.dumps(records, indent=2, default=str)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)
    if any(record["status"] not in {"verified", "unsupported"} for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

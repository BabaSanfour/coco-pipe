"""Public-contract tests for montage adaptation in biot, bendr, and eegpt."""

import os

import numpy as np
import pytest

from coco_pipe.decoding._specs import SignalMetadata
from coco_pipe.decoding.foundation_models import (
    FoundationEmbeddingExtractor,
    check_capability,
)
from coco_pipe.decoding.foundation_models.validation import DEFAULT_CHANNELS

pytest.importorskip("braindecode")
torch = pytest.importorskip("torch")


def test_biot_bipolar_derivation_and_missing_channel_policy(offline):
    missing = [ch for ch in DEFAULT_CHANNELS if ch != "F7"]
    assert (
        check_capability("biot", "frozen", 200.0, DEFAULT_CHANNELS).status
        == "available"
    )
    assert (
        check_capability("biot", "frozen", 200.0, missing).status
        == "incompatible_channels"
    )
    assert (
        check_capability(
            "biot",
            "frozen",
            200.0,
            missing,
            backend_kwargs={"fill_missing_channels": True},
        ).status
        == "available"
    )

    X = (
        np.random.default_rng(0)
        .normal(scale=20.0, size=(2, len(missing), 400))
        .astype(np.float32)
    )
    extractor = FoundationEmbeddingExtractor(
        "biot", device="cpu", backend_kwargs={"fill_missing_channels": True}
    )
    result = extractor.extract(
        X, signal_metadata=SignalMetadata(sfreq=200.0, ch_names=missing)
    )
    assert result.window_embeddings.shape == (2, 256)
    assert np.isfinite(result.window_embeddings).all()
    adapt = result.metadata["channel_adaptation"]
    assert len(adapt["target_channels"]) == 16
    assert set(adapt["interpolated_channels"]) == {"FP1-F7", "F7-T7"}


def test_bendr_reorder_dn3_scale_and_missing_channel_policy(offline):
    missing = [ch for ch in DEFAULT_CHANNELS if ch != "Cz"]
    assert (
        check_capability("bendr", "frozen", 256.0, DEFAULT_CHANNELS).status
        == "available"
    )
    assert (
        check_capability("bendr", "frozen", 256.0, missing).status
        == "incompatible_channels"
    )
    assert (
        check_capability(
            "bendr",
            "frozen",
            256.0,
            missing,
            backend_kwargs={"fill_missing_channels": True},
        ).status
        == "available"
    )

    X = (
        np.random.default_rng(1)
        .normal(scale=30.0, size=(2, 19, 512))
        .astype(np.float32)
    )
    X[1] = 7.0  # constant window: must stay finite with zero EEG and SCALE=-1
    seen = []
    extractor = FoundationEmbeddingExtractor(
        "bendr", device="cpu", normalize_embeddings=False
    )
    # Build once, spy on encoder input, then embed.
    result = extractor.extract(
        X, signal_metadata=SignalMetadata(sfreq=256.0, ch_names=DEFAULT_CHANNELS)
    )
    extractor.model._model.encoder.register_forward_pre_hook(
        lambda _module, args: seen.append(args[0].detach().numpy())
    )
    extractor.extract(
        X, signal_metadata=SignalMetadata(sfreq=256.0, ch_names=DEFAULT_CHANNELS)
    )
    assert result.window_embeddings.shape == (2, 512)
    assert np.isfinite(result.window_embeddings).all()
    fed = seen[-1]
    assert fed.shape == (2, 20, 512)
    assert fed[0, :19].min() >= -1.0 - 1e-6 and fed[0, :19].max() <= 1.0 + 1e-6
    np.testing.assert_array_equal(fed[1, :19], np.zeros((19, 512), dtype=np.float32))
    np.testing.assert_allclose(fed[1, 19], -1.0, atol=1e-6)
    assert result.metadata["channel_adaptation"]["target_channels"][-1] == "SCALE"


def test_eegpt_drops_non_vocab_channels_and_refuses_disjoint_montage(offline):
    assert (
        check_capability("eegpt", "frozen", 256.0, ["EMG1", "ECG", "EOG"]).status
        == "incompatible_channels"
    )
    extra_names = [*DEFAULT_CHANNELS, "EMG1", "ECG"]
    assert check_capability("eegpt", "frozen", 256.0, extra_names).status == "available"

    X_base = (
        np.random.default_rng(2)
        .normal(scale=20.0, size=(2, 19, 512))
        .astype(np.float32)
    )
    X_extra = np.concatenate(
        [X_base, np.full((2, 2, 512), 500.0, dtype=np.float32)], axis=1
    )
    base_res = FoundationEmbeddingExtractor(
        "eegpt", device="cpu", pretrained=False, seed=0, normalize_embeddings=False
    ).extract(
        X_base, signal_metadata=SignalMetadata(sfreq=256.0, ch_names=DEFAULT_CHANNELS)
    )
    extra_res = FoundationEmbeddingExtractor(
        "eegpt", device="cpu", pretrained=False, seed=0, normalize_embeddings=False
    ).extract(
        X_extra, signal_metadata=SignalMetadata(sfreq=256.0, ch_names=extra_names)
    )
    # Dropped non-vocab channels must not affect average referencing or embeddings.
    np.testing.assert_allclose(
        extra_res.window_embeddings, base_res.window_embeddings, rtol=1e-5, atol=1e-5
    )
    assert set(extra_res.metadata["channel_adaptation"]["dropped_channels"]) == {
        "EMG1",
        "ECG",
    }


network = pytest.mark.skipif(
    os.environ.get("COCO_PIPE_FM_NETWORK_TESTS") != "1",
    reason="set COCO_PIPE_FM_NETWORK_TESTS=1 to download checkpoints",
)


@network
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "model_key,n_times,feat_dim",
    [("biot", 2000, 256), ("bendr", 768, 512), ("eegpt", 1000, 2048)],
)
def test_real_checkpoint_loads_and_forwards(model_key, n_times, feat_dim):
    X = (
        np.random.default_rng(0)
        .normal(scale=20.0, size=(2, 19, n_times))
        .astype(np.float32)
    )
    meta = SignalMetadata(sfreq=200.0, ch_names=DEFAULT_CHANNELS)
    result = FoundationEmbeddingExtractor(model_key).extract(X, signal_metadata=meta)
    assert result.window_embeddings.shape == (2, feat_dim)

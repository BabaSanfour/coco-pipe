import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

pytest.importorskip("torchmil")

from coco_pipe.decoding import (
    ABMILClassifierConfig,
    ClassicalModelConfig,
    CVConfig,
    Experiment,
    ExperimentConfig,
    ReducerConfig,
    TuningConfig,
)
from coco_pipe.decoding.mil import ABMILClassifier
from coco_pipe.io import DataContainer


def _make_bag_data(n_bags: int = 36, seed: int = 0):
    """Bags of 3-6 instances; in positive bags the first two carry the signal."""
    rng = np.random.default_rng(seed)
    X_parts, y_parts, g_parts, info_parts = [], [], [], []
    for i in range(n_bags):
        label = i % 2
        n_inst = int(rng.integers(3, 7))
        emb = rng.normal(size=(n_inst, 6)).astype(np.float32)
        informative = np.zeros(n_inst, dtype=bool)
        if label == 1:
            emb[:2, 0] += 3.5
            emb[:2, 1] -= 2.5
            informative[:2] = True
        cond = (np.arange(n_inst) % 2).astype(np.float32)[:, None]
        X_parts.append(np.hstack([emb, cond]))
        y_parts.append(np.full(n_inst, label, dtype=int))
        g_parts.append(np.full(n_inst, f"bag_{i:02d}", dtype=object))
        info_parts.append(informative)
    return (
        np.vstack(X_parts),
        np.concatenate(y_parts),
        np.concatenate(g_parts),
        np.concatenate(info_parts),
    )


def test_abmil_scores_bags_and_attends_to_informative_instances():
    X, y, groups, informative = _make_bag_data(n_bags=60, seed=0)
    container = DataContainer(
        X=X,
        dims=("obs", "feature"),
        coords={
            "feature": np.array([f"f{j}" for j in range(7)], dtype=object),
            "feature_block": np.array(["emb"] * 6 + ["cond"], dtype=object),
        },
        ids=np.arange(len(y)),
    )
    cfg = ExperimentConfig(
        models={
            "mil": ABMILClassifierConfig(
                att_dim=16,
                hidden_dim=16,
                max_epochs=60,
                patience=15,
                batch_size=16,
                lr=5e-3,
                random_state=0,
            )
        },
        cv=CVConfig(strategy="stratified_group_kfold", n_splits=3),
        use_scaler=True,
        reducer=ReducerConfig(enabled=True, n_components={"emb": 4, "cond": None}),
        metrics=["accuracy", "roc_auc"],
        n_jobs=1,
        verbose=False,
    )
    res = Experiment(cfg).run(container, y, groups=groups)
    preds = res.get_predictions()
    bags = preds.groupby("Group").agg(
        y_true=("y_true", "first"),
        y_proba_1=("y_proba_1", "first"),
        n_unique=("y_proba_1", "nunique"),
    )
    assert (bags["n_unique"] == 1).all()  # one score per bag
    assert roc_auc_score(bags["y_true"], bags["y_proba_1"]) > 0.85

    # Attention sums to 1 per bag and, in positive bags, favours the
    # informative instances over the others
    raw = res.raw["mil"]
    on_signal, off_signal = [], []
    for test_idx, meta in zip(raw["indices"], raw["metadata"], strict=True):
        att = meta["artifacts"]["attention"]
        sums = pd.Series(att).groupby(groups[test_idx]).sum()
        np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-5)
        positive = y[test_idx] == 1
        on_signal.append(att[positive & informative[test_idx]])
        off_signal.append(att[positive & ~informative[test_idx]])
    assert np.concatenate(on_signal).mean() > 2 * np.concatenate(off_signal).mean()


def test_abmil_is_reproducible_and_resolves_by_alias():
    X, y, groups, _ = _make_bag_data(n_bags=20, seed=1)
    params = {
        "att_dim": 8,
        "hidden_dim": None,
        "gated": False,
        "max_instances": 3,
        "max_epochs": 10,
        "val_fraction": 0.0,
        "n_restarts": 2,
        "random_state": 7,
    }
    p_a = ABMILClassifier(**params).fit(X, y, groups=groups).predict_proba(X, groups)
    p_b = ABMILClassifier(**params).fit(X, y, groups=groups).predict_proba(X, groups)
    np.testing.assert_allclose(p_a, p_b)

    cfg = ExperimentConfig(
        models={
            "mil": ClassicalModelConfig(
                estimator="abmil",
                params={"att_dim": 8, "hidden_dim": 8, "max_epochs": 5},
            )
        },
        cv=CVConfig(strategy="stratified_group_kfold", n_splits=2),
        use_scaler=False,
        metrics=["accuracy"],
        n_jobs=1,
        verbose=False,
    )
    res = Experiment(cfg.model_copy(update={"return_estimator": True})).run(
        X, y, groups=groups
    )
    # each fold's model gives its own test bags their out-of-fold probabilities
    for fold, rows in res.get_predictions().groupby("Fold"):
        idx = rows["SampleIndex"].to_numpy()
        own = res.predict(X[idx], groups=groups[idx], aggregate=None)
        np.testing.assert_allclose(own[int(fold)][:, 1], rows["y_proba_1"], atol=1e-6)
    with pytest.raises(ValueError, match="pass groups="):
        res.predict(X)
    # its scorer would call predict without the bags: tuning it is refused
    tuned = cfg.model_copy(
        update={
            "grids": {"mil": {"att_dim": [8, 16]}},
            "tuning": TuningConfig(enabled=True, scoring="roc_auc"),
        }
    )
    error = Experiment(tuned).run(X, y, groups=groups).raw["mil"]["error"]
    assert "tuning it is not supported" in error


def test_abmil_rejects_invalid_bags():
    X, y, groups, _ = _make_bag_data(n_bags=8, seed=2)
    clf = ABMILClassifier(att_dim=8, hidden_dim=8, max_epochs=3, val_fraction=0.0)

    with pytest.raises(ValueError, match="requires bag identifiers"):
        clf.fit(X, y)
    with pytest.raises(ValueError, match="Expected 2D"):
        clf.fit(X[:, :, None], y, groups=groups)
    with pytest.raises(ValueError, match="groups length"):
        clf.fit(X, y, groups=groups[:-1])
    with pytest.raises(ValueError, match="binary targets"):
        clf.fit(X, np.zeros_like(y), groups=groups)
    mixed = y.copy()
    mixed[0] = 1 - mixed[0]
    with pytest.raises(ValueError, match="constant within each bag"):
        clf.fit(X, mixed, groups=groups)

    clf.fit(X, y, groups=groups)
    with pytest.raises(ValueError, match="requires bag identifiers"):
        clf.predict_proba(X)
    with pytest.raises(ValueError, match="features"):
        clf.predict_proba(X[:, :-1], groups=groups)


def test_abmil_unpickles_under_strict_legacy_torch_load(tmp_path, monkeypatch):
    """Saved ABMILClassifier loads when torch.load rejects legacy weights_only."""
    import pickle
    import zipfile

    import joblib
    import torch

    X, y, groups, _ = _make_bag_data(n_bags=12, seed=3)
    clf = ABMILClassifier(
        att_dim=8, hidden_dim=8, max_epochs=2, val_fraction=0.0, random_state=0
    ).fit(X, y, groups=groups)
    assert clf.nets_[0].torch_load_kwargs == {"weights_only": False}

    path = tmp_path / "abmil.joblib"
    joblib.dump(clf, path)

    orig_load = torch.load

    def _strict_torch_load(f, *args, **kwargs):
        if kwargs.get("weights_only", True) and hasattr(f, "seek"):
            pos = f.tell()
            is_zip = zipfile.is_zipfile(f)
            f.seek(pos)
            if not is_zip:
                raise pickle.UnpicklingError(
                    "Cannot use weights_only=True with a non-zipfile checkpoint"
                )
        return orig_load(f, *args, **kwargs)

    monkeypatch.setattr(torch, "load", _strict_torch_load)
    loaded = joblib.load(path)
    np.testing.assert_allclose(
        loaded.predict_proba(X, groups=groups), clf.predict_proba(X, groups=groups)
    )

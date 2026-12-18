"""
Multiple-Instance Learning Estimators
=====================================

A scikit-learn classifier for bags of instances (e.g. the windows of one
recording or subject): attention pooling from ``torchmil``, trained with
``skorch``. Bags are given by the ``groups`` metadata parameter.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from skorch import NeuralNetBinaryClassifier
from skorch.callbacks import EarlyStopping
from skorch.dataset import ValidSplit
from torch.utils.data import default_collate
from torchmil.models import ABMIL

__all__ = ["ABMILClassifier"]


def _bag_rows(groups: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Bag IDs in order of first appearance and the rows of each bag."""
    codes, bag_ids = pd.factorize(groups)
    order = np.argsort(codes, kind="stable")
    return np.asarray(bag_ids), np.split(order, np.cumsum(np.bincount(codes))[:-1])


def _padded(X: np.ndarray, rows: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Bags zero-padded to the longest one, with a mask of their instances."""
    length = max(len(r) for r in rows)
    x = np.zeros((len(rows), length, X.shape[1]), dtype=np.float32)
    mask = np.zeros((len(rows), length), dtype=bool)
    for i, r in enumerate(rows):
        x[i, : len(r)] = X[r]
        mask[i, : len(r)] = True
    return {"x": x, "mask": mask}


class _SubsampleCollate:
    """Batch bags, trimmed to the batch's longest bag.

    With ``max_instances``, each bag keeps that many of its instances, drawn
    at random (all of them when it has fewer).
    """

    def __init__(self, max_instances: int | None, seed: int) -> None:
        self.max_instances = max_instances
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, batch: list) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        Xb, yb = default_collate(batch)
        x, mask = Xb["x"], Xb["mask"]
        length = int(mask.sum(dim=1).max())
        if self.max_instances is None or length <= self.max_instances:
            return {"x": x[:, :length], "mask": mask[:, :length]}, yb
        # random keys with padding sorted last: the first keys are random instances
        keys = torch.rand(mask.shape, generator=self.generator).masked_fill(~mask, 2.0)
        idx = keys.argsort(dim=1)[:, : self.max_instances]
        x = x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))
        return {"x": x, "mask": mask.gather(1, idx)}, yb


class _ABMILModule(torch.nn.Module):
    """:class:`torchmil.models.ABMIL` after an optional instance projection."""

    def __init__(
        self,
        n_features: int,
        att_dim: int,
        att_act: str,
        gated: bool,
        hidden_dim: int | None,
        dropout: float,
    ) -> None:
        super().__init__()
        feat_ext = (
            torch.nn.Sequential(
                torch.nn.Linear(n_features, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
            )
            if hidden_dim is not None
            else torch.nn.Identity()
        )
        self.abmil = ABMIL(
            in_shape=(n_features,),
            att_dim=att_dim,
            att_act=att_act,
            gated=gated,
            feat_ext=feat_ext,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_att: bool = False):
        return self.abmil(x, mask=mask, return_att=return_att)


class ABMILClassifier(ClassifierMixin, BaseEstimator):
    """Attention-based multiple-instance learning (ABMIL) binary classifier.

    Each bag (the instances sharing a ``groups`` value) gets one score: its
    instances are projected, weighted by (gated) attention [1]_ and pooled. The
    network is :class:`torchmil.models.ABMIL`, trained with skorch on AdamW and a
    class-weighted logistic loss. Instances are 2D rows; scaling or PCA runs
    upstream, e.g. in :class:`~coco_pipe.decoding.Experiment`'s fold-local
    pipeline.

    Parameters
    ----------
    att_dim : int, default=64
        Hidden dimension of the attention network.
    att_act : {"tanh", "relu", "gelu"}, default="tanh"
        Activation inside the attention network.
    gated : bool, default=True
        Use gated attention (``tanh * sigmoid``) [1]_.
    hidden_dim : int or None, default=64
        Width of the instance projection (``Linear -> ReLU -> Dropout``);
        ``None`` uses the instances as they are.
    dropout : float, default=0.25
        Dropout of the instance projection.
    max_instances : int or None, default=None
        Instances drawn at random from each bag per training batch, to bound
        memory and vary the instances seen; ``None`` keeps all. Validation and
        prediction use every instance.
    max_epochs : int, default=200
        Maximum training epochs.
    patience : int, default=20
        Epochs without a lower validation loss before training stops; the best
        epoch's weights are kept.
    batch_size : int, default=32
        Bags per optimizer step.
    lr : float, default=1e-3
        AdamW learning rate.
    weight_decay : float, default=1e-2
        AdamW weight decay.
    val_fraction : float, default=0.2
        Fraction of training bags held out (stratified) for early stopping.
        ``0.0``, or too few bags of a class, trains for ``max_epochs``.
    n_restarts : int, default=1
        Networks trained from different seeds whose probabilities are averaged
        (an addition to [1]_ that lowers seed variance on small samples).
    device : {"cpu", "cuda", "auto"}, default="cpu"
        Torch device; ``"auto"`` uses CUDA when available.
    random_state : int or None, default=0
        Seed of restart 0; restart ``r`` uses ``random_state + r``.

    Attributes
    ----------
    nets_ : list of skorch.NeuralNetBinaryClassifier
        The fitted networks, one per restart.
    classes_ : ndarray of shape (2,)
        Class labels; ``classes_[1]`` is the positive class.
    last_attention_ : ndarray of shape (n_instances,) or None
        Attention weights of the last :meth:`predict_proba` call (summing to 1
        within each bag, averaged over restarts).

    Notes
    -----
    All bags are zero-padded to the longest one in memory, so one very long
    bag costs memory for every bag.

    References
    ----------
    .. [1] Ilse, M., Tomczak, J. M., & Welling, M. (2018). Attention-based deep
       multiple instance learning. ICML.
    """

    def __init__(
        self,
        att_dim: int = 64,
        att_act: str = "tanh",
        gated: bool = True,
        hidden_dim: int | None = 64,
        dropout: float = 0.25,
        max_instances: int | None = None,
        max_epochs: int = 200,
        patience: int = 20,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        val_fraction: float = 0.2,
        n_restarts: int = 1,
        device: str = "cpu",
        random_state: int | None = 0,
    ) -> None:
        self.att_dim = att_dim
        self.att_act = att_act
        self.gated = gated
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.max_instances = max_instances
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.n_restarts = n_restarts
        self.device = device
        self.random_state = random_state

    def get_metadata_routing(self):
        """Request bag IDs (``groups``) on fit, predict and predict_proba."""
        requests = super().get_metadata_routing()
        requests.fit.add_auto_request("groups")
        requests.predict.add_auto_request("groups")
        requests.predict_proba.add_auto_request("groups")
        return requests

    @staticmethod
    def _check_bags(X: Any, groups: Any) -> tuple[np.ndarray, np.ndarray]:
        if groups is None:
            raise ValueError("ABMILClassifier requires bag identifiers via groups=.")
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D instance features, got shape {X_arr.shape}.")
        group_arr = np.asarray(groups)
        if len(group_arr) != len(X_arr):
            raise ValueError(
                f"groups length ({len(group_arr)}) must match X ({len(X_arr)})."
            )
        return X_arr, group_arr

    def fit(self, X: Any, y: Any, groups: Any = None) -> ABMILClassifier:
        """Fit ``n_restarts`` networks on the bags given by *groups*.

        Parameters
        ----------
        X : array-like of shape (n_instances, n_features)
            Instance features.
        y : array-like of shape (n_instances,)
            Binary labels, constant within each bag.
        groups : array-like of shape (n_instances,)
            Bag ID of each instance.

        Returns
        -------
        self : ABMILClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If *groups* is missing or misaligned, *X* is not 2D, *y* is not
            binary, or a bag holds two labels.
        """
        X_arr, group_arr = self._check_bags(X, groups)
        y_arr = np.asarray(y)
        classes = np.unique(y_arr)
        if len(classes) != 2:
            raise ValueError(
                "ABMILClassifier requires binary targets; "
                f"got classes {classes.tolist()}."
            )
        _, rows = _bag_rows(group_arr)
        bag_labels = [np.unique(y_arr[r]) for r in rows]
        if any(len(labels) > 1 for labels in bag_labels):
            raise ValueError("Target labels must be constant within each bag (group).")
        y_bag = np.array([lab[0] == classes[1] for lab in bag_labels], np.float32)
        bags = _padded(X_arr, rows)

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        pos_share = float(y_bag.mean())
        n_val = round(len(y_bag) * self.val_fraction)
        use_val = (
            n_val >= 2
            and len(y_bag) - n_val >= 2
            and min(y_bag.sum(), len(y_bag) - y_bag.sum()) >= 2
        )
        base_seed = 0 if self.random_state is None else int(self.random_state)

        self.nets_ = []
        for restart in range(self.n_restarts):
            seed = base_seed + restart
            torch.manual_seed(seed)
            net = NeuralNetBinaryClassifier(
                _ABMILModule,
                module__n_features=X_arr.shape[1],
                module__att_dim=self.att_dim,
                module__att_act=self.att_act,
                module__gated=self.gated,
                module__hidden_dim=self.hidden_dim,
                module__dropout=self.dropout,
                criterion=torch.nn.BCEWithLogitsLoss,
                criterion__pos_weight=torch.tensor((1.0 - pos_share) / pos_share),
                optimizer=torch.optim.AdamW,
                optimizer__weight_decay=self.weight_decay,
                lr=self.lr,
                batch_size=self.batch_size,
                max_epochs=self.max_epochs,
                train_split=(
                    ValidSplit(self.val_fraction, stratified=True, random_state=seed)
                    if use_val
                    else None
                ),
                callbacks=(
                    [EarlyStopping(patience=self.patience, load_best=True)]
                    if use_val
                    else None
                ),
                iterator_train__shuffle=True,
                iterator_train__collate_fn=_SubsampleCollate(self.max_instances, seed),
                device=device,
                verbose=0,
                # PyTorch >= 2.16 rejects weights_only=True on legacy non-zipfile
                # tensor storage blobs emitted by pickle.dump in skorch's __getstate__.
                torch_load_kwargs={"weights_only": False},
            )
            self.nets_.append(net.fit(bags, y_bag))

        self.classes_ = classes
        self.n_features_in_ = X_arr.shape[1]
        self.last_attention_ = None
        return self

    def predict_proba(self, X: Any, groups: Any = None) -> np.ndarray:
        """Probabilities of each instance's bag, one row per instance.

        Also stores each instance's attention weight in :attr:`last_attention_`.

        Parameters
        ----------
        X : array-like of shape (n_instances, n_features)
            Instance features.
        groups : array-like of shape (n_instances,)
            Bag ID of each instance.

        Returns
        -------
        proba : ndarray of shape (n_instances, 2)
            Class probabilities, averaged over restarts.
        """
        check_is_fitted(self, "nets_")
        X_arr, group_arr = self._check_bags(X, groups)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_arr.shape[1]} features; the model was fit on "
                f"{self.n_features_in_}."
            )
        _, rows = _bag_rows(group_arr)
        bags = _padded(X_arr, rows)

        bag_proba = np.zeros(len(rows))
        attention = np.zeros(bags["mask"].shape)
        for net in self.nets_:
            module = net.module_.eval()
            with torch.no_grad():
                for start in range(0, len(rows), self.batch_size):
                    part = slice(start, start + self.batch_size)
                    x = torch.from_numpy(bags["x"][part]).to(net.device)
                    mask = torch.from_numpy(bags["mask"][part]).to(net.device)
                    logits, raw = module(x, mask, return_att=True)
                    weights = torch.softmax(raw.masked_fill(~mask, -torch.inf), dim=1)
                    bag_proba[part] += torch.sigmoid(logits).cpu().numpy()
                    attention[part] += weights.cpu().numpy()
        bag_proba /= len(self.nets_)
        attention /= len(self.nets_)

        p1 = np.empty(len(X_arr))
        self.last_attention_ = np.empty(len(X_arr))
        for i, r in enumerate(rows):
            p1[r] = bag_proba[i]
            self.last_attention_[r] = attention[i, : len(r)]
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: Any, groups: Any = None) -> np.ndarray:
        """Label of each instance's bag (probability of ``classes_[1]`` >= 0.5)."""
        proba = self.predict_proba(X, groups=groups)
        return self.classes_[(proba[:, 1] >= 0.5).astype(int)]

    def get_artifact_metadata(self) -> dict[str, Any]:
        """Attention weights of the last prediction, per instance."""
        return {"attention": self.last_attention_}

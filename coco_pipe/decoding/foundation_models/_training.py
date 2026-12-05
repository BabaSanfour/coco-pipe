"""Pieces of the fine-tuning loop: loss, learning-rate schedule, accumulation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from skorch import NeuralNetClassifier, NeuralNetRegressor
from skorch.utils import TeeGenerator

from ._base import PrecisionMode, precision_context, validate_precision


class FocalLoss(torch.nn.Module):
    """Cross-entropy that down-weights the samples a model already gets right.

    The loss of a sample is ``(1 - p_t) ** gamma`` times its cross-entropy,
    where ``p_t`` is the probability given to its true class [1]_.

    Parameters
    ----------
    gamma : float, default=2.0
        Focusing strength. With ``gamma=0`` this is plain cross-entropy.
    weight : torch.Tensor, optional
        One weight per class, applied as in :class:`torch.nn.CrossEntropyLoss`.

    References
    ----------
    .. [1] Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).
       Focal loss for dense object detection. ICCV.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer("weight", weight)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(input, dim=-1)
        log_p_true = log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        loss = -((1 - log_p_true.exp()) ** self.gamma) * log_p_true
        if self.reduction == "none":
            return loss if self.weight is None else self.weight[target] * loss
        if self.weight is None:
            return loss.mean()
        weight = self.weight[target]
        return (weight * loss).sum() / weight.sum()


# torch's dropout modules, whose probability is ``p``
DROPOUT_MODULES = (
    torch.nn.Dropout,
    torch.nn.Dropout1d,
    torch.nn.Dropout2d,
    torch.nn.Dropout3d,
    torch.nn.AlphaDropout,
    torch.nn.FeatureAlphaDropout,
)


def warmup_cosine(
    epoch: int, *, warmup_epochs: int, max_epochs: int, floor: float = 0.01
) -> float:
    """Return the learning-rate factor of an epoch (the first one is 0).

    The factor rises linearly to 1 over ``warmup_epochs``, then follows a
    cosine down to ``floor`` at ``max_epochs``.
    """
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


class _AccumulateGradients:
    """Step the optimizer once every ``accumulate_grad_batches`` batches.

    The step uses the mean gradient of those batches, as one batch that many
    times larger would. Batches left over when training ends are not applied.
    """

    def __init__(self, *args, accumulate_grad_batches: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.accumulate_grad_batches = accumulate_grad_batches

    def initialize(self):
        self.batches_seen_ = 0
        return super().initialize()

    def train_step(self, batch, **fit_params):
        step = self.train_step_single(batch, **fit_params)
        self.batches_seen_ += 1
        if self.batches_seen_ % self.accumulate_grad_batches == 0:
            for _, parameter in self.get_all_learnable_params():
                if parameter.grad is not None:
                    parameter.grad /= self.accumulate_grad_batches
            self.notify(
                "on_grad_computed",
                named_parameters=TeeGenerator(self.get_all_learnable_params()),
                batch=batch,
                training=True,
            )
            self.optimizer_.step()
            self._zero_grad_optimizer()
        return step


class _SampleWeightedLoss:
    """Weight each sample's loss when the input is ``{"X": ..., "sample_weight":
    ...}``, with a criterion that does not reduce (``reduction="none"``).

    The batch loss is the mean of the weighted losses (skorch's FAQ), with
    weights that average 1 over the training set: its expectation over batches
    is the weighted mean over the training set. Dividing by each batch's weight
    sum instead would shift weight from batches of light samples to batches of
    heavy ones.
    """

    def get_loss(self, y_pred, y_true, X=None, training=False):
        loss = super().get_loss(y_pred, y_true, X=X, training=training)
        if not (isinstance(X, dict) and "sample_weight" in X):
            return loss
        weight = torch.as_tensor(X["sample_weight"], device=loss.device)
        loss = loss.reshape(len(weight), -1).mean(dim=1)
        return (weight * loss).mean()


class _MixedPrecision:
    """Scope CUDA TF32 flags and bfloat16 autocast; losses and optimizer stay fp32."""

    precision: PrecisionMode = "fp32"

    def __init__(self, *args, precision: PrecisionMode = "fp32", **kwargs):
        validated = validate_precision(precision)
        super().__init__(*args, **kwargs)
        self.precision = validated

    def infer(self, x, **fit_params):
        with precision_context(self.device, self.precision):
            y_pred = super().infer(x, **fit_params)
        if isinstance(y_pred, torch.Tensor) and y_pred.is_floating_point():
            return y_pred.float()
        if isinstance(y_pred, tuple):
            return tuple(
                part.float()
                if isinstance(part, torch.Tensor) and part.is_floating_point()
                else part
                for part in y_pred
            )
        return y_pred

    def train_step_single(self, batch, **fit_params):
        mode = validate_precision(self.precision)
        # Keep CUDA TF32 flags consistent across forward and backward passes
        # while scoping bfloat16 autocast strictly to infer() (losses,
        # backward, and optimizer steps stay outside autocast).
        tf32_mode = "fp32" if mode == "fp32" else "tf32"
        with precision_context(self.device, tf32_mode):
            return super().train_step_single(batch, **fit_params)


class Classifier(_MixedPrecision, _SampleWeightedLoss, NeuralNetClassifier):
    """A skorch classifier that takes sample weights."""


class Regressor(_MixedPrecision, _SampleWeightedLoss, NeuralNetRegressor):
    """A skorch regressor that takes sample weights."""


class AccumulatingClassifier(_AccumulateGradients, Classifier):
    """A skorch classifier with gradient accumulation."""


class AccumulatingRegressor(_AccumulateGradients, Regressor):
    """A skorch regressor with gradient accumulation."""

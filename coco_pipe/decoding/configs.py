"""
Decoding Configurations
=======================

Comprehensive Pydantic models for strict validation of Decoding/ML experiments.
These models ensure that all parameters are scientifically sound before
any computation begins.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ._constants import MetricTask
from .foundation_models._base import PrecisionMode, validate_precision

# --- Base Schemas ---


class BaseEstimatorConfig(BaseModel):
    """Base configuration for any estimator."""

    model_config = ConfigDict(extra="forbid")


class ClassicalEstimatorConfig(BaseEstimatorConfig):
    """Base for scikit-learn compatible classical estimators."""

    kind: Literal["classical"] = "classical"


# --- Mixins ---


class LinearMixin(BaseModel):
    """Common parameters for linear models."""

    fit_intercept: bool = True
    copy_X: bool = True
    n_jobs: int | None = None


class RegularizedLinearMixin(BaseModel):
    """Parameters for regularized linear models."""

    fit_intercept: bool = True
    copy_X: bool = True
    tol: float = 1e-3
    max_iter: int | None = None
    positive: bool = False
    random_state: int | None = Field(42, description="Random seed for reproducibility.")


class TreeMixin(BaseModel):
    """Common parameters for Tree-based models."""

    n_estimators: int = Field(100, ge=1)
    max_depth: int | None = None
    min_samples_split: int | float = 2
    min_samples_leaf: int | float = 1
    min_weight_fraction_leaf: float = 0.0
    max_features: str | int | float | None = "sqrt"
    max_leaf_nodes: int | None = None
    min_impurity_decrease: float = 0.0
    ccp_alpha: float = 0.0
    n_jobs: int | None = None
    random_state: int | None = Field(42, description="Random seed for reproducibility.")
    verbose: int = 0
    warm_start: bool = False


class SupportVectorMixin(BaseModel):
    """Common parameters for Support Vector Machines."""

    C: float = Field(1.0, gt=0.0)
    kernel: Literal["linear", "poly", "rbf", "sigmoid", "precomputed"] = "rbf"
    degree: int = 3
    gamma: str | float = "scale"
    coef0: float = 0.0
    tol: float = 1e-3
    verbose: bool = False
    max_iter: int = -1
    shrinking: bool = True
    cache_size: float = 200


class SGDMixin(BaseModel):
    """Stochastic Gradient Descent parameters."""

    loss: str = "hinge"
    penalty: Literal["l2", "l1", "elasticnet"] | None = "l2"
    alpha: float = 0.0001
    l1_ratio: float = 0.15
    fit_intercept: bool = True
    max_iter: int = 1000
    tol: float = 1e-3
    shuffle: bool = True
    verbose: int = 0
    epsilon: float = 0.1
    learning_rate: str = "optimal"
    eta0: float = 0.01
    power_t: float = 0.5
    early_stopping: bool = False


class MLPMixin(BaseModel):
    """Common parameters for Multi-layer Perceptron models."""

    hidden_layer_sizes: tuple = (100,)
    activation: Literal["identity", "logistic", "tanh", "relu"] = "relu"
    solver: Literal["lbfgs", "sgd", "adam"] = "adam"
    alpha: float = 0.0001
    batch_size: int | str = "auto"
    learning_rate: Literal["constant", "invscaling", "adaptive"] = "constant"
    learning_rate_init: float = 0.001
    power_t: float = 0.5
    max_iter: int = 200
    shuffle: bool = True
    tol: float = 1e-4
    verbose: bool = False
    warm_start: bool = False
    momentum: float = 0.9
    nesterovs_momentum: bool = True
    early_stopping: bool = False
    validation_fraction: float = 0.1
    beta_1: float = 0.9
    beta_2: float = 0.999
    epsilon: float = 1e-8
    n_iter_no_change: int = 10
    max_fun: int = 15000
    random_state: int | None = Field(42, description="Random seed for reproducibility.")


class GradientBoostingMixin(BaseModel):
    """Common parameters for Gradient Boosting models."""

    learning_rate: float = 0.1
    n_estimators: int = 100
    subsample: float = 1.0
    criterion: Literal["friedman_mse", "squared_error"] = "friedman_mse"
    min_samples_split: int | float = 2
    min_samples_leaf: int | float = 1
    min_weight_fraction_leaf: float = 0.0
    max_depth: int = 3
    min_impurity_decrease: float = 0.0
    init: str | None = None
    max_features: str | int | float | None = None
    verbose: int = 0
    max_leaf_nodes: int | None = None
    warm_start: bool = False
    validation_fraction: float = 0.1
    n_iter_no_change: int = 5
    tol: float = 1e-4
    ccp_alpha: float = 0.0
    random_state: int | None = Field(42, description="Random seed for reproducibility.")


# --- Classifiers ---


class LogisticRegressionConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.linear_model.LogisticRegression."""

    method: Literal["LogisticRegression"] = "LogisticRegression"
    alpha: float = Field(
        1.0,
        ge=0.0,
        description="Strength of the penalty, 0 for none; the former C is 1/alpha.",
    )
    l1_ratio: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="0 for L2, 1 for L1, between for an elastic net.",
    )
    tol: float = 1e-4
    fit_intercept: bool = True
    class_weight: dict | str | None = None
    solver: Literal[
        "auto",
        "lbfgs",
        "newton-cg",
        "newton-cholesky",
        "newton-cd",
        "newton-cd-gram",
        "sag",
        "saga",
    ] = "auto"
    max_iter: int = 100
    verbose: int = 0
    warm_start: bool = False
    random_state: int | None = Field(42, description="Random seed for reproducibility.")

    @model_validator(mode="before")
    @classmethod
    def _refuse_former_parameters(cls, values: Any) -> Any:
        """Name the scikit-learn 1.10 parameters that replace C and penalty."""
        if isinstance(values, dict) and {"C", "penalty"} & set(values):
            raise ValueError(
                "LogisticRegression takes alpha and l1_ratio since scikit-learn "
                "1.10: alpha=1/C, and l1_ratio=0 for L2, 1 for L1, between for an "
                "elastic net."
            )
        return values


class RandomForestClassifierConfig(ClassicalEstimatorConfig, TreeMixin):
    """Configuration for sklearn.ensemble.RandomForestClassifier."""

    method: Literal["RandomForestClassifier"] = "RandomForestClassifier"
    criterion: Literal["gini", "entropy", "log_loss"] = "gini"
    bootstrap: bool = True
    oob_score: bool = False
    class_weight: str | dict | list | None = None
    max_samples: int | float | None = None


class SVCConfig(ClassicalEstimatorConfig, SupportVectorMixin):
    """Configuration for sklearn.svm.SVC."""

    method: Literal["SVC"] = "SVC"
    probability: bool = True  # Default to True for metrics requiring proba
    class_weight: dict | str | None = None
    decision_function_shape: Literal["ovo", "ovr"] = "ovr"
    break_ties: bool = False
    random_state: int | None = Field(42, description="Random seed for reproducibility.")


class LinearSVCConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.svm.LinearSVC."""

    method: Literal["LinearSVC"] = "LinearSVC"
    penalty: Literal["l1", "l2"] = "l2"
    loss: Literal["hinge", "squared_hinge"] = "squared_hinge"
    dual: bool | Literal["auto"] = "auto"
    tol: float = 1e-4
    C: float = Field(1.0, gt=0.0)
    multi_class: Literal["ovr", "crammer_singer"] = "ovr"
    fit_intercept: bool = True
    intercept_scaling: float = 1.0
    class_weight: dict | str | None = None
    verbose: int = 0
    max_iter: int = 1000
    random_state: int | None = Field(42, description="Random seed for reproducibility.")


class KNeighborsClassifierConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.neighbors.KNeighborsClassifier."""

    method: Literal["KNeighborsClassifier"] = "KNeighborsClassifier"
    n_neighbors: int = Field(5, ge=1)
    weights: Literal["uniform", "distance"] = "uniform"
    algorithm: Literal["auto", "ball_tree", "kd_tree", "brute"] = "auto"
    leaf_size: int = 30
    p: int = 2
    metric: str = "minkowski"
    metric_params: dict | None = None
    n_jobs: int | None = None


class GradientBoostingClassifierConfig(ClassicalEstimatorConfig, GradientBoostingMixin):
    """Configuration for sklearn.ensemble.GradientBoostingClassifier."""

    method: Literal["GradientBoostingClassifier"] = "GradientBoostingClassifier"
    loss: Literal["log_loss", "exponential"] = "log_loss"


class HistGradientBoostingClassifierConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.ensemble.HistGradientBoostingClassifier."""

    method: Literal["HistGradientBoostingClassifier"] = "HistGradientBoostingClassifier"
    learning_rate: float = 0.1
    max_iter: int = 100
    max_leaf_nodes: int = 31
    max_depth: int | None = None
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    max_bins: int = 255
    categorical_features: list[int] | list[str] | list[bool] | None = None
    monotonic_cst: Any | None = None
    interaction_cst: Any | None = None
    warm_start: bool = False
    early_stopping: bool | Literal["auto"] = "auto"
    scoring: str | None = "loss"
    validation_fraction: float = 0.1
    n_iter_no_change: int = 10
    tol: float = 1e-7
    verbose: int = 0
    class_weight: dict | str | None = None
    random_state: int | None = None


class SGDClassifierConfig(ClassicalEstimatorConfig, SGDMixin):
    """Configuration for sklearn.linear_model.SGDClassifier."""

    method: Literal["SGDClassifier"] = "SGDClassifier"
    class_weight: dict | str | None = None


class MLPClassifierConfig(ClassicalEstimatorConfig, MLPMixin):
    """Configuration for sklearn.neural_network.MLPClassifier."""

    method: Literal["MLPClassifier"] = "MLPClassifier"


class ABMILClassifierConfig(ClassicalEstimatorConfig):
    """Configuration for :class:`coco_pipe.decoding.mil.ABMILClassifier`."""

    method: Literal["ABMILClassifier"] = "ABMILClassifier"
    att_dim: int = Field(64, ge=1)
    att_act: Literal["tanh", "relu", "gelu"] = "tanh"
    gated: bool = True
    hidden_dim: int | None = Field(64, ge=1)
    dropout: float = Field(0.25, ge=0.0, lt=1.0)
    max_instances: int | None = Field(None, ge=1)
    max_epochs: int = Field(200, ge=1)
    patience: int = Field(20, ge=1)
    batch_size: int = Field(32, ge=1)
    lr: float = Field(1e-3, gt=0.0)
    weight_decay: float = Field(1e-2, ge=0.0)
    val_fraction: float = Field(0.2, ge=0.0, lt=1.0)
    n_restarts: int = Field(1, ge=1)
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    random_state: int | None = Field(0, description="Random seed for reproducibility.")


class GaussianNBConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.naive_bayes.GaussianNB."""

    method: Literal["GaussianNB"] = "GaussianNB"
    priors: list[float] | None = None
    var_smoothing: float = 1e-9


class LDAConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.discriminant_analysis.LinearDiscriminantAnalysis."""

    method: Literal["LinearDiscriminantAnalysis"] = "LinearDiscriminantAnalysis"
    solver: Literal["svd", "lsqr", "eigen"] = "svd"
    shrinkage: str | float | None = None
    priors: list[float] | None = None
    n_components: int | None = None
    store_covariance: bool = False
    tol: float = 1e-4


class AdaBoostClassifierConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.ensemble.AdaBoostClassifier."""

    method: Literal["AdaBoostClassifier"] = "AdaBoostClassifier"
    n_estimators: int = 50
    learning_rate: float = 1.0
    random_state: int | None = Field(42, description="Random seed for reproducibility.")


class DummyClassifierConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.dummy.DummyClassifier."""

    method: Literal["DummyClassifier"] = "DummyClassifier"
    strategy: Literal["stratified", "most_frequent", "prior", "uniform"] = "prior"
    constant: Any | None = None
    random_state: int | None = Field(42, description="Random seed for reproducibility.")


# --- Deep Learning / Foundation Models ---


class LPFTConfig(BaseEstimatorConfig):
    """
    Configuration for Linear-Probe Fine-Tuning (LP-FT).
    Reference: Kumar et al. (2022).
    """

    method: Literal["LPFTClassifier"] = "LPFTClassifier"
    backbone_name: str = "gpt2"
    # LP Step
    lp_lr: float = 1e-3
    lp_epochs: int = 10
    # FT Step
    ft_lr: float = 1e-5
    ft_epochs: int = 5
    batch_size: int = 32
    max_length: int = 128
    device: str = "cpu"


class SkorchClassifierConfig(BaseEstimatorConfig):
    """Configuration for generic PyTorch wrappers via Skorch."""

    method: Literal["SkorchClassifier"] = "SkorchClassifier"
    module_name: str
    max_epochs: int = 10
    lr: float = 0.01
    batch_size: int = 64
    optimizer: str = "Adam"
    device: str = "cpu"


# --- Temporal Meta-Estimators (MNE) ---


class SlidingEstimatorConfig(BaseEstimatorConfig):
    """
    Configuration for MNE-style SlidingEstimator.
    Fits a separate estimator for each time point.
    """

    method: Literal["SlidingEstimator"] = "SlidingEstimator"
    base_estimator: EstimatorConfigType
    scoring: str | Callable | None = None
    n_jobs: int | None = 1
    position: float | None = 0
    allow_2d: bool = False
    verbose: bool | str | int | None = None


class GeneralizingEstimatorConfig(BaseEstimatorConfig):
    """
    Configuration for MNE-style GeneralizingEstimator.
    Fits an estimator on each time point and tests on all other time points.
    """

    method: Literal["GeneralizingEstimator"] = "GeneralizingEstimator"
    base_estimator: EstimatorConfigType
    scoring: str | Callable | None = None
    n_jobs: int | None = 1
    position: float | None = 0
    allow_2d: bool = False
    verbose: bool | str | int | None = None


# --- Regressors ---


class LinearRegressionConfig(ClassicalEstimatorConfig, LinearMixin):
    """Configuration for sklearn.linear_model.LinearRegression."""

    method: Literal["LinearRegression"] = "LinearRegression"
    positive: bool = False


class RidgeConfig(ClassicalEstimatorConfig, RegularizedLinearMixin):
    """Configuration for sklearn.linear_model.Ridge."""

    method: Literal["Ridge"] = "Ridge"
    alpha: float = 1.0
    fit_intercept: bool = True
    copy_X: bool = True
    solver: str = "auto"


class LassoConfig(ClassicalEstimatorConfig, RegularizedLinearMixin):
    """Configuration for sklearn.linear_model.Lasso."""

    method: Literal["Lasso"] = "Lasso"
    alpha: float = 1.0
    precompute: bool | list = False
    fit_intercept: bool = True
    copy_X: bool = True
    selection: Literal["cyclic", "random"] = "cyclic"
    warm_start: bool = False


class ElasticNetConfig(ClassicalEstimatorConfig, RegularizedLinearMixin):
    """Configuration for sklearn.linear_model.ElasticNet."""

    method: Literal["ElasticNet"] = "ElasticNet"
    alpha: float = 1.0
    l1_ratio: float = 0.5
    precompute: bool | list = False
    fit_intercept: bool = True
    copy_X: bool = True
    selection: Literal["cyclic", "random"] = "cyclic"
    warm_start: bool = False


class RandomForestRegressorConfig(ClassicalEstimatorConfig, TreeMixin):
    """Configuration for sklearn.ensemble.RandomForestRegressor."""

    method: Literal["RandomForestRegressor"] = "RandomForestRegressor"
    criterion: Literal["squared_error", "absolute_error", "friedman_mse", "poisson"] = (
        "squared_error"
    )
    bootstrap: bool = True
    oob_score: bool = False
    max_samples: int | float | None = None


class SVRConfig(ClassicalEstimatorConfig, SupportVectorMixin):
    """Configuration for sklearn.svm.SVR."""

    method: Literal["SVR"] = "SVR"
    epsilon: float = 0.1


class GradientBoostingRegressorConfig(ClassicalEstimatorConfig, GradientBoostingMixin):
    """Configuration for sklearn.ensemble.GradientBoostingRegressor."""

    method: Literal["GradientBoostingRegressor"] = "GradientBoostingRegressor"
    loss: Literal["squared_error", "absolute_error", "huber", "quantile"] = (
        "squared_error"
    )
    alpha: float = 0.9


class SGDRegressorConfig(ClassicalEstimatorConfig, SGDMixin):
    """Configuration for sklearn.linear_model.SGDRegressor."""

    method: Literal["SGDRegressor"] = "SGDRegressor"
    loss: str = "squared_error"


class MLPRegressorConfig(ClassicalEstimatorConfig, MLPMixin):
    """Configuration for sklearn.neural_network.MLPRegressor."""

    method: Literal["MLPRegressor"] = "MLPRegressor"


class DummyRegressorConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.dummy.DummyRegressor."""

    method: Literal["DummyRegressor"] = "DummyRegressor"
    strategy: Literal["mean", "median", "quantile", "constant"] = "mean"
    constant: int | float | list | None = None
    quantile: float | None = None


class DecisionTreeRegressorConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.tree.DecisionTreeRegressor."""

    method: Literal["DecisionTreeRegressor"] = "DecisionTreeRegressor"
    criterion: Literal["squared_error", "friedman_mse", "absolute_error", "poisson"] = (
        "squared_error"
    )
    splitter: Literal["best", "random"] = "best"
    max_depth: int | None = None
    min_samples_split: int | float = 2
    min_samples_leaf: int | float = 1
    min_weight_fraction_leaf: float = 0.0
    max_features: str | int | float | None = None
    random_state: int | None = None
    max_leaf_nodes: int | None = None
    min_impurity_decrease: float = 0.0
    ccp_alpha: float = 0.0


class KNeighborsRegressorConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.neighbors.KNeighborsRegressor."""

    method: Literal["KNeighborsRegressor"] = "KNeighborsRegressor"
    n_neighbors: int = Field(5, ge=1)
    weights: Literal["uniform", "distance"] = "uniform"
    algorithm: Literal["auto", "ball_tree", "kd_tree", "brute"] = "auto"
    leaf_size: int = 30
    p: int = 2
    metric: str = "minkowski"
    metric_params: dict | None = None
    n_jobs: int | None = None


class ExtraTreesRegressorConfig(ClassicalEstimatorConfig, TreeMixin):
    """Configuration for sklearn.ensemble.ExtraTreesRegressor."""

    method: Literal["ExtraTreesRegressor"] = "ExtraTreesRegressor"
    bootstrap: bool = False
    oob_score: bool = False
    max_samples: int | float | None = None


class HistGradientBoostingRegressorConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.ensemble.HistGradientBoostingRegressor."""

    method: Literal["HistGradientBoostingRegressor"] = "HistGradientBoostingRegressor"
    loss: Literal["squared_error", "absolute_error", "poisson", "quantile"] = (
        "squared_error"
    )
    learning_rate: float = 0.1
    max_iter: int = 100
    max_leaf_nodes: int = 31
    max_depth: int | None = None
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    max_bins: int = 255
    categorical_features: list[int] | list[str] | list[bool] | None = None
    monotonic_cst: Any | None = None
    interaction_cst: Any | None = None
    warm_start: bool = False
    early_stopping: bool | Literal["auto"] = "auto"
    scoring: str | None = "loss"
    validation_fraction: float = 0.1
    n_iter_no_change: int = 10
    tol: float = 1e-7
    verbose: int = 0
    random_state: int | None = None


class AdaBoostRegressorConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.ensemble.AdaBoostRegressor."""

    method: Literal["AdaBoostRegressor"] = "AdaBoostRegressor"
    n_estimators: int = 50
    learning_rate: float = 1.0
    loss: Literal["linear", "square", "exponential"] = "linear"
    random_state: int | None = Field(42, description="Random seed for reproducibility.")


class BayesianRidgeConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.linear_model.BayesianRidge."""

    method: Literal["BayesianRidge"] = "BayesianRidge"
    max_iter: int = 300
    tol: float = 1e-3
    alpha_1: float = 1e-6
    alpha_2: float = 1e-6
    lambda_1: float = 1e-6
    lambda_2: float = 1e-6
    alpha_init: float | None = None
    lambda_init: float | None = None
    compute_score: bool = False
    fit_intercept: bool = True
    copy_X: bool = True
    verbose: bool = False


class ARDRegressionConfig(ClassicalEstimatorConfig):
    """Configuration for sklearn.linear_model.ARDRegression."""

    method: Literal["ARDRegression"] = "ARDRegression"
    max_iter: int = 300
    tol: float = 1e-3
    alpha_1: float = 1e-6
    alpha_2: float = 1e-6
    lambda_1: float = 1e-6
    lambda_2: float = 1e-6
    compute_score: bool = False
    threshold_lambda: float = 10000.0
    fit_intercept: bool = True
    copy_X: bool = True
    verbose: bool = False


# --- Recursive Unions Implementation ---


class ClassicalModelConfig(ClassicalEstimatorConfig):
    """Configuration for standard scikit-learn estimators."""

    method: Literal["ClassicalModel"] = "ClassicalModel"
    estimator: str
    params: dict[str, Any] = Field(default_factory=dict)


class DeviceConfig(BaseModel):
    """Compute device."""

    model_config = ConfigDict(extra="forbid")

    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"


class FoundationEmbeddingModelConfig(BaseEstimatorConfig):
    """Configuration for pretrained feature extraction backbones."""

    kind: Literal["foundation_embedding"] = "foundation_embedding"
    model_key: str
    backend: str = "auto"
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    pooling: Literal["mean", "attention"] = "mean"
    cache_embeddings: bool = True
    sfreq: float = Field(gt=0, description="Sampling rate of the input epochs.")
    ch_names: list[str] = Field(
        min_length=1, description="Channel names of the input epochs, in order."
    )
    backend_kwargs: dict[str, Any] = Field(default_factory=dict)


class LoRAConfig(BaseModel):
    """Low-Rank Adaptation (LoRA) configuration."""

    model_config = ConfigDict(extra="forbid")

    r: int = Field(16, ge=1)
    alpha: int = Field(32, ge=1)
    dropout: float = Field(0.0, ge=0.0, le=1.0)
    target_modules: str | list[str] = "all-linear"


class CheckpointConfig(BaseModel):
    """Where to save the weights of each fine-tune.

    The weights at the end of training are saved, which are those of the
    epoch with the lowest validation loss when early stopping restores them.
    Nothing is saved without ``output_dir``.
    """

    model_config = ConfigDict(extra="forbid")

    output_dir: Path | None = None


class TrainerConfig(BaseModel):
    """Neural training loop configuration."""

    model_config = ConfigDict(extra="forbid")

    max_epochs: int = Field(10, ge=1)
    early_stopping_patience: int | None = Field(None, ge=1)
    batch_size: int = Field(32, ge=1)
    validation_fraction: float = Field(0.2, ge=0.0, lt=1.0)
    lr: float = Field(1e-3, gt=0, description="AdamW learning rate.")
    weight_decay: float = Field(0.01, ge=0, description="AdamW weight decay.")
    head_weight_decay: float | None = Field(
        None,
        ge=0,
        description="AdamW weight decay of the head. None uses weight_decay.",
    )
    backbone_dropout: float | None = Field(
        None,
        ge=0,
        lt=1,
        description=(
            "Probability of every dropout outside the head, attention dropout "
            "included. None keeps the model's. REVE has no dropout and refuses it."
        ),
    )
    lr_warmup_epochs: int = Field(
        0,
        ge=0,
        description=(
            "Epochs of linear learning-rate warmup, followed by a cosine decay to "
            "the last epoch. 0 keeps the learning rate constant."
        ),
    )
    accumulate_grad_batches: int = Field(
        1,
        ge=1,
        description=(
            "Batches whose gradients are averaged before each optimizer step, for "
            "an effective batch size of batch_size times this."
        ),
    )
    focal_gamma: float | None = Field(
        None,
        ge=0,
        description=(
            "Focusing strength of the focal loss used for classification. None "
            "uses cross-entropy."
        ),
    )
    probe_epochs: int = Field(
        0,
        ge=0,
        description=(
            "Epochs spent training the head alone, with everything else frozen, "
            "before the training that train_mode describes. 0 skips this phase."
        ),
    )
    probe_lr: float | None = Field(
        None, gt=0, description="Learning rate of the probe phase. Defaults to lr."
    )
    precision: PrecisionMode = Field(
        "fp32",
        description=(
            "Numeric precision on CUDA ('fp32', 'tf32', or 'bf16'). 'fp32' "
            "disables TF32 within the context for strict float32; 'tf32' "
            "enables CUDA TF32 matmuls and cuDNN ops; 'bf16' runs forward "
            "passes under bfloat16 autocast (with TF32 for residual float32 "
            "ops) while keeping losses and the optimizer in fp32. Applies "
            "only on CUDA (CPU and MPS are unaffected). Pre-Ampere CUDA GPUs "
            "emulate bf16 slowly rather than raising an error."
        ),
    )

    @field_validator("precision", mode="before")
    @classmethod
    def _validate_precision(cls, value: Any) -> PrecisionMode:
        return validate_precision(value)

    @model_validator(mode="after")
    def _early_stopping_needs_validation(self) -> TrainerConfig:
        if self.early_stopping_patience and self.validation_fraction == 0:
            raise ValueError(
                "early_stopping_patience watches the validation loss: it needs "
                "validation_fraction > 0."
            )
        return self


class FrozenBackboneDecoderConfig(BaseEstimatorConfig):
    """Config for a frozen backbone followed by a classical decoding head."""

    kind: Literal["frozen_backbone"] = "frozen_backbone"
    backbone: FoundationEmbeddingModelConfig
    head: ClassicalModelConfig


class NeuralFineTuneConfig(BaseEstimatorConfig):
    """Configuration for end-to-end neural fine-tuning."""

    kind: Literal["neural_finetune"] = "neural_finetune"
    model_key: str
    backend: str = "auto"
    n_outputs: int | None = Field(None, ge=1)
    train_mode: Literal["full", "frozen", "linear_probe", "lora", "qlora"] = "full"
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    checkpoints: CheckpointConfig = Field(default_factory=CheckpointConfig)
    lora: LoRAConfig | None = None
    sfreq: float = Field(gt=0, description="Sampling rate of the input epochs.")
    ch_names: list[str] = Field(
        min_length=1, description="Channel names of the input epochs, in order."
    )
    backend_kwargs: dict[str, Any] = Field(default_factory=dict)
    class_weight: str | dict[Any, float] | None = "balanced"


class TemporalDecoderConfig(BaseEstimatorConfig):
    """Config for MNE-style temporal meta-estimators."""

    kind: Literal["temporal"] = "temporal"
    wrapper: Literal["sliding", "generalizing"] = "sliding"
    base: ClassicalModelConfig
    scoring: str | Callable | None = None
    n_jobs: int | None = 1
    position: float | None = 0
    allow_2d: bool = False
    verbose: bool | str | int | None = None


AtomicEstimator = (
    LogisticRegressionConfig
    | RandomForestClassifierConfig
    | SVCConfig
    | LinearSVCConfig
    | KNeighborsClassifierConfig
    | GradientBoostingClassifierConfig
    | HistGradientBoostingClassifierConfig
    | SGDClassifierConfig
    | MLPClassifierConfig
    | ABMILClassifierConfig
    | GaussianNBConfig
    | LDAConfig
    | AdaBoostClassifierConfig
    | DummyClassifierConfig
    # Regressors
    | LinearRegressionConfig
    | RidgeConfig
    | LassoConfig
    | ElasticNetConfig
    | RandomForestRegressorConfig
    | SVRConfig
    | GradientBoostingRegressorConfig
    | SGDRegressorConfig
    | MLPRegressorConfig
    | DummyRegressorConfig
    | DecisionTreeRegressorConfig
    | KNeighborsRegressorConfig
    | ExtraTreesRegressorConfig
    | HistGradientBoostingRegressorConfig
    | AdaBoostRegressorConfig
    | BayesianRidgeConfig
    | ARDRegressionConfig
)

EstimatorConfigType = Annotated[
    AtomicEstimator | SlidingEstimatorConfig | GeneralizingEstimatorConfig,
    Field(discriminator="method"),
]

ClassicalModelType = Annotated[
    ClassicalModelConfig | AtomicEstimator, Field(discriminator="method")
]


# --- Experiment Config ---


class CVConfig(BaseModel):
    """
    Cross-validation configuration settings.

    Parameters
    ----------
    strategy : str, default="stratified"
        The splitting strategy. Note that 'stratified' strategies require
        classification tasks.
    n_splits : int, default=5
        Number of folds. Must be at least 2.
    shuffle : bool, default=True
        Whether to shuffle data before splitting.
    random_state : int, default=42
        Random seed for the splitter.
    test_size : float, default=0.2
        The proportion of the dataset to include in the test split for
        strategy='split'.
    stratify : bool, default=False
        Whether to use stratified sampling for strategy='split'.
    group_key : str, optional
        The column name in sample_metadata to use for group-aware strategies.
    score_by : str, optional
        A column name in sample_metadata to also score by, for example the
        recording of each epoch. Every metric is then reported twice: per
        sample, and as ``<metric>_by_<column>`` on pooled predictions.
    """

    model_config = ConfigDict(extra="forbid")

    strategy: Literal[
        "stratified",
        "kfold",
        "group_kfold",
        "stratified_group_kfold",
        "leave_p_out",
        "leave_one_group_out",
        "timeseries",
        "split",
        "group_shuffle_split",
        "predefined",
    ] = "stratified"
    n_splits: int = Field(5, ge=1)
    shuffle: bool = True
    random_state: int = 42
    test_size: float = Field(
        0.2, gt=0.0, lt=1.0, description="Holdout size for strategy='split'."
    )
    stratify: bool = Field(
        False, description="Whether strategy='split' should stratify by y."
    )
    group_key: str | None = Field(
        None, description="sample_metadata column used by grouped CV strategies."
    )
    fold_col: str | None = Field(
        None,
        description=(
            "DataContainer coordinate or sample_metadata column holding outer fold ids "
            "for strategy='predefined' (defaults to 'fold'; -1 marks train-only rows)."
        ),
    )
    score_by: str | None = Field(
        None,
        description=(
            "sample_metadata column to also score by. Each metric gets a second "
            "fold score, '<metric>_by_<column>', computed after averaging the test "
            "predictions that share a value. The fit, the folds and the stored "
            "per-sample predictions are unchanged."
        ),
    )
    auto_reduce_n_splits: bool = Field(
        True,
        description=(
            "Reduce grouped fold counts to the largest leakage-safe value supported "
            "by the observed groups and classes, and stratified fold counts to the "
            "smallest class's count."
        ),
    )


class TuningConfig(BaseModel):
    """
    Hyperparameter Tuning Configuration.
    """

    enabled: bool = False
    search_type: Literal["grid", "random"] = "grid"
    n_iter: int = Field(10, ge=1, description="Number of iterations for random search")
    scoring: str | None = None  # Metric to optimize (defaults to first in list)
    n_jobs: int = -1
    random_state: int | None = Field(
        42, description="Random seed used by RandomizedSearchCV."
    )
    cv: CVConfig | None = Field(
        None,
        description=(
            "Inner CV used for model selection. Defaults to the outer CV family."
        ),
    )
    allow_nongroup_inner_cv: bool = Field(
        False,
        description=(
            "Allow a non-grouped tuning CV under grouped outer CV. This explicitly "
            "acknowledges the leakage/generalization trade-off."
        ),
    )


class FeatureSelectionConfig(BaseModel):
    """Feature selection settings."""

    enabled: bool = False
    method: Literal["k_best", "sfs"] = "sfs"
    n_features: int | None = Field(None, gt=0, description="Number of features.")
    direction: Literal["forward", "backward"] = "forward"
    tol: float | None = Field(
        None,
        description=(
            "SFS early-stopping tolerance. When set and n_features is None, the "
            "selector uses n_features_to_select='auto' and stops once the score "
            "stops improving by at least tol (plateau stop)."
        ),
    )
    cv: CVConfig | None = Field(
        None,
        description=(
            "Inner CV used by SequentialFeatureSelector. Defaults to tuning.cv "
            "when available, otherwise the outer CV family."
        ),
    )
    scoring: str | None = None
    allow_nongroup_inner_cv: bool = Field(
        False,
        description=(
            "Allow a non-grouped SFS CV under grouped outer CV. This explicitly "
            "acknowledges the leakage/generalization trade-off."
        ),
    )


class ReducerConfig(BaseModel):
    """Fold-local dimensionality reduction for classical decoding."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    method: Literal["pca"] = "pca"
    n_components: int | float | dict[str, int | float | None] | None = Field(
        None,
        description=(
            "PCA components. Integers select a fixed count; floats in (0, 1) "
            "select the explained-variance fraction; a mapping sets components "
            "per feature block (None keeps a block unreduced)."
        ),
    )
    whiten: bool = False
    svd_solver: Literal["auto", "full", "covariance_eigh", "arpack", "randomized"] = (
        "auto"
    )
    random_state: int | None = 42

    @model_validator(mode="after")
    def _validate_n_components(self) -> ReducerConfig:
        values = (
            self.n_components.values()
            if isinstance(self.n_components, dict)
            else (self.n_components,)
        )
        for val in values:
            if isinstance(val, int) and not isinstance(val, bool) and val < 1:
                raise ValueError("Integer n_components must be at least 1.")
            if isinstance(val, float) and not 0 < val < 1:
                raise ValueError(
                    "Float n_components must be in the open interval (0, 1)."
                )
        return self


class ErasureConfig(BaseModel):
    """Fold-local subject-nuisance removal for classical decoding."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    method: Literal["leace", "ea_coral", "ea_mean"] = "leace"
    params: dict[str, Any] = Field(default_factory=dict)
    condition_column: str | None = Field(
        None,
        description=(
            "Sample-metadata column with each sample's condition, given to the "
            "LEACE eraser's fit on the training samples, so a subject's share of "
            "each condition is not erased as its identity."
        ),
    )

    @model_validator(mode="after")
    def _validate_condition_column(self) -> ErasureConfig:
        if self.condition_column is not None and self.method != "leace":
            raise ValueError(
                f"condition_column only applies to method='leace', not {self.method!r}."
            )
        return self


class TemporalAlignmentConfig(BaseModel):
    """Fold-level alignment for 3-D participant trajectories."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    method: Literal["procrustes"] = "procrustes"
    n_components: int = Field(30, ge=1)
    adaptation: Literal["transductive", "calibration"] = Field(
        "transductive",
        description=(
            "How an unseen participant's mapping is estimated. 'transductive' "
            "uses their whole (unlabeled) transform batch; 'calibration' "
            "cross-fits two halves so no trial informs its own mapping."
        ),
    )
    rotate: bool = Field(
        True,
        description=(
            "Apply the Procrustes rotation onto the shared template. False keeps "
            "the per-participant PCA but skips the rotation — the control that "
            "isolates the rotation's contribution."
        ),
    )
    use_shared_basis: bool = Field(
        False,
        description=(
            "Project every participant through the pooled training template "
            "directly, ignoring per-participant identity and `rotate` entirely. "
            "The continuous analogue of a single spatial filter shared by "
            "everyone (as opposed to ReducerConfig's PCA, which is fold-local "
            "but refit independently at every sliding-window latency)."
        ),
    )
    augment: tuple[Literal["envelope", "velocity", "scalar", "trajectory"], ...] = (
        Field(
            (),
            description=(
                "Extra channels concatenated onto the raw scores. Per-component "
                "(n_components channels each): 'envelope' (Hilbert amplitude), "
                "'velocity' (index-based first derivative), 'scalar' (peak "
                "amplitude, peak latency, mean power, and signed AUC, broadcast as "
                "constant channels across time). 'trajectory' instead reduces the "
                "joint path through the full embedded space via coco_pipe's own "
                "trajectory-geometry metrics (speed, acceleration, jerk, "
                "curvature, path length, displacement, distance-from-center, "
                "turning angle, tortuosity, AUC-speed) - a fixed ~10 channels "
                "regardless of n_components."
            ),
        )
    )
    augment_only: bool = Field(
        False,
        description=(
            "Drop the raw per-component scores entirely, keeping only what "
            "augment requests (e.g. just the ~10 'trajectory' channels, "
            "independent of n_components). Requires a non-empty augment."
        ),
    )
    trajectory_metrics: (
        tuple[
            Literal[
                "speed",
                "acceleration",
                "jerk",
                "curvature",
                "path_length",
                "displacement",
                "distance_from_center",
                "turning_angle",
                "tortuosity",
                "auc_speed",
            ],
            ...,
        ]
        | None
    ) = Field(
        None,
        description=(
            "Restrict the 'trajectory' augment to a chosen subset of its ~10 "
            "metrics by name. None (default) computes and returns all of them."
        ),
    )
    random_state: int | None = 42


class CalibrationConfig(BaseModel):
    """Probability calibration settings for classification estimators."""

    enabled: bool = False
    method: Literal["sigmoid", "isotonic"] = "sigmoid"
    cv: CVConfig | None = Field(
        None,
        description=(
            "Inner CV used by CalibratedClassifierCV. Defaults to the outer CV family."
        ),
    )
    n_jobs: int | None = None
    allow_nongroup_inner_cv: bool = Field(
        False,
        description=("Allow a non-grouped calibration CV under grouped outer CV."),
    )


class ConfidenceIntervalConfig(BaseModel):
    """Analytical confidence interval settings."""

    model_config = ConfigDict(extra="forbid")

    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    method: Literal["wilson", "clopper_pearson"] = "wilson"


class ChanceAssessmentConfig(BaseModel):
    """Null-hypothesis (chance level) assessment settings."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["permutation", "binomial", "auto", "sign_flip"] = Field(
        "permutation",
        description=(
            "Null for the chance test. 'permutation' refits the full pipeline on "
            "permuted labels; 'binomial' is the analytical accuracy test; "
            "'sign_flip' flips the signs of per-fold scores minus chance across "
            "groups, for leave-one-group-out CV, without refitting."
        ),
    )
    n_permutations: int = Field(1000, ge=1)
    p0: float | Literal["auto", "majority"] | None = Field(
        "auto",
        description=(
            "Chance level for the binomial and sign-flip tests (e.g., 0.5 for binary). "
            "'auto' is one over the number of classes; 'majority' (binomial test "
            "only) is the share of the largest class among the tested units, the "
            "accuracy of always predicting that class, for unbalanced classes."
        ),
    )
    temporal_correction: Literal["max_stat", "fdr_bh", "none"] = Field(
        "max_stat", description="Method to correct for multiple comparisons."
    )
    store_null_distribution: bool = False
    permutation_scheme: Literal["units", "within_strata", "blocks_within_strata"] = (
        Field(
            "units",
            description=(
                "What the permutation null exchanges. 'units' swaps labels "
                "between whole inference units, each holding one label. "
                "'within_strata' shuffles sample labels inside each stratum "
                "(`strata_column`), keeping its class counts. "
                "'blocks_within_strata' shuffles the labels of blocks "
                "(`block_column`, one label each) inside each stratum."
            ),
        )
    )
    strata_column: str | None = Field(
        None,
        description=(
            "Sample-metadata column whose values bound every shuffle, e.g. "
            "'Subject'; 'group' uses the CV groups. Matched ignoring case."
        ),
    )
    block_column: str | None = Field(
        None,
        description=(
            "Sample-metadata column naming the blocks of a blocked design, e.g. "
            "'Run'. A block is one value of it within one stratum."
        ),
    )

    @model_validator(mode="after")
    def _validate_permutation_scheme(self) -> ChanceAssessmentConfig:
        scheme = self.permutation_scheme
        if scheme == "units":
            if self.strata_column is not None or self.block_column is not None:
                raise ValueError(
                    "strata_column and block_column only apply to "
                    "permutation_scheme='within_strata' or 'blocks_within_strata'."
                )
            return self
        if self.method in {"binomial", "sign_flip"}:
            raise ValueError(
                f"permutation_scheme={scheme!r} needs method='permutation' or "
                f"'auto', not {self.method!r}."
            )
        if self.strata_column is None:
            raise ValueError(f"permutation_scheme={scheme!r} requires strata_column.")
        if scheme == "within_strata" and self.block_column is not None:
            raise ValueError(
                "block_column only applies to "
                "permutation_scheme='blocks_within_strata'."
            )
        if scheme == "blocks_within_strata" and self.block_column is None:
            raise ValueError(
                "permutation_scheme='blocks_within_strata' requires block_column."
            )
        return self


class StatisticalAssessmentConfig(BaseModel):
    """
    Settings for finite-sample statistical inference and uncertainty estimation.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    random_state: int | None = 42
    metrics: list[str] | None = Field(
        None, description="Subset of experiment metrics to run assessment for."
    )
    n_jobs: int = Field(
        1,
        description=(
            "Parallel workers for the permutation loops (chance and paired). "
            "Each permutation is independent and re-scores already-cached "
            "predictions, so this parallelizes cheaply."
        ),
    )
    n_bootstraps: int = Field(
        1000,
        ge=1,
        description=(
            "Resamples used for the bootstrap confidence intervals of the "
            "chance tests and the paired comparison. Independent of "
            "`chance.n_permutations`, which sets the p-value."
        ),
    )

    chance: ChanceAssessmentConfig = Field(default_factory=ChanceAssessmentConfig)
    confidence_intervals: ConfidenceIntervalConfig = Field(
        default_factory=ConfidenceIntervalConfig
    )

    unit_of_inference: (
        Literal["sample", "group_mean", "group_majority", "custom"] | None
    ) = Field(
        None,
        description="Independent unit for label permutation or binomial counts.",
    )
    custom_unit_column: str | None = None
    custom_aggregation: Literal["mean", "majority"] = "mean"


def grouped_chance_assessment(
    method: str = "permutation",
    *,
    metric: str = "accuracy",
    n_permutations: int = 100,
    store_null: bool = False,
    unit_column: str = "group_id",
    p0: float | str | None = "auto",
) -> StatisticalAssessmentConfig:
    """Chance assessment whose independent unit is a group, not a sample.

    Keeps every sweep on an identical inferential contract: ``method="permutation"``
    builds an empirical null by swapping labels *between groups* (via
    *unit_column*), so significance reflects the number of independent units
    (e.g. subjects) rather than the theoretical chance level; ``method="binomial"``
    falls back to the analytical chance level *p0* (see
    :class:`ChanceAssessmentConfig`). Permutation refits the full pipeline per
    shuffle, so cost scales with *n_permutations*.
    """
    return StatisticalAssessmentConfig(
        enabled=True,
        metrics=[metric],
        chance=ChanceAssessmentConfig(
            method=method,
            n_permutations=n_permutations,
            p0=p0,
            temporal_correction="none",
            store_null_distribution=store_null,
        ),
        unit_of_inference="custom",
        custom_unit_column=unit_column,
    )


# A FoundationEmbeddingModelConfig only makes embeddings: it decodes as the
# backbone of a FrozenBackboneDecoderConfig, which adds the head.
ModelConfigType = Annotated[
    ClassicalModelType
    | FrozenBackboneDecoderConfig
    | NeuralFineTuneConfig
    | TemporalDecoderConfig,
    Field(discriminator="kind"),
]


class ExperimentConfig(BaseModel):
    """
    Master configuration for a Decoding Experiment.

    This model serves as the single source of truth for an entire analysis,
    including data handling, model selection, hyperparameter tuning,
    feature selection, and statistical inference.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    task: MetricTask = "classification"
    output_dir: Path | None = None
    tag: str = "experiment"
    random_state: int | None = Field(
        None,
        description=(
            "Master random seed. If set, it is used to derive seeds for all "
            "components (CV, Tuning, Models, etc.) ensuring global reproducibility."
        ),
    )

    # Map of Friendly Name -> Polymorphic Config Object
    models: dict[str, ModelConfigType]

    # Map of Friendly Name -> Parameter Grid (Search Space). A field of a dict
    # parameter is addressed as "<parameter>__<field>", e.g. "lora__r".
    grids: dict[str, dict[str, list[Any]]] | None = None

    cv: CVConfig = Field(default_factory=CVConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    feature_selection: FeatureSelectionConfig = Field(
        default_factory=FeatureSelectionConfig
    )
    erasure: ErasureConfig = Field(default_factory=ErasureConfig)
    temporal_alignment: TemporalAlignmentConfig = Field(
        default_factory=TemporalAlignmentConfig
    )
    reducer: ReducerConfig = Field(default_factory=ReducerConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    statistical_assessment: StatisticalAssessmentConfig = Field(
        default_factory=StatisticalAssessmentConfig,
        description=(
            "Statistical-assessment settings (chance-level tests, "
            "confidence intervals, bootstrap)."
        ),
    )

    metrics: list[str] = Field(
        default_factory=lambda: ["accuracy", "roc_auc"],
        description="List of metrics to compute.",
    )

    use_scaler: bool | str = Field(
        True, description="Whether to scalar normalize features upstream."
    )
    n_jobs: int = -1
    verbose: bool = True
    sample_weight: Literal["group"] | None = Field(
        None,
        description=(
            "'group' weights each training fold so that each group (e.g. a "
            "subject) counts once within each class, however many samples it "
            "has: coco_pipe.utils.balanced_sample_weights of the fold's labels "
            "and groups, given to every pipeline step whose fit takes "
            "sample_weight, to the tuning and feature-selection scorers and to "
            "the calibrator. The classifier must ask for it and have no "
            "class_weight; the PCA reducer, erasure and k_best feature selection "
            "stay unweighted. Not with Experiment.run(sample_weight=...)."
        ),
    )
    keep_test_embeddings: bool = Field(
        False,
        description=(
            "Keep, with each outer fold's predictions, the test rows' embeddings: "
            "the fitted estimator's transform, so each sample's comes from the "
            "one fold that did not train on it. Read them with "
            "ExperimentResult.get_embeddings. The estimator must have transform."
        ),
    )
    return_estimator: bool = Field(
        False,
        description=(
            "Retain each outer fold's fitted estimator (sklearn-style) in the "
            "result so unseen observations can be scored via ExperimentResult.predict. "
            "The predictions then also keep decision_function scores (y_score), so "
            "out-of-fold and predict(method='decision_function') scores share a scale."
        ),
    )
    low_memory: bool = Field(
        False,
        description=(
            "If True, each model's cross-validation results are offloaded to a "
            "temporary directory on disk immediately after they are produced, "
            "and rehydrated only when the final ExperimentResult is assembled. "
            "This bounds peak host memory to roughly one model's results plus "
            "the currently-fitting model, rather than accumulating every "
            "model's fold predictions/splits in RAM for the whole sweep. "
            "Intended for memory-constrained runs (e.g. foundation models on "
            "SLURM); off by default so standard runs are unaffected."
        ),
    )

    def get_all_evaluation_metrics(self) -> list[str]:
        """Union of primary experiment metrics and stats-specific metrics."""
        primary = list(self.metrics)
        eval_metrics = self.statistical_assessment.metrics or []
        return sorted(set(primary + list(eval_metrics)))

    @model_validator(mode="after")
    def _validate_task_consistency(self) -> ExperimentConfig:
        """Ensure CV strategies and metrics match the selected task."""
        # 1. Validate Metrics
        from ._metrics import get_metric_names, get_metric_spec

        registered_metrics = get_metric_names()

        for metric in self.get_all_evaluation_metrics():
            if metric in registered_metrics:
                spec = get_metric_spec(metric)
                if spec.task != self.task:
                    raise ValueError(
                        f"Metric '{metric}' is for {spec.task} but experiment task "
                        f"is {self.task}."
                    )
            # Metrics not in the registry are assumed to be custom callables or
            # user-defined strings handled by the execution engine at runtime.

        # 2. Validate CV Strategy
        stratified_strategies = {"stratified", "stratified_group_kfold"}
        if self.task == "regression" and self.cv.strategy in stratified_strategies:
            raise ValueError(
                f"CV strategy '{self.cv.strategy}' is not valid for regression."
            )

        # 3. Validate Calibration task
        if self.calibration.enabled and self.task != "classification":
            raise ValueError("calibration is only available for classification.")

        # 4. Validate Tuning Metrics
        if (
            self.tuning.enabled
            and self.tuning.scoring
            and self.tuning.scoring in registered_metrics
        ):
            spec = get_metric_spec(self.tuning.scoring)
            if spec.task != self.task:
                raise ValueError(
                    f"Tuning metric '{self.tuning.scoring}' is for {spec.task} "
                    f"but task is {self.task}."
                )

        # 4. Validate Tuning CV
        if self.tuning.enabled and self.tuning.cv is None:
            if self.tuning.allow_nongroup_inner_cv:
                self.tuning.cv = self.cv
            else:
                raise ValueError(
                    "Tuning is enabled but tuning.cv is not defined. "
                    "You must explicitly define an inner CV strategy to ensure "
                    "scientific validity and acknowledge computational cost."
                )

        # 5. Validate FS CV (MANDATORY if SFS)
        if (
            self.feature_selection.enabled
            and self.feature_selection.method == "sfs"
            and self.feature_selection.cv is None
        ):
            if self.feature_selection.allow_nongroup_inner_cv:
                self.feature_selection.cv = self.cv
            else:
                raise ValueError(
                    "Sequential Feature Selection (SFS) is enabled but "
                    "feature_selection.cv is not defined."
                )

        # 6. Validate Calibration CV (MANDATORY)
        if self.calibration.enabled and self.calibration.cv is None:
            raise ValueError(
                "Calibration is enabled but calibration.cv is not defined."
            )

        # 7. EA erasure aligns each test subject on its own samples, so it needs their
        # groups at predict time, which neither a search's inner scoring nor
        # calibration passes on (LEACE's projector needs none).
        if self.erasure.enabled and self.erasure.method != "leace":
            for name, used in (
                ("tuning", self.tuning.enabled),
                ("calibration", self.calibration.enabled),
            ):
                if used:
                    raise ValueError(
                        f"erasure method {self.erasure.method!r} cannot be combined "
                        f"with {name}: it aligns each test subject on its own "
                        f"samples, and {name} predicts without their groups. Use "
                        "method='leace' or turn it off."
                    )

        return self

"""
Decoding Experiment
===================
Main executor for decoding experiments.
"""

from __future__ import annotations

import atexit
import itertools
import logging
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .result import ExperimentResult

import joblib
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import (
    SequentialFeatureSelector,
    f_classif,
    f_regression,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.metadata_routing import get_routing_for_object
from sklearn.utils.multiclass import type_of_target

from coco_pipe.utils import get_environment_info

from ._constants import CLASSICAL_FAMILIES, GROUP_CV_STRATEGIES, RESULT_SCHEMA_VERSION
from ._diagnostics import unit_column
from ._engine import (
    _SafeSelectKBest,
    fit_and_score_fold,
)
from ._metrics import get_metric_spec
from ._splitters import get_cv_splitter
from .configs import ExperimentConfig
from .registry import (
    _get_val,
    get_estimator_cls,
    get_selector_capabilities,
    resolve_estimator_spec,
)
from .scalers import SubjectStandardScaler

logger = logging.getLogger(__name__)


def _merge_dict_grid(grid: dict[str, list], params: dict[str, Any]) -> dict[str, list]:
    """Turn keys such as ``lora__r`` into candidates for the dict parameter.

    Scikit-learn can only search over whole parameters, so the values given for
    the fields of one dict parameter are combined into a list of full dicts.
    """
    merged, fields = {}, {}
    for key, values in grid.items():
        name, _, field = key.partition("__")
        if field and isinstance(params.get(name), dict):
            fields.setdefault(name, {})[field] = values
        else:
            merged[key] = values
    for name, choices in fields.items():
        merged[name] = [
            {**params[name], **dict(zip(choices, combination, strict=True))}
            for combination in itertools.product(*choices.values())
        ]
    return merged


def _build_prep_steps(
    use_scaler: bool | str,
    reducer_cfg: Any,
    n_components: int | float | None,
) -> list[tuple[str, BaseEstimator]]:
    """Build fold-local scaler + optional PCA steps for a feature matrix or block."""
    steps: list[tuple[str, BaseEstimator]] = []
    if use_scaler:
        if use_scaler == "subject":
            steps.append(("scaler", SubjectStandardScaler()))
        else:
            steps.append(("scaler", StandardScaler()))
    if reducer_cfg is not None and reducer_cfg.method == "pca":
        steps.append(
            (
                "reducer",
                PCA(
                    n_components=n_components,
                    whiten=reducer_cfg.whiten,
                    svd_solver=reducer_cfg.svd_solver,
                    random_state=reducer_cfg.random_state,
                ),
            )
        )
    return steps


class Experiment:
    """
    Main executor for decoding experiments.

    Parameters
    ----------
    config : ExperimentConfig
        The complete configuration for the experiment.

    Examples
    --------
    >>> from coco_pipe.decoding import Experiment, ExperimentConfig
    >>> config = ExperimentConfig(
    ...     task="classification", models={"lr": {"kind": "classical"}}
    ... )
    >>> exp = Experiment(config)

    See Also
    --------
    ExperimentResult : Container for experiment outputs.
    get_cv_splitter : Factory for cross-validation splitters.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.results: dict[str, Any] = {}
        self.result_: ExperimentResult | None = None
        self._model_specs: dict[str, Any] = {}
        self._model_capabilities: dict[str, Any] = {}
        # Maps model name -> on-disk joblib path when ``low_memory`` offloading
        # is active. Populated during ``run`` and drained by rehydration before
        # the ExperimentResult is assembled.
        self._offloaded_results: dict[str, Path] = {}
        self._propagate_random_state()
        self._validate_config()

    def _validate_config(self):
        """Perform comprehensive runtime validation of the configuration."""
        task = self.config.task
        if self.config.tuning.enabled and not self.config.grids:
            logger.warning(
                "Hyperparameter tuning is enabled but no 'grids' are defined "
                "in the config."
            )

        if self.config.calibration.enabled and task != "classification":
            raise ValueError("calibration is only available for classification.")

        if task == "regression" and "stratified" in self.config.cv.strategy:
            raise ValueError(
                f"CV strategy '{self.config.cv.strategy}' is invalid "
                "for regression tasks."
            )

        # 1. Inner CV Grouping Validation (Leakage Guard)
        if self.config.cv.strategy in GROUP_CV_STRATEGIES:
            targets = []
            if self.config.tuning.enabled:
                targets.append(
                    (
                        "tuning.cv",
                        self.config.tuning.cv,
                        self.config.tuning.allow_nongroup_inner_cv,
                    )
                )
            fs = self.config.feature_selection
            if fs.enabled and fs.method == "sfs":
                targets.append(
                    ("feature_selection.cv", fs.cv, fs.allow_nongroup_inner_cv)
                )
            cal = self.config.calibration
            if cal.enabled:
                targets.append(("calibration.cv", cal.cv, cal.allow_nongroup_inner_cv))

            for name, cv_cfg, allowed in targets:
                if (
                    cv_cfg
                    and cv_cfg.strategy not in GROUP_CV_STRATEGIES
                    and not allowed
                ):
                    raise ValueError(
                        f"Outer CV strategy is group-based, but {name} strategy "
                        f"'{cv_cfg.strategy}' is not. This leads to data leakage. "
                        "Set allow_nongroup_inner_cv=True if this is intentional."
                    )

        # Validate FS scoring if explicitly set
        fs_scoring = self.config.feature_selection.scoring
        if fs_scoring and get_metric_spec(fs_scoring).task != task:
            raise ValueError(
                f"Feature selection scoring '{fs_scoring}' is incompatible with "
                f"task '{task}'."
            )

        for name, model_cfg in self.config.models.items():
            spec = resolve_estimator_spec(model_cfg)
            caps = spec.to_capabilities()
            self._model_specs[name] = spec
            self._model_capabilities[name] = caps
            if not caps.supports_task(task):
                raise ValueError(f"Model '{name}' does not support task '{task}'.")

            # 2. Metric Compatibility Check
            has_proba = (
                caps.has_response("predict_proba") or self.config.calibration.enabled
            )
            has_score = caps.has_response("decision_function")
            for metric in self.config.get_all_evaluation_metrics():
                m_spec = get_metric_spec(metric)
                if m_spec.task != task:
                    raise ValueError(
                        f"Metric '{metric}' is for {m_spec.task} but experiment task "
                        f"is {task}."
                    )
                if m_spec.response_method == "proba" and not has_proba:
                    raise ValueError(
                        f"Metric '{metric}' requires probabilities, but model "
                        f"'{name}' doesn't provide them (and calibration is disabled)."
                    )
                if m_spec.response_method == "proba_or_score" and not (
                    has_proba or has_score
                ):
                    raise ValueError(
                        f"Metric '{metric}' requires probabilities or decision scores, "
                        f"but model '{name}' provides neither."
                    )

    def _prepare_estimator(
        self,
        model_name: str,
        model_config: Any,
        *,
        feature_blocks: dict[str, list[int] | slice] | None = None,
    ) -> BaseEstimator:
        """Orchestrate the creation of the full Estimator Pipeline."""

        full_est = self._instantiate_model(model_name, model_config)
        spec = self._model_specs.get(model_name) or resolve_estimator_spec(model_config)
        steps = []

        # Tabular/embedding models (classical + 2D neural/MIL) support preprocessing
        allow_prep = spec.family in (CLASSICAL_FAMILIES | {"neural"}) and any(
            k in {"tabular_2d", "embedding_2d", "tabular", "embeddings"}
            for k in spec.input_kinds
        )
        # Temporal (sliding/generalizing) models already got erasure/reducer/feature
        # selection applied one level down: `full_est` above recursively built the
        # base estimator's own Pipeline via this same method (see the `"temporal"`
        # branch of `_instantiate_model`), where `allow_prep` was True. So a
        # `not allow_prep` here just means "already handled inside the wrapped base
        # estimator, not applicable to the outer wrapper" — not "unsupported".

        if self.config.erasure.enabled and allow_prep:
            from coco_pipe.transforms.subject_alignment import make_subject_transform

            steps.append(
                (
                    "erasure",
                    make_subject_transform(
                        self.config.erasure.method,
                        **self.config.erasure.params,
                    ),
                )
            )
        elif (
            self.config.erasure.enabled and not allow_prep and spec.family != "temporal"
        ):
            raise ValueError(
                "Fold-local erasure is only valid for classical 2-D inputs. "
                f"Model '{model_name}' uses {spec.input_kinds} data."
            )

        reducer_cfg = self.config.reducer
        if reducer_cfg.enabled and not allow_prep and spec.family != "temporal":
            raise ValueError(
                f"Fold-local reduction is only valid for classical 2D inputs. "
                f"Model '{model_name}' uses {spec.input_kinds} data."
            )
        if allow_prep and (self.config.use_scaler or reducer_cfg.enabled):
            if feature_blocks is not None:
                if self.config.use_scaler == "subject":
                    # a ColumnTransformer cannot pass groups to its scalers at predict
                    raise ValueError(
                        "use_scaler='subject' is not supported with feature_blocks."
                    )
                n_comp_cfg = reducer_cfg.n_components
                if isinstance(n_comp_cfg, dict) and (
                    unknown := sorted(set(n_comp_cfg) - set(feature_blocks))
                ):
                    raise ValueError(
                        f"reducer.n_components names unknown blocks {unknown}; "
                        f"the blocks are {list(feature_blocks)}."
                    )
                transformers = []
                for block_name, cols in feature_blocks.items():
                    if isinstance(n_comp_cfg, dict):
                        k = n_comp_cfg.get(block_name)
                        block_reducer = (
                            reducer_cfg
                            if reducer_cfg.enabled and k is not None
                            else None
                        )
                    else:
                        k = n_comp_cfg
                        block_reducer = reducer_cfg if reducer_cfg.enabled else None
                    if isinstance(k, int) and len(cols) <= k:
                        # a block no wider than its size enters unreduced
                        block_reducer = None
                    block_steps = _build_prep_steps(
                        self.config.use_scaler, block_reducer, k
                    )
                    transformers.append(
                        (
                            block_name,
                            Pipeline(block_steps) if block_steps else "passthrough",
                            cols,
                        )
                    )
                steps.append(("preprocess", ColumnTransformer(transformers)))
            else:
                if reducer_cfg.enabled and isinstance(reducer_cfg.n_components, dict):
                    raise ValueError(
                        "Per-block reducer.n_components dict requires feature_blocks."
                    )
                steps.extend(
                    _build_prep_steps(
                        self.config.use_scaler,
                        reducer_cfg if reducer_cfg.enabled else None,
                        reducer_cfg.n_components,
                    )
                )

        if self.config.feature_selection.enabled and allow_prep:
            fs_step = self._create_fs_step(full_est)
            if fs_step:
                steps.append(fs_step)
        elif (
            self.config.feature_selection.enabled
            and not allow_prep
            and spec.family != "temporal"
        ):
            raise ValueError(
                f"Feature selection is only valid for classical 2D tabular "
                f"inputs. Model '{model_name}' uses {spec.input_kinds} data."
            )

        steps.append(("clf", full_est))

        if (
            self.config.feature_selection.enabled
            and self.config.tuning.enabled
            and self.config.grids
        ):
            cachedir = mkdtemp()
            atexit.register(lambda: rmtree(cachedir, ignore_errors=True))
            est = Pipeline(steps, memory=cachedir)
        else:
            est = Pipeline(steps)

        if (
            self.config.tuning.enabled
            and self.config.grids
            and model_name in self.config.grids
        ):
            with config_context(enable_metadata_routing=True):
                routing = get_routing_for_object(full_est)
                needs_groups = any(
                    routing.consumes(method, ["groups"])
                    for method in ("predict", "predict_proba", "decision_function")
                )
            if needs_groups:
                # the search's scorer calls predict without groups: every score NaN
                raise ValueError(
                    f"Model '{model_name}' needs groups to predict (e.g. bags), which "
                    "the tuning scorer cannot pass: tuning it is not supported."
                )
            est = self._wrap_with_tuning(model_name, est)

        if self.config.calibration.enabled:
            from sklearn.calibration import CalibratedClassifierCV

            cal_cv = get_cv_splitter(self.config.calibration.cv, require_groups=False)
            est = CalibratedClassifierCV(
                estimator=est,
                method=self.config.calibration.method,
                cv=cal_cv,
                n_jobs=self.config.calibration.n_jobs or self.config.n_jobs,
            )
        return est

    def _propagate_random_state(self):
        """Ensure the global random state is distributed to all config sub-objects."""
        seed = self.config.random_state
        if seed is None:
            return

        self._inject_seed(self.config.cv, seed)
        self._inject_seed(self.config.feature_selection, seed + 1)
        self._inject_seed(self.config.tuning, seed + 2)
        self._inject_seed(self.config.calibration, seed + 3)
        self._inject_seed(self.config.reducer, seed + 4)
        self._inject_seed(self.config.temporal_alignment, seed + 4)

        # 2. Model seeds
        model_names = sorted(self.config.models.keys())
        from numpy.random import SeedSequence

        ss = SeedSequence(seed + 5)
        model_seeds = ss.spawn(len(model_names))
        for name, m_ss in zip(model_names, model_seeds, strict=False):
            self._inject_seed(self.config.models[name], int(m_ss.generate_state(1)[0]))

    @staticmethod
    def _has_explicit_random_state(cfg: Any) -> bool:
        """Return True when *cfg* carries an explicitly configured non-None seed."""
        if getattr(cfg, "random_state", None) is None:
            return False
        fields_set = getattr(cfg, "model_fields_set", None)
        if fields_set is None:
            return True
        return "random_state" in fields_set

    def _inject_seed(self, cfg: Any, seed: int):
        """Inject *seed* into *cfg* where ``random_state`` was not explicitly set."""
        if hasattr(cfg, "random_state") and not self._has_explicit_random_state(cfg):
            cfg.random_state = seed
        if (
            hasattr(cfg, "cv")
            and cfg.cv
            and hasattr(cfg.cv, "random_state")
            and not self._has_explicit_random_state(cfg.cv)
        ):
            cfg.cv.random_state = seed

        # Classical parameters dictionary
        if (
            getattr(cfg, "kind", None) == "classical"
            and hasattr(cfg, "params")
            and resolve_estimator_spec(cfg).supports_random_state
            and cfg.params.get("random_state") is None
        ):
            cfg.params["random_state"] = seed

        # Recursion into sub-components (backbone, head, base)
        for attr in ("backbone", "head", "base"):
            if hasattr(cfg, attr):
                self._inject_seed(getattr(cfg, attr), seed)

    def _instantiate_model(self, model_name: str, config: Any) -> BaseEstimator:
        """Create a concrete scikit-learn estimator instance from a model config."""
        # 1. Use the pre-resolved spec for explicit dispatch
        spec = self._model_specs.get(model_name) or resolve_estimator_spec(config)
        kind = _get_val(config, "kind", "classical")

        if kind == "frozen_backbone":
            from .foundation_models import FrozenBackboneTransformer

            backbone = _get_val(config, "backbone")
            head_config = _get_val(config, "head")
            transformer = FrozenBackboneTransformer(
                model_key=_get_val(backbone, "model_key"),
                backend=_get_val(backbone, "backend", "auto"),
                device=_get_val(_get_val(backbone, "device"), "device", "auto"),
                pooling=_get_val(backbone, "pooling", "mean"),
                sfreq=_get_val(backbone, "sfreq"),
                ch_names=_get_val(backbone, "ch_names"),
                cache_embeddings=_get_val(backbone, "cache_embeddings", True),
                backend_kwargs=_get_val(backbone, "backend_kwargs", {}),
            )
            head_spec = resolve_estimator_spec(head_config)
            head_cls = get_estimator_cls(head_spec.name)
            head = head_cls(**dict(_get_val(head_config, "params", {})))
            return Pipeline([("backbone", transformer), ("head", head)])

        if kind == "neural_finetune":
            from .foundation_models import FoundationClassifier

            trainer = _get_val(config, "trainer")
            trainer_payload = (
                trainer.model_dump()
                if hasattr(trainer, "model_dump")
                else dict(trainer or {})
            )
            device_cfg = _get_val(config, "device")
            device = _get_val(device_cfg, "device", "auto")
            lora = _get_val(config, "lora")
            lora_payload = (
                lora.model_dump() if hasattr(lora, "model_dump") else dict(lora or {})
            )
            checkpoints = _get_val(config, "checkpoints")
            checkpoint_payload = (
                checkpoints.model_dump()
                if hasattr(checkpoints, "model_dump")
                else dict(checkpoints or {})
            )
            return FoundationClassifier(
                model_key=_get_val(config, "model_key"),
                backend=_get_val(config, "backend", "auto"),
                train_mode=_get_val(config, "train_mode", "full"),
                device=device,
                n_outputs=_get_val(config, "n_outputs"),
                sfreq=_get_val(config, "sfreq"),
                ch_names=_get_val(config, "ch_names"),
                trainer=trainer_payload,
                lora=lora_payload,
                backend_kwargs=_get_val(config, "backend_kwargs", {}),
                checkpoints=checkpoint_payload,
                class_weight=_get_val(config, "class_weight", "balanced"),
                random_state=self.config.random_state or 42,
            )

        if spec.family in CLASSICAL_FAMILIES:
            est_cls = get_estimator_cls(spec.name)
            if hasattr(config, "params"):
                params = dict(config.params)
            else:
                params = config.model_dump(exclude={"method", "kind"})
            try:
                return est_cls(**params)
            except Exception as e:
                raise ValueError(
                    f"Failed to instantiate model '{model_name}': {e}"
                ) from e

        if spec.family == "temporal":
            # wrapper is 'sliding' or 'generalizing'
            wrapper = _get_val(config, "wrapper")
            method = (
                "SlidingEstimator" if wrapper == "sliding" else "GeneralizingEstimator"
            )
            est_cls = get_estimator_cls(method)

            params = config.model_dump(exclude={"kind", "wrapper", "base"})

            params["base_estimator"] = self._prepare_estimator(
                f"{model_name}_base", _get_val(config, "base")
            )
            try:
                return est_cls(**params)
            except Exception as e:
                raise ValueError(
                    f"Failed to instantiate model '{model_name}': {e}"
                ) from e

        # Fallback for other registry-based estimators (including custom neural/MIL)
        est_cls = get_estimator_cls(spec.name)
        if hasattr(config, "params") and isinstance(config.params, dict):
            params = dict(config.params)
        else:
            params = config.model_dump(exclude={"method", "kind"})

        if "base_estimator" in params:
            params["base_estimator"] = self._prepare_estimator(
                f"{model_name}_base", _get_val(config, "base")
            )
        return est_cls(**params)

    def _create_fs_step(self, estimator: BaseEstimator) -> tuple | None:
        """Create a feature selection step compatible with the chosen model."""
        fs_conf = self.config.feature_selection
        if fs_conf.method == "k_best":
            score_func = (
                f_classif if self.config.task == "classification" else f_regression
            )
            return (
                "fs",
                _SafeSelectKBest(
                    score_func=score_func,
                    k=fs_conf.n_features or "all",
                ),
            )
        if fs_conf.method == "sfs":
            cv = get_cv_splitter(fs_conf.cv, require_groups=False)
            scoring = (
                fs_conf.scoring or self.config.tuning.scoring or self.config.metrics[0]
            )
            n_to_select = fs_conf.n_features
            if n_to_select is None and fs_conf.tol is not None:
                n_to_select = "auto"
            sfs = SequentialFeatureSelector(
                estimator=clone(estimator),
                n_features_to_select=n_to_select,
                tol=fs_conf.tol,
                direction=fs_conf.direction,
                cv=cv,
                scoring=scoring,
                n_jobs=self.config.n_jobs,
            )
            return ("fs", sfs)
        return None

    def _wrap_with_tuning(self, name: str, estimator: BaseEstimator) -> BaseEstimator:
        """Wrap an estimator with hyperparameter search (GridSearch/RandomSearch)."""
        from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

        grid = _merge_dict_grid(
            self.config.grids[name], estimator.named_steps["clf"].get_params(deep=False)
        )
        mapped = {k if "__" in k else f"clf__{k}": v for k, v in grid.items()}
        valid = estimator.get_params(deep=True)
        invals = [k for k in mapped if k not in valid]
        if invals:
            raise ValueError(f"Invalid tuning keys for '{name}': {invals}")
        cv = get_cv_splitter(self.config.tuning.cv, require_groups=False)
        kwargs = {
            "estimator": estimator,
            "cv": cv,
            "scoring": self.config.tuning.scoring or self.config.metrics[0],
            "n_jobs": self.config.tuning.n_jobs,
            "refit": True,
        }
        if self.config.tuning.search_type == "grid":
            return GridSearchCV(param_grid=mapped, **kwargs)
        return RandomizedSearchCV(
            param_distributions=mapped,
            n_iter=self.config.tuning.n_iter,
            random_state=self.config.tuning.random_state,
            **kwargs,
        )

    def _offload_result(self, name: str, offload_dir: Path) -> None:
        """Spill one model's CV results to disk to free host memory.

        Only successful result payloads are offloaded; failure sentinels are
        tiny and are kept resident so the final assembly can report them
        directly. The in-memory slot is set to ``None`` and the on-disk path is
        recorded in ``self._offloaded_results`` for later rehydration.
        """
        payload = self.results.get(name)
        if not isinstance(payload, dict) or "error" in payload:
            return
        path = offload_dir / f"model_{len(self._offloaded_results)}.joblib"
        joblib.dump(payload, path)
        self._offloaded_results[name] = path
        self.results[name] = None

    def _rehydrate_results(self) -> None:
        """Load every offloaded model payload back into ``self.results``."""
        for name, path in self._offloaded_results.items():
            self.results[name] = joblib.load(path)
        self._offloaded_results.clear()

    def run(
        self,
        X: np.ndarray,
        y: pd.Series | np.ndarray,
        groups: pd.Series | np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
        sample_ids: Sequence[Any] | None = None,
        sample_metadata: pd.DataFrame | dict[str, Sequence[Any]] | None = None,
        observation_level: str = "sample",
        inferential_unit: str | None = None,
        time_axis: Sequence[Any] | None = None,
        sample_weight: np.ndarray | None = None,
        feature_blocks: Sequence[Any]
        | Mapping[str, Sequence[int] | slice]
        | None = None,
        X_extra: np.ndarray | Any | None = None,
    ) -> ExperimentResult:
        """
        Execute the complete decoding experiment pipeline.

        This method orchestrates the full scientific workflow:
        1. Resolves and validates data hierarchy (metadata, groups, sample IDs).
        2. Aligns temporal dimensions and feature names.
        3. Performs model-by-model evaluation using stratified/grouped cross-validation.
        4. Aggregates results into a unified ExperimentResult object.
        5. Performs statistical assessment (permutations/bootstrapping) if enabled.

        Parameters
        ----------
        X : np.ndarray or DataContainer
            The input data. Can be 2D (samples x features) or 3D temporal
            (samples x sensors x time). When a :class:`~coco_pipe.io.DataContainer`
            is provided, ``coords["feature_block"]`` supplies default
            *feature_blocks* and ``coords[cv.fold_col]`` supplies predefined
            outer folds without needing ``sample_metadata``.
        y : Union[pd.Series, np.ndarray]
            The target labels or values.
        groups : Union[pd.Series, np.ndarray], optional
            Grouping labels for grouped cross-validation (e.g., subject IDs).
        feature_names : Sequence[str], optional
            Human-readable names for features. Auto-generated if None.
        sample_ids : Sequence[Any], optional
            Unique identifiers for each sample. Auto-generated if None.
        sample_metadata : Union[pd.DataFrame, Dict], optional
            Additional scientific context for each sample (BIDS-like).
        observation_level : str, default='sample'
            Level of the input rows ('sample' or 'epoch').
        inferential_unit : str, optional
            The level of statistical independence ('sample' or 'subject').
        time_axis : Sequence[Any], optional
            Scientific time points for 3D temporal data.
        sample_weight : np.ndarray, optional
            Per-sample weights aligned to ``X``.
        feature_blocks : Sequence or Mapping, optional
            Per-feature block labels (length ``X.shape[1]``) or a mapping from
            block name to column indices/slices for per-block preprocessing.
        X_extra : np.ndarray or DataContainer, optional
            Extra observations scored by each outer fold's fitted estimator
            before teardown; retrieve via
            :meth:`ExperimentResult.get_extra_predictions`.

        Returns
        -------
        ExperimentResult
            A container holding all raw results, metrics, and diagnostics.

        Raises
        ------
        ValueError
            If input lengths mismatch, data is empty, or configuration
            is scientifically invalid (e.g. regression with stratification).

        Examples
        --------
        >>> from coco_pipe.decoding import Experiment, ExperimentConfig
        >>> config = ExperimentConfig(
        ...     task="classification", models={"lr": {"kind": "classical"}}
        ... )
        >>> result = Experiment(config).run(X, y)

        See Also
        --------
        ExperimentResult.get_predictions : Tidy prediction accessor.
        """
        start_time = time.time()
        logger.info(f"Starting Experiment: Task={self.config.task}")
        container_coords: Mapping[str, Any] | None = None
        if hasattr(X, "X") and hasattr(X, "coords"):
            container_coords = X.coords
            if feature_blocks is None and "feature_block" in container_coords:
                feature_blocks = container_coords["feature_block"]
            X = X.X
        X, y = np.asarray(X), np.asarray(y)
        if len(X) == 0:
            raise ValueError("X is empty.")
        if len(y) != len(X):
            raise ValueError("Length mismatch between X and y.")
        if X_extra is not None:
            if hasattr(X_extra, "X"):
                X_extra = X_extra.X
            X_extra = np.asarray(X_extra)
            if len(X_extra) == 0:
                raise ValueError("X_extra is empty.")
            if X_extra.ndim != X.ndim or X_extra.shape[1:] != X.shape[1:]:
                raise ValueError(
                    f"X_extra feature shape {X_extra.shape[1:]} does not match "
                    f"X feature shape {X.shape[1:]}."
                )
        if sample_weight is not None:
            if self.config.sample_weight is not None:
                raise ValueError(
                    "Pass sample_weight to run() or set "
                    "ExperimentConfig.sample_weight, not both."
                )
            sample_weight = np.asarray(sample_weight, dtype=float)
            if len(sample_weight) != len(X):
                raise ValueError(
                    f"sample_weight length {len(sample_weight)} != X length {len(X)}."
                )
        else:
            # computed in each fold
            sample_weight = self.config.sample_weight

        # 1. Scientific Guard: Double-Normalization Warning
        if self.config.use_scaler and X.ndim == 2:
            # Simple heuristic: if means are near 0 and stds are near 1, warn.
            means = np.nanmean(X, axis=0)
            stds = np.nanstd(X, axis=0)
            if np.all(np.abs(means) < 1e-3) and np.all(np.abs(stds - 1.0) < 1e-2):
                logger.warning(
                    "Input data X appears to be already normalized "
                    "(means ~0, stds ~1). Enabling 'use_scaler' will "
                    "result in redundant double-normalization."
                )

        self._feature_names = self._resolve_feature_names(X, feature_names)
        resolved_blocks = self._resolve_feature_blocks(X, feature_blocks)
        # The blocks' ColumnTransformer (scaling or PCA) emits its columns block by
        # block, so the model's features (importances, selection) are named in that
        # order; without it the model sees the columns as given.
        self._model_feature_names = (
            [self._feature_names[i] for cols in resolved_blocks.values() for i in cols]
            if resolved_blocks
            and (self.config.use_scaler or self.config.reducer.enabled)
            else list(self._feature_names)
        )
        self._sample_ids = self._resolve_sample_ids(len(X), sample_ids)
        if observation_level not in {"sample", "epoch"}:
            raise ValueError("observation_level must be 'sample' or 'epoch'.")
        self._observation_level = observation_level
        self._sample_metadata, groups = self._resolve_metadata_and_groups(
            len(X), sample_metadata, groups, container_coords=container_coords
        )

        # 3. Resolve Inferential Unit (Level of statistical independence)
        if inferential_unit is not None:
            self._inferential_unit = inferential_unit
        elif (
            observation_level == "epoch" and "Subject" in self._sample_metadata.columns
        ):
            self._inferential_unit = "subject"
        else:
            self._inferential_unit = "sample"

        # 4. Resolve Time Axis
        if X.ndim == 3:
            if time_axis is None:
                self._time_axis = np.arange(X.shape[-1])
            else:
                self._time_axis = np.asarray(time_axis)
                if len(self._time_axis) != X.shape[-1]:
                    raise ValueError(
                        f"time_axis length mismatch: {len(self._time_axis)} vs "
                        f"{X.shape[-1]}"
                    )
        else:
            self._time_axis = np.asarray(time_axis) if time_axis is not None else None

        # 5. Input Rank Capability Guard
        rank = "3d_temporal" if X.ndim == 3 else "2d"

        if self.config.temporal_alignment.enabled:
            if X.ndim != 3:
                raise ValueError(
                    "Temporal alignment requires a 3-D "
                    "(observation, feature, time) input."
                )
            if groups is None:
                raise ValueError("Temporal alignment requires participant groups.")
            if self.config.temporal_alignment.n_components > X.shape[1]:
                raise ValueError(
                    "temporal_alignment.n_components exceeds the input feature "
                    "count: "
                    f"{self.config.temporal_alignment.n_components} > {X.shape[1]}."
                )

        # 6. Group Validation: Early check before entering model loop
        if groups is None:
            from ._constants import GROUP_CV_STRATEGIES

            cv_configs = [self.config.cv]
            if self.config.tuning.enabled and self.config.tuning.cv:
                cv_configs.append(self.config.tuning.cv)
            if (
                self.config.feature_selection.enabled
                and self.config.feature_selection.cv
            ):
                cv_configs.append(self.config.feature_selection.cv)
            if self.config.calibration.enabled and self.config.calibration.cv:
                cv_configs.append(self.config.calibration.cv)

            for cv_conf in cv_configs:
                if cv_conf.strategy in GROUP_CV_STRATEGIES:
                    raise ValueError(
                        f"Strategy '{cv_conf.strategy}' requires groups, but none "
                        "were provided."
                    )

        for name, caps in self._model_capabilities.items():
            if rank not in caps.input_ranks:
                raise ValueError(f"Model '{name}' doesn't support rank '{rank}'.")
        if self.config.feature_selection.enabled:
            sel = get_selector_capabilities(self.config.feature_selection.method)
            for name, spec in self._model_specs.items():
                # Temporal (sliding/generalizing) models apply feature selection
                # one level down, inside the per-timepoint base-classifier
                # pipeline built by `_prepare_estimator`'s "temporal" branch -
                # exactly like `reducer`/`erasure` already do. What the selector
                # actually sees there is always a 2-D per-timepoint slice, never
                # the raw 3-D temporal array, so that is what its capability
                # must be checked against, not the raw input rank.
                effective_rank = "2d" if spec.family == "temporal" else rank
                if effective_rank not in sel.input_ranks:
                    raise ValueError(
                        f"FS method '{sel.method}' doesn't support rank "
                        f"'{effective_rank}' (required by model '{name}')."
                    )
        if self.config.task == "classification" and type_of_target(y) == "continuous":
            raise ValueError("Task is 'classification' but target is 'continuous'.")

        # When low_memory is on, each finished model's results are spilled to a
        # scratch directory so only the currently-fitting model's payload stays
        # resident. The directory is removed once results are rehydrated below.
        offload_dir: Path | None = None
        if self.config.low_memory:
            offload_dir = Path(mkdtemp(prefix="coco_lowmem_"))

        try:
            for name, cfg in self.config.models.items():
                label = getattr(cfg, "method", getattr(cfg, "kind", "Unknown"))
                logger.info(f"Evaluating Model: {name} ({label})")
                try:
                    # 1. Resolve Spec & Capabilities
                    from .registry import resolve_estimator_spec

                    spec = resolve_estimator_spec(cfg)

                    # 2. Parallelism Safety
                    is_fm = spec.family in {"foundation", "neural"}
                    model_n_jobs = 1 if is_fm else self.config.n_jobs

                    est = self._prepare_estimator(
                        name, cfg, feature_blocks=resolved_blocks
                    )
                    self.results[name] = self._cross_validate(
                        est,
                        X,
                        y,
                        groups,
                        self._sample_ids,
                        self._sample_metadata,
                        n_jobs=model_n_jobs,
                        spec=spec,
                        model_name=name,
                        sample_weight=sample_weight,
                        X_extra=X_extra,
                    )
                    if offload_dir is not None:
                        self._offload_result(name, offload_dir)
                except Exception as e:
                    logger.error(f"Failed model '{name}': {e}", exc_info=True)
                    self.results[name] = {"error": str(e), "status": "failed"}

            if offload_dir is not None:
                self._rehydrate_results()
        finally:
            if offload_dir is not None:
                rmtree(offload_dir, ignore_errors=True)

        logger.info(f"Experiment Completed in {time.time() - start_time:.2f}s")
        from .result import ExperimentResult

        res_obj = ExperimentResult(
            self.results,
            config=self.config.model_dump(),
            meta=self._build_result_meta(X, self._time_axis),
        )

        if self.config.statistical_assessment.enabled:
            import coco_pipe.decoding.stats as stats

            assessment = stats.run_statistical_assessment(
                res_obj,
                self.config,
                X,
                y,
                groups,
                self._sample_ids,
                # Each permutation re-runs run() with this metadata; without
                # Subject/Session (no groups or metadata given) it must not be
                # passed, or run() rejects it as incomplete.
                self._sample_metadata
                if {"Subject", "Session"} <= set(self._sample_metadata.columns)
                else None,
                self._feature_names,
                self._time_axis,
                self._observation_level,
                self._inferential_unit,
                # the caller's weights; ExperimentConfig.sample_weight goes with
                # the config each permutation copies
                sample_weight=None if isinstance(sample_weight, str) else sample_weight,
            )
            res_obj.meta["statistical_assessment"] = assessment["meta"]
            for m_name, m_res in res_obj.raw.items():
                if "error" in m_res:
                    continue
                m_res["statistical_assessment"] = [
                    r for r in assessment["rows"] if r.get("Model") == m_name
                ]
                if m_name in assessment["nulls"]:
                    m_res["statistical_nulls"] = assessment["nulls"][m_name]
        return res_obj

    def _cross_validate(
        self,
        estimator: BaseEstimator,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None,
        sample_ids: np.ndarray,
        sample_metadata: pd.DataFrame,
        n_jobs: int = 1,
        spec: Any | None = None,
        model_name: str | None = None,
        sample_weight: np.ndarray | None = None,
        X_extra: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Perform parallel cross-validation for a single estimator."""
        test_fold = None
        if self.config.cv.strategy == "predefined":
            fold_col = self.config.cv.fold_col or "fold"
            test_fold = sample_metadata[fold_col].to_numpy()
        cv = get_cv_splitter(self.config.cv, groups=groups, y=y, test_fold=test_fold)
        if test_fold is not None and groups is not None:
            # a group's rows in two folds would leak between training and test
            folds = pd.Series(test_fold).astype(str)
            spans = folds.groupby(np.asarray(groups)).nunique()
            if (spans > 1).any():
                split = list(spans.index[spans > 1][:3])
                raise ValueError(
                    f"Predefined folds split groups across folds (e.g. {split}): "
                    "give each group one fold."
                )
        splits = (
            list(cv.split(X, y))
            if self.config.cv.strategy == "predefined"
            else list(cv.split(X, y, groups))
        )

        for train_idx, test_idx in splits:
            _validate_fold_integrity(
                y[train_idx], y[test_idx], spec.task, self.config.metrics
            )

        est = clone(estimator)

        inferential_col = unit_column(self._inferential_unit)
        if inferential_col in {"SampleID", "Group"}:
            inferential_col = None
        erasure_col = (
            self.config.erasure.condition_column
            if self.config.erasure.enabled
            else None
        )
        meta_cols = (
            list(
                dict.fromkeys(
                    c
                    for c in (
                        self.config.statistical_assessment.custom_unit_column,
                        self.config.cv.score_by,
                        self.config.cv.group_key,
                        inferential_col,
                        erasure_col,
                    )
                    if c is not None and c in sample_metadata
                )
            )
            if sample_metadata is not None
            else []
        )
        meta_dict = (
            {col: sample_metadata[col].to_numpy() for col in meta_cols}
            if meta_cols
            else None
        )

        fold_kwargs = {
            "metrics": self.config.get_all_evaluation_metrics(),
            "feature_selection_config": self.config.feature_selection,
            "calibration_config": self.config.calibration,
            "spec": spec,
            "temporal_alignment_config": self.config.temporal_alignment,
            "tuning_config": self.config.tuning,
            "feature_names": self._model_feature_names,
            "search_enabled": (
                self.config.tuning.enabled
                and self.config.grids is not None
                and model_name in self.config.grids
            ),
            "force_serial": (n_jobs == 1),
            "sample_weight": sample_weight,
            "score_by": self.config.cv.score_by,
            "erasure_condition_column": erasure_col,
            "keep_test_embeddings": self.config.keep_test_embeddings,
            "return_estimator": self.config.return_estimator,
            "X_extra": X_extra,
        }

        # 4. Execute CV (skip joblib wrapper when serial for low-latency in-memory runs)
        tasks = (
            joblib.delayed(fit_and_score_fold)(
                clone(est),
                X,
                y,
                groups,
                sample_ids,
                meta_dict,
                train_idx,
                test_idx,
                **fold_kwargs,
            )
            for train_idx, test_idx in splits
        )
        if n_jobs == 1:
            results = [fn(*args, **kwargs) for fn, args, kwargs in tasks]
        else:
            results = joblib.Parallel(n_jobs=n_jobs, verbose=self.config.verbose)(tasks)

        fold_scores = defaultdict(list)
        f_idx, f_preds, f_est, f_imps, f_meta, f_diags = [], [], [], [], [], []
        for res in results:
            f_idx.append(res["test_idx"])
            f_preds.append(res["preds"])
            if "estimator" in res:
                f_est.append(res["estimator"])
            f_imps.append(res["importance"])
            f_meta.append(res.get("metadata", {}))
            f_diags.append(res.get("diagnostics", {}))
            for m, s in res["scores"].items():
                fold_scores[m].append(s)

        metrics = {}
        for m, s in fold_scores.items():
            if np.isnan(s).any():
                logger.warning(
                    f"NaN score detected in one or more folds for metric '{m}'. "
                    "This usually indicates a model failure or degenerate test fold."
                )
            metrics[m] = {"mean": np.nanmean(s), "std": np.nanstd(s), "folds": s}
        valid_imps = [f for f in f_imps if f is not None]
        agg_imp = None
        if valid_imps and all(imp.shape == valid_imps[0].shape for imp in valid_imps):
            stack = np.vstack(valid_imps)
            agg_imp = {
                "mean": np.mean(stack, axis=0),
                "std": np.std(stack, axis=0),
                "raw": stack,
                "feature_names": self._model_feature_names
                if len(self._model_feature_names) == stack.shape[1]
                else [f"feature_{idx}" for idx in range(stack.shape[1])],
            }

        out = {
            "status": "success",
            "metrics": metrics,
            "predictions": f_preds,
            "indices": f_idx,
            "importances": agg_imp,
            "metadata": f_meta,
            "diagnostics": f_diags,
        }
        if f_est:
            out["estimators"] = f_est
        return out

    @staticmethod
    def _resolve_sample_ids(n: int, ids: Sequence[Any] | None) -> np.ndarray:
        """Ensure sample IDs are provided and have correct length."""
        if ids is None:
            return np.arange(n)
        ids = np.asarray(ids)
        if len(ids) != n:
            raise ValueError(f"sample_ids length mismatch: {len(ids)} vs {n}")
        if len(pd.unique(ids)) != n:
            raise ValueError("sample_ids must be unique.")
        return ids

    def _resolve_metadata_and_groups(
        self,
        n: int,
        meta_in: pd.DataFrame | dict[str, Sequence[Any]] | None,
        groups_in: np.ndarray | None,
        container_coords: Mapping[str, Any] | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray | None]:
        """Validate metadata and extract cross-validation groups if required."""
        # 1. Standardize Metadata to DataFrame
        meta_was_provided = meta_in is not None
        if not meta_was_provided:
            meta = pd.DataFrame(index=range(n))
        else:
            meta = pd.DataFrame(meta_in).reset_index(drop=True)
            meta.columns = [str(c).capitalize() for c in meta.columns]
            # Capitalization must be idempotent: when already-resolved metadata is
            # passed back through ``run()`` (e.g. the permutation null re-runs the
            # experiment), the previously injected lowercase ``group_key`` column
            # capitalizes onto the original group column, creating a duplicate name
            # whose ``.values`` is 2-D and corrupts downstream prediction frames.
            meta = meta.loc[:, ~meta.columns.duplicated()]
            if len(meta) != n:
                raise ValueError(f"sample_metadata length mismatch: {len(meta)} vs {n}")

        # 2. Scientific Guard: Metadata Requirements
        # We must track subject and session to ensure independent validation
        # and prevent pseudoreplication, especially for epoch-level data.
        #
        # Convenience: when the caller passes ``groups`` but *no*
        # ``sample_metadata`` at all, treat ``groups`` as ``Subject`` and
        # synthesise a default ``Session`` ("01"). This is the common case
        # for group-k-fold over subjects. If the caller explicitly passed
        # ``sample_metadata``, we still require it to be complete —
        # silently filling in Session would mask user mistakes.
        if not meta_was_provided and groups_in is not None:
            meta["Subject"] = np.asarray(groups_in)
            meta["Session"] = "01"

        if meta_was_provided:
            missing = [c for c in ["Subject", "Session"] if c not in meta.columns]
            if missing:
                raise ValueError(
                    f"sample_metadata must include Subject and Session for "
                    f"proper independence tracking. Missing: {missing}. "
                    "Tip: omit ``sample_metadata`` entirely and pass ``groups=`` "
                    "to ``run()`` — Subject and Session will be auto-populated."
                )

        # 2. Resolve Groups
        gv = None
        key = self.config.cv.group_key
        has_grouped_cv = (
            self.config.cv.strategy in GROUP_CV_STRATEGIES
            or (
                self.config.tuning.enabled
                and self.config.tuning.cv.strategy in GROUP_CV_STRATEGIES
            )
            or (
                self.config.calibration.enabled
                and self.config.calibration.cv.strategy in GROUP_CV_STRATEGIES
            )
        )

        # Case A: Explicit groups array provided
        if groups_in is not None:
            gv = np.asarray(groups_in)
            if len(gv) != n:
                raise ValueError(f"groups length mismatch: {len(gv)} vs {n}")
            if key is not None:
                meta[key] = gv

        # Case B: Extract from metadata using group_key
        elif key is not None:
            if key not in meta.columns:
                raise ValueError(f"group_key '{key}' not found in sample_metadata.")
            gv = meta[key].to_numpy()

        if self.config.cv.strategy == "predefined":
            fold_col = self.config.cv.fold_col or "fold"
            if fold_col not in meta.columns:
                if fold_col.capitalize() in meta.columns:
                    meta[fold_col] = meta[fold_col.capitalize()]
                elif container_coords is not None and fold_col in container_coords:
                    fold_vals = np.asarray(container_coords[fold_col])
                    if len(fold_vals) != n:
                        raise ValueError(
                            f"Coordinate '{fold_col}' length mismatch: "
                            f"{len(fold_vals)} vs {n}."
                        )
                    meta[fold_col] = fold_vals
                else:
                    raise ValueError(
                        f"fold_col '{fold_col}' not found in sample_metadata or "
                        "DataContainer.coords for strategy='predefined'."
                    )

        score_by = self.config.cv.score_by
        if score_by is not None and score_by not in meta.columns:
            # metadata columns were capitalized above; keep the configured name too
            if score_by.capitalize() not in meta.columns:
                raise ValueError(f"score_by '{score_by}' not found in sample_metadata.")
            meta[score_by] = meta[score_by.capitalize()]

        condition = self.config.erasure.condition_column
        if (
            self.config.erasure.enabled
            and condition is not None
            and condition not in meta.columns
        ):
            if condition.capitalize() not in meta.columns:
                raise ValueError(
                    f"erasure condition_column '{condition}' not found in "
                    "sample_metadata."
                )
            meta[condition] = meta[condition.capitalize()]

        custom_unit = self.config.statistical_assessment.custom_unit_column
        if (
            custom_unit is not None
            and custom_unit not in meta.columns
            and custom_unit.capitalize() in meta.columns
        ):
            meta[custom_unit] = meta[custom_unit.capitalize()]

        # Validation: Grouped strategies with only 1 group will fail in sklearn
        if has_grouped_cv:
            if gv is None:
                raise ValueError(
                    f"CV strategy '{self.config.cv.strategy}' requires groups "
                    "via 'groups' parameter or 'group_key' in config."
                )
            unique_groups = len(pd.unique(gv))
            if unique_groups < 2:
                raise ValueError(
                    f"Grouped CV requires at least 2 unique groups, but found "
                    f"only {unique_groups}. Check your sample_metadata or "
                    "groups array."
                )
        return meta, gv

    def _build_result_meta(
        self, X: np.ndarray, t_axis: np.ndarray | None
    ) -> dict[str, Any]:
        meta = get_environment_info()
        meta.update(
            {
                "tag": self.config.tag,
                "task": self.config.task,
                "n_samples": int(X.shape[0]),
                "n_features": int(X.shape[1]) if X.ndim > 1 else 1,
                "observation_level": self._observation_level,
                "inferential_unit": self._inferential_unit,
                "sample_metadata_columns": self._sample_metadata.columns.tolist(),
                "run_manifest": {
                    "schema_version": RESULT_SCHEMA_VERSION,
                    "model_names": list(self.config.models),
                    "cv_strategy": self.config.cv.strategy,
                    "metrics": self.config.get_all_evaluation_metrics(),
                },
                "hardware_provenance": {"n_jobs": self.config.n_jobs},
                "capabilities": self._capability_payload(),
            }
        )
        if t_axis is not None:
            meta["time_axis"] = t_axis.tolist()
        return meta

    def _capability_payload(self) -> dict[str, Any]:
        sels = {}
        if self.config.feature_selection.enabled:
            sels[self.config.feature_selection.method] = get_selector_capabilities(
                self.config.feature_selection.method
            ).to_dict()
        return {
            "models": {n: c.to_dict() for n, c in self._model_capabilities.items()},
            "estimator_specs": {n: s.to_dict() for n, s in self._model_specs.items()},
            "feature_selectors": sels,
            "metrics": {
                m: {
                    "task": get_metric_spec(m).task,
                    "response_method": get_metric_spec(m).response_method,
                    "family": get_metric_spec(m).family,
                }
                for m in self.config.get_all_evaluation_metrics()
            },
        }

    def _resolve_feature_names(
        self, X: np.ndarray, names: Sequence[str] | None
    ) -> list[str]:
        exp = 1 if X.ndim < 2 else X.shape[1]
        if names is not None:
            if len(names) != exp:
                raise ValueError(
                    f"feature_names length mismatch: {len(names)} vs {exp}"
                )
            return [str(n) for n in names]
        return (
            ["feature_0"]
            if X.ndim < 2
            else [f"feature_{idx}" for idx in range(X.shape[1])]
        )

    @staticmethod
    def _resolve_feature_blocks(
        X: np.ndarray,
        feature_blocks: Sequence[Any] | Mapping[str, Sequence[int] | slice] | None,
    ) -> dict[str, list[int]] | None:
        if feature_blocks is None:
            return None
        if X.ndim != 2:
            raise ValueError("feature_blocks requires a 2D feature matrix X.")
        if isinstance(feature_blocks, Mapping):
            columns = np.arange(X.shape[1])
            blocks = {
                str(k): columns[v].tolist() if isinstance(v, slice) else list(v)
                for k, v in feature_blocks.items()
            }
            # a column outside every block would be dropped silently
            covered = sorted(int(i) for cols in blocks.values() for i in cols)
            if covered != list(range(X.shape[1])):
                raise ValueError("feature_blocks must cover every column of X once.")
            return blocks
        labels = np.asarray(feature_blocks)
        if len(labels) != X.shape[1]:
            raise ValueError(
                f"feature_blocks length mismatch: {len(labels)} vs {X.shape[1]}"
            )
        blocks: dict[str, list[int]] = {}
        for idx, label in enumerate(labels):
            blocks.setdefault(str(label), []).append(idx)
        return blocks


def _validate_fold_integrity(
    y_train: np.ndarray, y_test: np.ndarray, tasks: tuple, metrics: Sequence[str]
) -> None:
    """Check if CV folds are degenerate before fitting."""
    if y_train.size == 0 or y_test.size == 0:
        raise ValueError("Empty fold detected.")

    if np.min(y_train) == np.max(y_train):
        raise ValueError(
            f"Degenerate Train Fold: Only one value found ({y_train[0]}). "
            "Scoring metrics are undefined for constant targets."
        )

    if "classification" in tasks and np.min(y_test) == np.max(y_test):
        # Label metrics (accuracy, F1, ...) are defined on one class; metrics on
        # scores or probabilities (ROC-AUC, average precision, ...) are not.
        need_both = [
            m for m in metrics if get_metric_spec(m).response_method != "predict"
        ]
        if need_both:
            raise ValueError(
                f"Degenerate Test Fold: only one class ({y_test[0]}), but "
                f"{need_both} need both classes in every test fold."
            )

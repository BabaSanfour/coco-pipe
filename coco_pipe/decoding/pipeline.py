"""Study-agnostic per-unit runner and sweep orchestration for decoding.

Mirrors :mod:`coco_pipe.dim_reduction.pipeline`: a study enumerates the
independent decoding units of a sweep (one :class:`DecodingUnit` each). Two
layers live here and are deliberately free of any report/visualization imports
(reports are built study-side from the saved sweep artifacts):

* :func:`run_decoding_unit` owns the per-unit lifecycle — resume, run, save
  (run-table Parquet parts, plus ``result.joblib`` in ``full`` mode), and
  record extraction;
* :func:`execute_decoding_sweep` runs many units (optionally in parallel via
  :func:`coco_pipe.utils.run_task_batch`), merges per-fit parts once into
  run-level Parquet tables (``predictions.parquet``, ``folds.parquet``,
  ``importances.parquet``, and ``stats.parquet``), and persists one flat result
  table plus a resumable ``runs/`` inventory (``sweep_runs.json`` +
  ``run_summary.json`` + ``leaderboard.json``) and a run-status marker.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml

from coco_pipe.io import read_json, write_json
from coco_pipe.io._serialization import atomic_path
from coco_pipe.utils import resolve_n_jobs, run_task_batch, stable_hash

from ._constants import (
    CONFIG_SNAPSHOT_FILENAME,
    FAILURES_FILENAME,
    FOLDS_FILENAME,
    IMPORTANCES_FILENAME,
    LEADERBOARD_FILENAME,
    PARTS_DIRNAME,
    PREDICTIONS_FILENAME,
    RESULTS_FILENAME,
    RUN_SUMMARY_FILENAME,
    RUNS_DIRNAME,
    STATS_FILENAME,
    SWEEP_RUNS_FILENAME,
)
from ._splitters import resolve_effective_n_splits
from .configs import ExperimentConfig
from .experiment import Experiment
from .persistence import (
    completed_for_config,
    config_hash,
    data_digest,
    load_completed_result_records,
    redact_sensitive,
    stamp_primary_metric,
    write_run_status,
)
from .result import ExperimentResult

LOGGER = logging.getLogger(__name__)

PrimaryMask = Callable[[pd.DataFrame], "pd.Series"]
SaveMode = Literal["tables", "full"]

_TABLE_FILENAMES: dict[str, str] = {
    "predictions": PREDICTIONS_FILENAME,
    "folds": FOLDS_FILENAME,
    "importances": IMPORTANCES_FILENAME,
    "stats": STATS_FILENAME,
}

__all__ = [
    "DecodingUnit",
    "Sweep",
    "allocate_inner_jobs",
    "allocate_outer_inner",
    "build_leaderboard",
    "execute_decoding_sweep",
    "execute_decoding_sweep_streaming",
    "load_sweep_records",
    "read_sweep",
    "run_decoding_unit",
    "write_run_summary",
]


@dataclass
class DecodingUnit:
    """One independent unit of a decoding sweep, ready to run in isolation.

    The unit carries a fully-built :class:`ExperimentConfig` plus the data and
    provenance needed to fit, resume, persist, and label it. It is a plain data
    object (picklable) so it can be dispatched to a process pool.
    ``feature_blocks`` labels each feature's block for per-block preprocessing
    (see :meth:`Experiment.run`). ``save="tables"`` (default) writes per-fit
    Parquet parts merged into run-level tables; ``save="full"`` also writes a
    per-fit ``result.joblib`` next to the tables (needed for
    ``return_estimator`` and ``keep_test_embeddings``).
    """

    experiment_config: ExperimentConfig
    X: np.ndarray
    y: np.ndarray
    output_dir: Path
    context: dict[str, Any]
    run_config: dict[str, Any]
    groups: np.ndarray | None = None
    feature_names: Sequence[str] | None = None
    feature_blocks: Sequence[str] | None = None
    sample_ids: Sequence[Any] | None = None
    sample_metadata: pd.DataFrame | None = None
    observation_level: str = "sample"
    inferential_unit: str | None = None
    overwrite: bool = False
    include_p_values: bool = True
    save: SaveMode = "tables"


def _fit_key(
    output_dir: str | Path,
    output_root: str | Path | None = None,
) -> str:
    """Stable fit identifier: relative POSIX path inside *output_root*, else str."""
    out = Path(output_dir)
    if output_root is not None:
        try:
            return out.resolve().relative_to(Path(output_root).resolve()).as_posix()
        except ValueError:
            pass
    return str(out)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Atomically write *df* to Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as tmp:
        df.to_parquet(tmp, index=False)


def _prepare_sweep_state(
    output_root: Path,
) -> tuple[Path, dict[str, list[dict[str, Any]]], set[str]]:
    """Load prior inventory and identify fits with saved tables or parts."""
    parts_dir = output_root / PARTS_DIRNAME
    prior_by_fit: dict[str, list[dict[str, Any]]] = {}
    runs_path = output_root / RUNS_DIRNAME / SWEEP_RUNS_FILENAME
    if runs_path.is_file():
        loaded = read_json(runs_path)
        if isinstance(loaded, list):
            for rec in loaded:
                if not isinstance(rec, Mapping):
                    continue
                fit_val = rec.get("fit")
                if isinstance(fit_val, str) and fit_val:
                    fit_id = fit_val
                elif rec.get("output_dir") is not None:
                    fit_id = _fit_key(rec["output_dir"], output_root)
                else:
                    continue
                prior_by_fit.setdefault(fit_id, []).append(dict(rec))

    table_fits: set[str] = set()
    folds_path = output_root / FOLDS_FILENAME
    if folds_path.is_file():
        folds_fits = pd.read_parquet(folds_path, columns=["fit"])
        if not folds_fits.empty and "fit" in folds_fits.columns:
            table_fits = set(folds_fits["fit"].dropna().astype(str).unique())

    finished_fits = {
        fit_id
        for fit_id, recs in prior_by_fit.items()
        if any(r.get("status") == "success" for r in recs)
        and (
            fit_id in table_fits
            or (
                parts_dir / f"{stable_hash(fit_id, length=16)}.{FOLDS_FILENAME}"
            ).is_file()
        )
    }
    return parts_dir, prior_by_fit, finished_fits


def _unit_records(
    result: Any,
    *,
    context: Mapping[str, Any],
    output_dir: Path,
    stats: pd.DataFrame,
    include_p_values: bool,
    metrics: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """One flat record per model: run context + summary metrics (+ p_value)."""
    summary = result.summary().reset_index()
    extra_meta = (
        {"time_axis": list(result.time_axis)}
        if getattr(result, "time_axis", None) is not None
        else {}
    )
    records: list[dict[str, Any]] = []
    for _, row in summary.iterrows():
        model = row.get("Model")
        record: dict[str, Any] = {
            **dict(context),
            **extra_meta,
            "model": model,
            "status": "success",
            "output_dir": str(output_dir),
            **{str(key): value for key, value in row.items() if key != "Model"},
        }
        if include_p_values and not stats.empty and "Model" in stats.columns:
            model_stats = stats[stats["Model"] == model]
            if not model_stats.empty and "PValue" in model_stats.columns:
                acc = (
                    model_stats[model_stats["Metric"] == "accuracy"]
                    if "Metric" in model_stats.columns
                    else model_stats
                )
                if not acc.empty:
                    record["p_value"] = float(acc.iloc[0]["PValue"])
        records.append(stamp_primary_metric(record, metrics))

    # A model that failed is missing from summary(); report it, not drop it.
    succeeded = {r["model"] for r in records}
    for model_name, res in result.raw.items():
        if model_name in succeeded:
            continue
        error_msg = (
            res.get("error", "unknown error") if isinstance(res, dict) else str(res)
        )
        records.append(
            stamp_primary_metric(
                {
                    **dict(context),
                    "model": model_name,
                    "status": "failed",
                    "reason": error_msg,
                    "output_dir": str(output_dir),
                },
                metrics,
            )
        )

    return records


def run_decoding_unit(
    unit: DecodingUnit,
    *,
    errors: Literal["raise", "record"] = "record",
    existing_records: Sequence[Mapping[str, Any]] | None = None,
    parts_dir: Path | None = None,
    output_root: Path | None = None,
    prior_by_fit: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Run one decoding unit and return one record per model.

    Resumes from matching ``existing_records`` (or ``prior_by_fit``) when
    ``overwrite`` is false, else runs the experiment, writes per-fit Parquet
    parts when ``parts_dir`` is set (plus ``result.joblib`` when
    ``save="full"``), and extracts records. A resume config-hash mismatch is
    intentionally *not* caught — it raises so the sweep aborts rather than
    silently mixing configs. A runtime failure becomes a single
    ``status="failed"`` record when ``errors="record"`` (the default for a
    fault-tolerant sweep).
    """
    output_dir = Path(unit.output_dir)
    fit_id = _fit_key(output_dir, output_root)
    prior = (
        existing_records
        if existing_records is not None
        else (prior_by_fit.get(fit_id) if prior_by_fit is not None else None)
    )
    metrics = list(unit.experiment_config.metrics or ())
    y = np.asarray(unit.y)
    groups = None if unit.groups is None else np.asarray(unit.groups)
    cv = unit.experiment_config.cv
    test_fold = None
    if cv.strategy == "predefined" and unit.sample_metadata is not None:
        fold_col = cv.fold_col or "fold"
        if fold_col in unit.sample_metadata:
            test_fold = np.asarray(unit.sample_metadata[fold_col])
    # The resume hash covers the unit's exact input data as well as its config,
    # so a changed table, row set, feature set or fold assignment never reuses a
    # stale fit (blocks and predefined folds only when set: other hashes keep).
    extra = [value for value in (unit.feature_blocks, test_fold) if value is not None]
    run_config = {
        **unit.run_config,
        "data_fingerprint": data_digest(
            unit.X, y, groups, unit.sample_ids, unit.feature_names, *extra
        ),
    }
    # What two records must share to be paired: the CV design and the
    # (order-free) set of samples scored, with their predefined folds. A malformed
    # unit (e.g. mismatched lengths) gets none, so the fit records the failure
    # and stays unpaired.
    sample_ids = unit.sample_ids if unit.sample_ids is not None else range(len(y))
    try:
        rows = [map(str, sample_ids), map(str, y.tolist())]
        if test_fold is not None:
            rows.append(map(str, test_fold))
        design = {
            "cv_strategy": cv.strategy,
            "effective_n_splits": resolve_effective_n_splits(
                cv, y=y, groups=groups, test_fold=test_fold
            ),
            "cv_random_state": cv.random_state,
            "cohort_signature": data_digest(sorted(zip(*rows, strict=True))),
            "n_samples": len(y),
            "n_groups": len(y) if groups is None else int(pd.unique(groups).size),
        }
    except ValueError:
        design = {}
    context = {
        **dict(unit.context),
        **design,
        "fit": fit_id,
        "config_hash": config_hash(run_config),
    }
    # Resume check runs outside the try: a hash mismatch must abort the sweep.
    if not unit.overwrite and completed_for_config(prior, run_config, label=fit_id):
        LOGGER.info("Skipping completed decoding unit: %s", fit_id)
        return load_completed_result_records(
            prior or (),
            context={**context, "output_dir": str(output_dir)},
            metrics=metrics,
        )
    try:
        result = Experiment(unit.experiment_config).run(
            unit.X,
            unit.y,
            groups=unit.groups,
            feature_names=unit.feature_names,
            sample_ids=unit.sample_ids,
            sample_metadata=unit.sample_metadata,
            observation_level=unit.observation_level,
            inferential_unit=unit.inferential_unit,
            feature_blocks=unit.feature_blocks,
        )
        tables = result.to_tables()
        stats_df = tables["stats"]
        if unit.include_p_values and stats_df.empty:
            posthoc = result.get_statistical_assessment(lightweight=True)
            if not posthoc.empty:
                posthoc = posthoc.copy()
                posthoc.insert(1, "Assessment", "post-hoc")
                tables["stats"] = stats_df = posthoc

        if parts_dir is not None:
            prefix = stable_hash(fit_id, length=16)
            for key, filename in _TABLE_FILENAMES.items():
                frame = tables.get(key)
                if frame is None or frame.empty:
                    continue
                out = frame.copy()
                out.insert(0, "fit", fit_id)
                if key == "stats":
                    out = out.drop(
                        columns=[
                            c
                            for c in ("Time", "TrainTime", "TestTime")
                            if c in out.columns and out[c].isna().all()
                        ]
                    )
                for col in out.columns:
                    if key == "folds" and col == "Fold":
                        out[col] = out[col].astype("Int64")
                    elif key == "stats" and col in {"NPermutations", "NEff"}:
                        out[col] = pd.to_numeric(out[col], errors="coerce").astype(
                            "Int64"
                        )
                    elif key == "stats" and col == "Significant":
                        out[col] = out[col].astype("boolean")
                    elif (
                        (key == "predictions" and col in {"SampleID", "Group"})
                        or out[col].dtype == object
                        or pd.api.types.is_string_dtype(out[col])
                    ):
                        out[col] = out[col].astype("string")
                _write_parquet(out, Path(parts_dir) / f"{prefix}.{filename}")

        if unit.save == "full":
            result.save(output_dir / "result.joblib")

        return _unit_records(
            result,
            context=context,
            output_dir=output_dir,
            stats=stats_df,
            include_p_values=unit.include_p_values,
            metrics=metrics,
        )
    except Exception as exc:
        if errors == "raise":
            raise
        reason = f"{type(exc).__name__}: {exc}"
        return [
            {
                **context,
                "status": "failed",
                "reason": reason,
                "output_dir": str(output_dir),
            }
        ]


# ---------------------------------------------------------------------------
# Sweep orchestration
# ---------------------------------------------------------------------------


def allocate_inner_jobs(cfg: ExperimentConfig, n_jobs: int) -> ExperimentConfig:
    """Return a copy of the experiment config with a new inner ``n_jobs``.

    Hands the whole job budget to a lone unit's folds/permutations when only one
    outer worker is active. The budget is split across the two nesting levels
    that actually run concurrently — the outer CV-fold loop (:class:`joblib.Parallel`
    over ``cfg.cv.n_splits`` folds) and, inside each fold, the per-fold
    hyperparameter search (``GridSearchCV``/``RandomizedSearchCV``). Handing
    ``n_jobs`` to *both* levels independently (as opposed to splitting it)
    oversubscribes the machine by a factor of ``n_splits``: each of the
    ``n_splits`` fold workers would spawn its own ``n_jobs``-worker search pool,
    for up to ``n_splits * n_jobs`` processes contending over ``n_jobs`` cores.
    """
    n_splits = max(1, int(cfg.cv.n_splits))
    fold_workers = max(1, min(n_jobs, n_splits))
    tuning_workers = max(1, n_jobs // fold_workers)
    tuning = (
        cfg.tuning.model_copy(update={"n_jobs": tuning_workers})
        if cfg.tuning.enabled
        else cfg.tuning
    )
    return cfg.model_copy(update={"n_jobs": fold_workers, "tuning": tuning})


def allocate_outer_inner(total_jobs: int, n_units: int) -> tuple[int, int]:
    """Split a job budget into outer workers and the jobs each unit may use.

    Every unit gets a worker while there are workers left; with fewer units
    than workers, each unit takes an equal share of the budget.
    """
    outer = max(1, min(total_jobs, max(n_units, 1)))
    return outer, max(1, total_jobs // outer)


def _records_to_json_safe(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert records (possibly holding numpy scalars / NaN) to JSON-safe dicts."""
    if not records:
        return []
    return json.loads(pd.DataFrame(list(records)).to_json(orient="records"))


def build_leaderboard(
    records: Sequence[dict[str, Any]],
    group_fields: Sequence[str],
    *,
    primary_metric: str = "primary_metric",
) -> list[dict[str, Any]]:
    """Best successful record per group, ranked by the primary metric."""
    frame = pd.DataFrame(list(records))
    if frame.empty or primary_metric not in frame or "status" not in frame:
        return []
    success = frame[frame["status"].astype(str) == "success"].copy()
    success[primary_metric] = pd.to_numeric(success[primary_metric], errors="coerce")
    success = success[success[primary_metric].notna()]
    if success.empty:
        return []
    groups = [field for field in group_fields if field in success]
    ranked = success.sort_values(primary_metric, ascending=False, kind="stable")
    if groups:
        ranked = ranked.groupby(groups, dropna=False, sort=False).head(1)
    return _records_to_json_safe(ranked.to_dict("records"))


def write_run_summary(
    output_root: Path,
    records: Sequence[dict[str, Any]],
    failures: Sequence[dict[str, Any]],
    *,
    primary_mask: PrimaryMask | None = None,
    run_metadata: dict[str, Any] | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Write ``runs/run_summary.json`` and the top-level status marker.

    Status is ``SUCCESS`` when a primary result succeeded and nothing failed,
    ``PARTIAL`` when there is any success, else ``FAILED`` — matching the
    dim-reduction run-status contract. Without ``primary_mask`` every
    successful unit counts as primary.
    """
    frame = pd.DataFrame(list(records))
    if "status" in frame:
        n_success = int((frame["status"].astype(str) == "success").sum())
    else:
        n_success = 0
    n_failed = len(list(failures))
    primary_success = n_success > 0
    if primary_mask is not None and not frame.empty:
        primary_success = bool(primary_mask(frame).fillna(False).any())

    if primary_success and n_failed == 0:
        status = "SUCCESS"
    elif n_success > 0:
        status = "PARTIAL"
    else:
        status = "FAILED"

    payload: dict[str, Any] = {
        "status": status,
        "generated_at": datetime.now(UTC).isoformat(),
        "unit_total": len(frame),
        "unit_success": n_success,
        "unit_failed": n_failed,
        "primary_success": primary_success,
        "report_path": str(report_path) if report_path is not None else None,
    }
    if run_metadata:
        payload.update(run_metadata)

    write_json(output_root / RUNS_DIRNAME / RUN_SUMMARY_FILENAME, payload, indent=2)
    write_run_status(output_root, status)
    return payload


def load_sweep_records(output_root: Path) -> list[dict[str, Any]]:
    """Load the persisted per-unit records for a ``--reports-only`` pass."""
    runs_path = Path(output_root) / RUNS_DIRNAME / SWEEP_RUNS_FILENAME
    if not runs_path.exists():
        raise RuntimeError(
            f"No persisted sweep inventory at {runs_path}; run the sweep before "
            "requesting reports-only."
        )
    runs = read_json(runs_path)
    if not isinstance(runs, list):
        raise ValueError(f"Expected a list payload in {runs_path}.")
    return runs


@dataclass(frozen=True)
class Sweep:
    """A saved decoding sweep, as returned by :func:`read_sweep`.

    Attributes
    ----------
    root : Path
        The sweep's output directory.
    results : pandas.DataFrame
        One row per unit and model: the run context, the summary metrics and
        ``fit`` / ``output_dir`` identifying the unit.
    status : str
        ``"SUCCESS"``, ``"PARTIAL"`` (some units failed, or the run did not
        finish) or ``"FAILED"``.
    """

    root: Path
    results: pd.DataFrame
    status: str

    def result(self, fit: str) -> ExperimentResult:
        """Load the reconstructed result of one fit from the run tables."""
        filters = [("fit", "==", fit)]
        tables = {
            key: (
                pd.read_parquet(path, filters=filters)
                if (path := self.root / filename).is_file()
                else pd.DataFrame()
            )
            for key, filename in _TABLE_FILENAMES.items()
        }
        if tables["predictions"].empty and tables["folds"].empty:
            raise FileNotFoundError(f"No saved result for {fit!r} under {self.root}.")

        meta: dict[str, Any] = {}
        if not self.results.empty and "fit" in self.results.columns:
            rows = self.results[self.results["fit"].astype(str) == fit]
            if not rows.empty:
                first = rows.iloc[0]
                for key in (
                    "task",
                    "n_samples",
                    "n_features",
                    "observation_level",
                    "inferential_unit",
                    "time_axis",
                ):
                    val = first.get(key)
                    if isinstance(val, (list, tuple, np.ndarray)):
                        meta[key] = list(val)
                    elif val is not None and not (
                        isinstance(val, (float, np.floating)) and np.isnan(val)
                    ):
                        meta[key] = (
                            int(val) if key in {"n_samples", "n_features"} else val
                        )

        return ExperimentResult.from_tables(
            tables["predictions"],
            tables["folds"],
            tables["importances"],
            tables["stats"],
            meta=meta or None,
        )

    def predictions(self, rows: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return the predictions of the units in ``rows``, in one table.

        Parameters
        ----------
        rows : pandas.DataFrame, optional
            A selection of :attr:`results`. All successful units by default.

        Returns
        -------
        pandas.DataFrame
            One row per unit, model and sample.
        """
        rows = self.results if rows is None else rows
        if rows.empty:
            return pd.DataFrame()
        if "status" in rows.columns:
            rows = rows[rows["status"] == "success"]
        if rows.empty or "fit" not in rows.columns:
            return pd.DataFrame()
        fits = list(dict.fromkeys(rows["fit"].dropna().astype(str)))
        preds_path = self.root / PREDICTIONS_FILENAME
        if not fits or not preds_path.is_file():
            return pd.DataFrame()
        df = pd.read_parquet(preds_path, filters=[("fit", "in", fits)])
        if df.empty:
            return pd.DataFrame()
        if "output_dir" in rows.columns:
            fit_to_out = dict(
                zip(
                    rows["fit"].astype(str),
                    rows["output_dir"].astype(str),
                    strict=False,
                )
            )
            df = df.assign(output_dir=df["fit"].astype(str).map(fit_to_out))
            rest = [col for col in df.columns if col != "output_dir"]
            return df[["output_dir", *rest]]
        return df


def read_sweep(output_root: str | Path) -> Sweep:
    """Read a saved decoding sweep.

    Only the results table is read; a unit's full result is loaded when asked
    for with :meth:`Sweep.result` or :meth:`Sweep.predictions`. A sweep that is
    still running, or that broke, can be read too: its status is ``"PARTIAL"``.
    """
    root = Path(output_root)
    status = next(
        (
            name
            for name in ("SUCCESS", "PARTIAL", "FAILED")
            if (root / f"_{name}").exists()
        ),
        "PARTIAL",
    )
    return Sweep(root, pd.DataFrame(load_sweep_records(root)), status)


def execute_decoding_sweep(
    units: list[DecodingUnit],
    failures: list[dict[str, Any]],
    *,
    config: dict[str, Any],
    output_root: Path,
    results_filename: str = RESULTS_FILENAME,
    primary_mask: PrimaryMask | None = None,
    leaderboard_group_fields: Sequence[str] = (),
    reallocate_inner_jobs: bool = False,
    frame_post: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    extra_outputs: (
        Callable[[pd.DataFrame, list[dict[str, Any]], Path], None] | None
    ) = None,
    run_metadata: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Run a decoding sweep and persist its tables + resumable ``runs/`` inventory.

    Owns the study-agnostic tail shared by classical and foundation decoding:
    job allocation, per-unit execution, run-table merging, the flat result
    table, the ``runs/`` inventory, and the run-status marker. Study-specific
    pre/post steps (p-value correction, capability matrices) inject via
    *frame_post* / *extra_outputs*.
    """
    output_root = Path(output_root)
    total_jobs = resolve_n_jobs(int(config["n_jobs"]))
    parts_dir, prior_by_fit, finished_fits = _prepare_sweep_state(output_root)
    raw_records = _run_unit_batch(
        units,
        output_root=output_root,
        parts_dir=parts_dir,
        resumable_prior={f: prior_by_fit[f] for f in finished_fits},
        total_jobs=total_jobs,
        reallocate_inner_jobs=reallocate_inner_jobs,
    )
    return _finalize_sweep(
        raw_records,
        failures,
        config=config,
        output_root=output_root,
        parts_dir=parts_dir,
        prior_by_fit=prior_by_fit,
        finished_fits=finished_fits,
        results_filename=results_filename,
        primary_mask=primary_mask,
        leaderboard_group_fields=leaderboard_group_fields,
        frame_post=frame_post,
        extra_outputs=extra_outputs,
        run_metadata=run_metadata,
    )


def execute_decoding_sweep_streaming(
    unit_batches: Iterable[Sequence[DecodingUnit]],
    failures: list[dict[str, Any]],
    *,
    config: dict[str, Any],
    output_root: Path,
    results_filename: str = RESULTS_FILENAME,
    primary_mask: PrimaryMask | None = None,
    leaderboard_group_fields: Sequence[str] = (),
    reallocate_inner_jobs: bool = False,
    frame_post: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    extra_outputs: (
        Callable[[pd.DataFrame, list[dict[str, Any]], Path], None] | None
    ) = None,
    run_metadata: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Run a decoding sweep from a lazy stream of per-scope unit batches.

    Behaves like :func:`execute_decoding_sweep` but consumes *unit_batches* one
    batch at a time — running and then releasing each batch (and, via the
    generator, its source data container) before the next is materialized — so
    only one scope's worth of arrays is resident at once. After every batch the
    records so far are saved to ``runs/sweep_runs.json`` and the run is marked
    ``_PARTIAL``; per-fit Parquet parts stay in ``.parts/`` until the single
    merge in finalization, and a resumed run treats existing parts of
    ``status="success"`` fits as finished.
    """
    output_root = Path(output_root)
    total_jobs = resolve_n_jobs(int(config["n_jobs"]))
    parts_dir, prior_by_fit, finished_fits = _prepare_sweep_state(output_root)
    resumable_prior = {f: prior_by_fit[f] for f in finished_fits}
    raw_records: list[dict[str, Any]] = []
    for batch in unit_batches:
        batch_records = _run_unit_batch(
            batch,
            output_root=output_root,
            parts_dir=parts_dir,
            resumable_prior=resumable_prior,
            total_jobs=total_jobs,
            reallocate_inner_jobs=reallocate_inner_jobs,
        )
        raw_records.extend(batch_records)
        visited = {str(r["fit"]) for r in raw_records if r.get("fit") is not None}
        checkpoint_records = [
            *raw_records,
            *(
                rec
                for fit_id, recs in prior_by_fit.items()
                if fit_id not in visited
                for rec in recs
            ),
        ]
        runs_dir = output_root / RUNS_DIRNAME
        runs_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            runs_dir / SWEEP_RUNS_FILENAME,
            _records_to_json_safe(checkpoint_records),
            indent=2,
        )
        write_run_status(output_root, "PARTIAL")
        # Drop the batch's units (and their X arrays) before pulling the next
        # scope so peak RSS tracks one scope, not the accumulated sweep.
        del batch
        gc.collect()
    return _finalize_sweep(
        raw_records,
        failures,
        config=config,
        output_root=output_root,
        parts_dir=parts_dir,
        prior_by_fit=prior_by_fit,
        finished_fits=finished_fits,
        results_filename=results_filename,
        primary_mask=primary_mask,
        leaderboard_group_fields=leaderboard_group_fields,
        frame_post=frame_post,
        extra_outputs=extra_outputs,
        run_metadata=run_metadata,
    )


def _run_unit_batch(
    units: Sequence[DecodingUnit],
    *,
    output_root: Path,
    parts_dir: Path,
    resumable_prior: Mapping[str, list[dict[str, Any]]],
    total_jobs: int,
    reallocate_inner_jobs: bool,
) -> list[dict[str, Any]]:
    """Run one batch of decoding units and return their flat records."""
    units = list(units)
    if not units:
        return []
    outer_workers, inner_n_jobs = allocate_outer_inner(total_jobs, len(units))
    prepared = [
        replace(
            unit,
            experiment_config=allocate_inner_jobs(unit.experiment_config, inner_n_jobs),
        )
        if reallocate_inner_jobs and inner_n_jobs != 1
        else unit
        for unit in units
    ]
    LOGGER.info(
        "Running %d decoding unit(s) with %d outer worker(s) (inner n_jobs=%d).",
        len(prepared),
        outer_workers,
        inner_n_jobs,
    )
    worker = partial(
        run_decoding_unit,
        parts_dir=parts_dir,
        output_root=output_root,
        prior_by_fit=resumable_prior,
    )
    return [
        record
        for unit_records in run_task_batch(prepared, worker, outer_workers)
        for record in unit_records
    ]


def _finalize_sweep(
    raw_records: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    *,
    config: dict[str, Any],
    output_root: Path,
    parts_dir: Path,
    prior_by_fit: Mapping[str, list[dict[str, Any]]],
    finished_fits: set[str],
    results_filename: str,
    primary_mask: PrimaryMask | None,
    leaderboard_group_fields: Sequence[str],
    frame_post: Callable[[pd.DataFrame], pd.DataFrame] | None,
    extra_outputs: Callable[[pd.DataFrame, list[dict[str, Any]], Path], None] | None,
    run_metadata: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Merge run tables once and persist the flat result table + ``runs/`` inventory."""
    output_root = Path(output_root)
    visited = {str(r["fit"]) for r in raw_records if r.get("fit") is not None}
    resumed = {
        str(r["fit"])
        for r in raw_records
        if r.get("status") == "success"
        and r.get("reason") == "resumed"
        and r.get("fit") is not None
    }
    merge_fits = {
        str(r["fit"])
        for r in raw_records
        if r.get("fit") is not None and (r.get("status") == "success" or "model" in r)
    } | finished_fits
    replace_fits = visited - resumed
    part_prefixes = {fit_id: stable_hash(fit_id, length=16) for fit_id in merge_fits}
    if part_prefixes or replace_fits:
        for filename in _TABLE_FILENAMES.values():
            table_path = output_root / filename
            part_items = [
                (fit_id, path)
                for fit_id, prefix in part_prefixes.items()
                if (path := parts_dir / f"{prefix}.{filename}").is_file()
            ]
            part_paths = [path for _, path in part_items]
            if not part_paths and not (replace_fits and table_path.is_file()):
                continue

            frames: list[pd.DataFrame] = []
            if table_path.is_file():
                existing = pd.read_parquet(table_path)
                if not existing.empty and "fit" in existing.columns:
                    drop = replace_fits | {fit_id for fit_id, _ in part_items}
                    kept = existing[~existing["fit"].astype(str).isin(drop)]
                    if not part_paths and len(kept) == len(existing):
                        continue
                    if not kept.empty:
                        frames.append(kept)

            for part_path in part_paths:
                part = pd.read_parquet(part_path)
                if not part.empty:
                    frames.append(part)

            if frames:
                _write_parquet(
                    pd.concat(frames, ignore_index=True, sort=False),
                    table_path,
                )
            else:
                table_path.unlink(missing_ok=True)

            for part_path in part_paths:
                part_path.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        parts_dir.rmdir()

    all_records = [
        *raw_records,
        *(
            rec
            for fit_id, recs in prior_by_fit.items()
            if fit_id not in visited
            for rec in recs
        ),
    ]
    failures.extend(
        record for record in all_records if record.get("status") == "failed"
    )

    frame = pd.DataFrame(all_records)
    if frame_post is not None and not frame.empty:
        frame = frame_post(frame)
    # Persist and return the post-processed records (e.g. with FDR columns) so a
    # --reports-only pass reproduces byte-identical reports from disk.
    records = _records_to_json_safe(frame.to_dict("records")) if not frame.empty else []

    runs_dir = output_root / RUNS_DIRNAME
    runs_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_root / results_filename, index=False)
    pd.DataFrame(failures).to_csv(output_root / FAILURES_FILENAME, index=False)
    (output_root / CONFIG_SNAPSHOT_FILENAME).write_text(
        yaml.safe_dump(redact_sensitive(config), sort_keys=False),
        encoding="utf-8",
    )
    write_json(runs_dir / SWEEP_RUNS_FILENAME, records, indent=2)
    write_json(
        runs_dir / LEADERBOARD_FILENAME,
        build_leaderboard(records, leaderboard_group_fields),
        indent=2,
    )
    if extra_outputs is not None:
        extra_outputs(frame, records, output_root)

    write_run_summary(
        output_root,
        records,
        failures,
        primary_mask=primary_mask,
        run_metadata=run_metadata,
    )
    return records, frame

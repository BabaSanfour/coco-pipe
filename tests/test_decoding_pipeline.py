"""Tests for the decoding per-unit runner."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coco_pipe.decoding import (
    ChanceAssessmentConfig,
    ClassicalModelConfig,
    CVConfig,
    DecodingUnit,
    Experiment,
    ExperimentConfig,
    ReducerConfig,
    StatisticalAssessmentConfig,
    Sweep,
    TemporalDecoderConfig,
    TuningConfig,
    execute_decoding_sweep,
    execute_decoding_sweep_streaming,
    load_sweep_records,
    read_sweep,
    run_decoding_unit,
    unit_predictions,
)
from coco_pipe.decoding.pipeline import allocate_inner_jobs, allocate_outer_inner
from coco_pipe.io import read_json, write_json
from coco_pipe.report.decoding import make_decoding_result_report
from coco_pipe.utils import run_task_batch


def _experiment_config() -> ExperimentConfig:
    return ExperimentConfig(
        tag="unit",
        random_state=42,
        models={
            "logreg": ClassicalModelConfig(
                estimator="LogisticRegression",
                params={"solver": "liblinear", "max_iter": 200},
            )
        },
        cv=CVConfig(
            strategy="stratified_group_kfold",
            n_splits=2,
            shuffle=True,
            random_state=42,
            group_key="group_id",
        ),
        statistical_assessment=StatisticalAssessmentConfig(
            enabled=True,
            metrics=["accuracy"],
            chance=ChanceAssessmentConfig(
                method="binomial", store_null_distribution=False
            ),
            unit_of_inference="custom",
            custom_unit_column="group_id",
        ),
        metrics=["accuracy"],
        n_jobs=1,
    )


def _unit(tmp_path, **overrides) -> DecodingUnit:
    rng = np.random.default_rng(3)
    n = 20
    groups = np.repeat([f"p{idx:02d}" for idx in range(10)], 2)
    y = np.repeat([0] * 5 + [1] * 5, 2)
    X = rng.normal(size=(n, 4))
    X[:, 0] += y * 1.5
    metadata = pd.DataFrame(
        {
            "sample_id": [f"s{idx}" for idx in range(n)],
            "group_id": groups,
            "Subject": groups,
            "Session": ["01"] * n,
        }
    )
    context = {"scope": "cond", "target": "adhd", "analysis_mode": "flat"}
    defaults = {
        "experiment_config": _experiment_config(),
        "X": X,
        "y": y,
        "output_dir": tmp_path / "unit",
        "context": context,
        "run_config": {"tag": "unit", **context},
        "groups": groups,
        "feature_names": ["a", "b", "c", "d"],
        "sample_ids": metadata["sample_id"],
        "sample_metadata": metadata,
        "inferential_unit": "group_id",
    }
    return DecodingUnit(**{**defaults, **overrides})


def test_run_decoding_unit_fresh_then_resume(tmp_path):
    records = run_decoding_unit(_unit(tmp_path))
    assert records and all(r["status"] == "success" for r in records)
    assert "config_hash" in records[0]
    assert not (tmp_path / "unit").exists()

    resumed = run_decoding_unit(_unit(tmp_path), existing_records=records)
    assert all(r["reason"] == "resumed" for r in resumed)


def test_save_mode_contract(tmp_path):
    for flag in ("keep_test_embeddings", "return_estimator"):
        cfg = _experiment_config().model_copy(update={flag: True})
        with pytest.raises(ValueError, match="save='full'"):
            _unit(tmp_path / "bad", experiment_config=cfg, save="tables")
        assert _unit(tmp_path / "ok", experiment_config=cfg, save="full").save == "full"

    full_root = tmp_path / "full_sweep"
    full_unit = _unit(full_root / "fit_a", save="full")
    skipped_row = {"scope": "cond", "status": "skipped", "reason": "too few samples"}
    full_records, _ = execute_decoding_sweep(
        [full_unit], [skipped_row], config={"n_jobs": 1}, output_root=full_root
    )
    assert sorted(p.name for p in full_unit.output_dir.iterdir()) == ["result.joblib"]
    assert not (full_root / "runs" / "fit_meta.json").exists()
    assert not (full_root / "sweep_results.csv").exists()
    assert not (full_root / "failures.csv").exists()
    assert not (full_root / "runs" / "leaderboard.json").exists()
    for name in ("run_summary.json", "sweep_runs.json"):
        assert (full_root / "runs" / name).is_file()
    assert read_json(full_root / "runs" / "run_summary.json")["skipped"] == [
        skipped_row
    ]
    resumed_full, _ = execute_decoding_sweep(
        [full_unit], [], config={"n_jobs": 1}, output_root=full_root
    )
    assert all(r["reason"] == "resumed" for r in resumed_full)
    assert read_sweep(full_root).result(
        full_records[0]["fit"]
    ).summary().index.tolist() == ["logreg"]


def test_resume_refuses_a_fit_made_on_other_data(tmp_path):
    # Same config, different rows: the stale fit must not be reused.
    records = run_decoding_unit(_unit(tmp_path))
    unit = _unit(tmp_path)
    shifted = _unit(tmp_path, X=unit.X + 1.0)
    with pytest.raises(RuntimeError, match="input data changed"):
        run_decoding_unit(shifted, existing_records=records)
    relabelled = _unit(tmp_path, sample_ids=[f"t{idx}" for idx in range(20)])
    with pytest.raises(RuntimeError, match="input data changed"):
        run_decoding_unit(relabelled, existing_records=records)


def test_feature_blocks_reach_the_fit_and_the_resume_check(tmp_path):
    # PCA to 1 component on block "ab", block "cd" unreduced
    config = _experiment_config().model_copy(
        update={
            "reducer": ReducerConfig(enabled=True, n_components={"ab": 1, "cd": None})
        }
    )
    blocks = ["ab", "ab", "cd", "cd"]
    records = run_decoding_unit(
        _unit(tmp_path, experiment_config=config, feature_blocks=blocks)
    )
    assert all(r["status"] == "success" for r in records)
    with pytest.raises(RuntimeError, match="input data changed"):
        run_decoding_unit(
            _unit(
                tmp_path,
                experiment_config=config,
                feature_blocks=["ab", "cd", "cd", "cd"],
            ),
            existing_records=records,
        )


def test_predefined_folds_reach_the_resume_check_and_the_design(tmp_path):
    config = _experiment_config().model_copy(
        update={"cv": CVConfig(strategy="predefined", fold_col="fold")}
    )

    def unit(folds):
        base = _unit(tmp_path, experiment_config=config)
        metadata = base.sample_metadata.assign(fold=np.repeat(folds, 2))
        return _unit(tmp_path, experiment_config=config, sample_metadata=metadata)

    records = run_decoding_unit(unit([0, 1, 2] * 3 + [0]))
    (record,) = records
    assert record["effective_n_splits"] == 3
    with pytest.raises(RuntimeError, match="input data changed"):
        run_decoding_unit(unit([0, 1] * 5), existing_records=records)


def test_records_carry_cv_design_and_sample_set(tmp_path):
    fresh = run_decoding_unit(_unit(tmp_path))
    resumed = run_decoding_unit(_unit(tmp_path), existing_records=fresh)
    for record in (fresh[0], resumed[0]):
        assert record["cv_strategy"] == "stratified_group_kfold"
        assert record["effective_n_splits"] == 2
        assert record["cv_random_state"] == 42
        assert record["n_samples"] == 20
        assert record["n_groups"] == 10
    assert fresh[0]["cohort_signature"] == resumed[0]["cohort_signature"]

    # The sample-set signature ignores row order but not membership.
    unit = _unit(tmp_path)
    order = np.arange(20)[::-1]
    reordered = _unit(
        tmp_path / "reordered",
        X=unit.X[order],
        y=unit.y[order],
        groups=unit.groups[order],
        sample_ids=unit.sample_ids.iloc[order].reset_index(drop=True),
        sample_metadata=unit.sample_metadata.iloc[order].reset_index(drop=True),
    )
    assert (
        run_decoding_unit(reordered)[0]["cohort_signature"]
        == fresh[0]["cohort_signature"]
    )


def test_run_decoding_unit_records_failure(tmp_path):
    records = run_decoding_unit(_unit(tmp_path, y=np.array([0, 1, 0])), errors="record")
    assert records[0]["status"] == "failed"
    assert not (tmp_path / "unit").exists()


def test_run_decoding_unit_reports_a_model_that_fails(tmp_path):
    config = _experiment_config()
    broken = ClassicalModelConfig(
        estimator="LogisticRegression",
        params={"solver": "lbfgs", "l1_ratio": 0.5},
    )
    config = config.model_copy(update={"models": {**config.models, "broken": broken}})
    records = {
        r["model"]: r
        for r in run_decoding_unit(_unit(tmp_path, experiment_config=config))
    }
    assert records["logreg"]["status"] == "success"
    assert records["broken"]["status"] == "failed"
    assert "l1_ratio" in records["broken"]["reason"]


def test_run_decoding_unit_config_hash_scientific_vs_runtime(tmp_path):
    base_cfg = _experiment_config().model_copy(
        update={"n_jobs": 1, "verbose": True, "low_memory": False}
    )
    records = run_decoding_unit(_unit(tmp_path, experiment_config=base_cfg))

    runtime_only = base_cfg.model_copy(
        update={
            "n_jobs": 4,
            "verbose": False,
            "low_memory": True,
            "tuning": base_cfg.tuning.model_copy(update={"n_jobs": 2}),
        }
    )
    resumed = run_decoding_unit(
        _unit(tmp_path, experiment_config=runtime_only), existing_records=records
    )
    assert all(r["reason"] == "resumed" for r in resumed)
    assert resumed[0]["config_hash"] == records[0]["config_hash"]

    for drifted in (
        _unit(tmp_path, run_config={"tag": "unit", "drift": True}),
        _unit(
            tmp_path,
            experiment_config=base_cfg.model_copy(update={"use_scaler": False}),
        ),
    ):
        with pytest.raises(RuntimeError, match="hash mismatch"):
            run_decoding_unit(drifted, existing_records=records)


def test_units_run_through_task_batch(tmp_path):
    units = [_unit(tmp_path / f"u{idx}") for idx in range(3)]
    results = run_task_batch(units, run_decoding_unit, max_workers=2)
    assert len(results) == 3
    assert all(records and records[0]["status"] == "success" for records in results)


def test_streaming_sweep_leaves_a_partial_inventory_when_it_breaks(tmp_path):
    sweep_root = tmp_path / "sweep"

    def batches():
        yield [_unit(tmp_path / "first")]
        raise RuntimeError("job killed")

    with pytest.raises(RuntimeError, match="job killed"):
        execute_decoding_sweep_streaming(
            batches(), [], config={"n_jobs": 1}, output_root=sweep_root
        )

    assert (sweep_root / "_PARTIAL").exists()
    assert not (sweep_root / "predictions.parquet").exists()
    part_files = list((sweep_root / ".parts").iterdir())
    assert len(part_files) == 1 and part_files[0].name.endswith(".part.joblib")
    (record,) = load_sweep_records(sweep_root)
    assert record["status"] == "success"
    assert record["output_dir"] == str(tmp_path / "first" / "unit")

    # Resuming treats existing parts of succeeded fits as finished and merges once.
    records, _ = execute_decoding_sweep_streaming(
        [[_unit(tmp_path / "first")], [_unit(tmp_path / "second")]],
        [],
        config={"n_jobs": 1},
        output_root=sweep_root,
    )
    assert [r.get("reason") for r in records] == ["resumed", None]
    assert not (sweep_root / ".parts").exists()
    sweep = read_sweep(sweep_root)
    assert sweep.status == "SUCCESS"
    assert len(sweep.predictions()) == 40


def test_read_sweep_gives_the_table_and_loads_units_on_demand(tmp_path):
    units = [_unit(tmp_path / "sweep" / name) for name in ("a", "b")]
    sweep_root = tmp_path / "sweep"
    execute_decoding_sweep(units, [], config={"n_jobs": 1}, output_root=sweep_root)

    for name in (
        "predictions.parquet",
        "folds.parquet",
        "importances.parquet",
        "stats.parquet",
    ):
        assert (sweep_root / name).is_file()
    assert not (sweep_root / "nulls.parquet").exists()
    assert not (sweep_root / ".parts").exists()
    assert not units[0].output_dir.exists()

    sweep = read_sweep(sweep_root)
    assert sweep.status == "SUCCESS"
    assert sweep.results["output_dir"].tolist() == [str(u.output_dir) for u in units]
    assert sweep.results["accuracy_mean"].notna().all()
    predictions = sweep.predictions(sweep.results.iloc[[1]])
    assert set(predictions["output_dir"]) == {str(units[1].output_dir)}
    assert len(predictions) == len(units[1].y)
    reloaded = sweep.result(sweep.results["fit"].iloc[0])
    assert reloaded.summary().index.tolist() == ["logreg"]
    assert not reloaded.get_feature_importances().empty
    assert not reloaded.get_statistical_assessment().empty


def test_reload_preserves_meta_inferential_unit_and_statistical_nulls(tmp_path):
    perm_cfg = _experiment_config().model_copy(
        update={
            "statistical_assessment": StatisticalAssessmentConfig(
                enabled=True,
                metrics=["accuracy"],
                chance=ChanceAssessmentConfig(
                    method="permutation", n_permutations=4, store_null_distribution=True
                ),
                unit_of_inference="custom",
                custom_unit_column="group_id",
            )
        }
    )
    sweep_root = tmp_path / "sweep"
    unit = _unit(sweep_root / "fit_perm", experiment_config=perm_cfg)
    in_memory = Experiment(perm_cfg.model_copy(deep=True)).run(
        unit.X,
        unit.y,
        groups=unit.groups,
        feature_names=unit.feature_names,
        sample_ids=unit.sample_ids,
        sample_metadata=unit.sample_metadata,
        observation_level=unit.observation_level,
        inferential_unit=unit.inferential_unit,
    )
    records, _ = execute_decoding_sweep(
        [unit], [], config={"n_jobs": 1}, output_root=sweep_root
    )
    assert (sweep_root / "nulls.parquet").is_file()

    summary_json = read_json(sweep_root / "runs" / "run_summary.json")
    assert "provenance" in summary_json and "versions" in summary_json["provenance"]
    fit_entry = summary_json["fit_meta"][records[0]["fit"]]
    assert set(fit_entry) <= {
        "task",
        "n_samples",
        "n_features",
        "observation_level",
        "inferential_unit",
        "statistical_assessment",
        "time_axis",
    }
    for dropped in (
        "capabilities",
        "run_manifest",
        "hardware_provenance",
        "versions",
        "git_hash",
        "os_platform",
    ):
        assert dropped not in fit_entry

    reloaded = read_sweep(sweep_root).result(records[0]["fit"])
    assert reloaded.meta["task"] == "classification"
    assert reloaded.meta["n_features"] == 4
    assert reloaded.meta["inferential_unit"] == "group_id"
    assert reloaded.meta["statistical_assessment"]["method"] == "permutation"

    reloaded_ci = reloaded.get_bootstrap_confidence_intervals(
        metric="accuracy", n_bootstraps=12, random_state=0
    )
    assert reloaded_ci.loc[0, "Unit"] == "group_id"
    assert reloaded_ci.loc[0, "NUnits"] == 10
    pd.testing.assert_frame_equal(
        reloaded_ci,
        in_memory.get_bootstrap_confidence_intervals(
            metric="accuracy", n_bootstraps=12, random_state=0
        ),
    )
    np.testing.assert_allclose(
        reloaded.get_statistical_nulls("logreg")["logreg"]["accuracy"]["values"],
        in_memory.get_statistical_nulls("logreg")["logreg"]["accuracy"]["values"],
    )
    html = make_decoding_result_report(
        reloaded,
        sections=["overview", "statistical"],
        asset_urls={"plotly": "", "tailwind": "", "pako": ""},
    ).render()
    assert "classification" in html and "group_id" in html
    assert "between whole 'custom' units" in html


def test_temporal_fit_round_trip_through_sweep_matches_in_memory(tmp_path):
    rng = np.random.default_rng(7)
    X, y = rng.normal(size=(20, 3, 4)), np.array([0, 1] * 10)
    X[:, 0, 2] += y * 2.0
    time_axis = [-0.1, 0.0, 0.1, 0.2]
    base = ClassicalModelConfig(estimator="LogisticRegression")
    cfg = ExperimentConfig(
        tag="temporal",
        task="classification",
        random_state=42,
        models={
            "sliding": TemporalDecoderConfig(wrapper="sliding", base=base),
            "generalizing": TemporalDecoderConfig(wrapper="generalizing", base=base),
        },
        metrics=["accuracy"],
        cv=CVConfig(strategy="stratified", n_splits=2, shuffle=True, random_state=42),
        n_jobs=1,
    )
    in_memory = Experiment(cfg.model_copy(deep=True)).run(X, y, time_axis=time_axis)

    sweep_root = tmp_path / "temporal_sweep"
    unit = DecodingUnit(
        experiment_config=cfg,
        X=X,
        y=y,
        output_dir=sweep_root / "temp_fit",
        context={"scope": "cond", "target": "y"},
        run_config={"tag": "temporal"},
        time_axis=time_axis,
        include_p_values=False,
    )
    records, frame = execute_decoding_sweep(
        [unit], [], config={"n_jobs": 1}, output_root=sweep_root
    )
    assert "time_axis" not in frame.columns
    reloaded = read_sweep(sweep_root).result(records[0]["fit"])
    assert reloaded.time_axis == time_axis
    pd.testing.assert_frame_equal(reloaded.summary(), in_memory.summary())
    pd.testing.assert_frame_equal(
        reloaded.get_predictions(), in_memory.get_predictions()
    )
    pd.testing.assert_frame_equal(
        reloaded.get_temporal_score_summary(), in_memory.get_temporal_score_summary()
    )
    pd.testing.assert_frame_equal(
        reloaded.get_generalization_matrix("generalizing"),
        in_memory.get_generalization_matrix("generalizing"),
    )


def test_per_fit_resume_and_table_merge(tmp_path):
    sweep_root = tmp_path / "resume_merge"
    unit_a, unit_b, unit_c = (_unit(sweep_root / name) for name in ("a", "b", "c"))

    # Interrupted batch: fit A wrote its atomic part before sweep_runs.json existed.
    run_decoding_unit(unit_a, parts_dir=sweep_root / ".parts", output_root=sweep_root)
    assert not (sweep_root / "runs" / "sweep_runs.json").exists()
    assert len(list((sweep_root / ".parts").glob("*.part.joblib"))) == 1

    records, _ = execute_decoding_sweep(
        [unit_a, unit_b], [], config={"n_jobs": 1}, output_root=sweep_root
    )
    by_fit = {r["fit"]: r for r in records}
    assert by_fit["a/unit"]["reason"] == "resumed"
    assert by_fit["b/unit"].get("reason") is None
    assert not (sweep_root / ".parts").exists()

    # Narrower rerun adding fit C preserves unvisited A & B without duplicates.
    execute_decoding_sweep([unit_c], [], config={"n_jobs": 1}, output_root=sweep_root)
    sweep = read_sweep(sweep_root)
    assert set(sweep.results["fit"]) == {"a/unit", "b/unit", "c/unit"}
    assert len(sweep.predictions()) == 3 * len(unit_a.y)

    # Overwriting with DummyClassifier (no importances, post-hoc stats only)
    # drops replaced fits from importances.parquet and removes it when empty.
    dummy_cfg = _experiment_config().model_copy(
        update={
            "models": {
                "dummy": ClassicalModelConfig(
                    estimator="DummyClassifier", params={"strategy": "prior"}
                )
            },
            "statistical_assessment": StatisticalAssessmentConfig(enabled=False),
        }
    )
    execute_decoding_sweep(
        [_unit(sweep_root / "a", experiment_config=dummy_cfg, overwrite=True)],
        [],
        config={"n_jobs": 1},
        output_root=sweep_root,
    )
    assert set(pd.read_parquet(sweep_root / "importances.parquet")["fit"]) == {
        "b/unit",
        "c/unit",
    }
    dummy_res = read_sweep(sweep_root).result("a/unit")
    assert dummy_res.summary().index.tolist() == ["dummy"]
    assert "accuracy_p_val" not in dummy_res.summary().columns

    execute_decoding_sweep(
        [
            _unit(sweep_root / name, experiment_config=dummy_cfg, overwrite=True)
            for name in ("b", "c")
        ],
        [],
        config={"n_jobs": 1},
        output_root=sweep_root,
    )
    assert not (sweep_root / "importances.parquet").exists()
    assert len(read_sweep(sweep_root).predictions()) == 3 * len(unit_a.y)


def test_integer_sample_ids_and_groups_preserve_integer_dtype(tmp_path):
    int_ids = np.arange(100, 120, dtype=np.int64)
    int_groups = np.repeat(np.arange(10, 20, dtype=np.int64), 2)
    meta = pd.DataFrame(
        {
            "sample_id": int_ids,
            "group_id": int_groups,
            "Subject": int_groups,
            "Session": ["01"] * len(int_ids),
        }
    )
    sweep_root = tmp_path / "int_sweep"
    unit = _unit(
        sweep_root / "fit_int",
        groups=int_groups,
        sample_ids=int_ids,
        sample_metadata=meta,
    )
    records, _ = execute_decoding_sweep(
        [unit], [], config={"n_jobs": 1}, output_root=sweep_root
    )
    sweep = read_sweep(sweep_root)
    for frame in (
        sweep.predictions(),
        sweep.result(records[0]["fit"]).get_predictions(),
    ):
        assert pd.api.types.is_integer_dtype(frame["SampleID"])
        assert pd.api.types.is_integer_dtype(frame["Group"])


def test_pre_table_sweep_directory_raises_clear_errors(tmp_path):
    no_fit = tmp_path / "no_fit"
    row_no_fit = [{"status": "success", "output_dir": str(no_fit / "u0")}]
    write_json(no_fit / "runs" / "sweep_runs.json", row_no_fit)
    with pytest.raises(ValueError, match="missing 'fit'"):
        read_sweep(no_fit)
    with pytest.raises(ValueError, match="missing the 'fit' column"):
        Sweep(no_fit, pd.DataFrame(row_no_fit), "SUCCESS").predictions()

    no_tables = tmp_path / "no_tables"
    row = [{"status": "success", "fit": "u0", "output_dir": str(no_tables / "u0")}]
    write_json(no_tables / "runs" / "sweep_runs.json", row)
    with pytest.raises(FileNotFoundError, match="no run tables"):
        read_sweep(no_tables)
    sweep = Sweep(no_tables, pd.DataFrame(row), "SUCCESS")
    with pytest.raises(FileNotFoundError, match=r"predictions\.parquet"):
        sweep.predictions()
    with pytest.raises(FileNotFoundError, match="missing run tables"):
        sweep.result("u0")


def test_job_budget_is_shared_between_units():
    assert allocate_outer_inner(32, 2580) == (32, 1)
    assert allocate_outer_inner(32, 4) == (4, 8)
    assert allocate_outer_inner(32, 1) == (1, 32)


def test_allocate_inner_jobs_splits_budget_across_fold_and_tuning_levels():
    cfg = _experiment_config().model_copy(
        update={
            "cv": CVConfig(
                strategy="stratified_group_kfold",
                n_splits=5,
                shuffle=True,
                random_state=42,
                group_key="group_id",
            ),
            "tuning": TuningConfig(enabled=True, scoring="accuracy"),
        }
    )

    reallocated = allocate_inner_jobs(cfg, 32)

    # Handing 32 to both the 5-fold outer loop and each fold's grid search
    # would oversubscribe by 5x; the two levels must instead multiply to at
    # most the original budget.
    assert reallocated.n_jobs == 5
    assert reallocated.tuning.n_jobs == 6
    assert reallocated.n_jobs * reallocated.tuning.n_jobs <= 32


def test_allocate_inner_jobs_with_more_splits_than_jobs():
    cfg = _experiment_config().model_copy(
        update={
            "cv": CVConfig(
                strategy="stratified_group_kfold",
                n_splits=10,
                shuffle=True,
                random_state=42,
                group_key="group_id",
            ),
            "tuning": TuningConfig(enabled=True, scoring="accuracy"),
        }
    )

    reallocated = allocate_inner_jobs(cfg, 4)

    assert reallocated.n_jobs == 4
    assert reallocated.tuning.n_jobs == 1


def test_unit_predictions_averages_windows_and_keeps_columns(tmp_path):
    pairs = np.repeat([0, 0, 1, 1, 2, 3, 3, 4, 4, 5], 2)
    unit = _unit(tmp_path / "u", groups=pairs, inferential_unit="Subject")
    unit.sample_metadata["group_id"] = pairs
    execute_decoding_sweep([unit], [], config={"n_jobs": 1}, output_root=tmp_path)
    sweep = read_sweep(tmp_path)
    out = sweep.unit_predictions(unit="Subject", keep=("Group",))
    by_unit, uid = sweep.predictions().groupby("Subject", sort=False), out["Subject"]
    assert len(out) == 10 and list(out["Group"]) == list(by_unit["Group"].first()[uid])
    np.testing.assert_allclose(out["y_proba_1"], by_unit["y_proba_1"].mean()[uid])
    pd.testing.assert_frame_equal(
        unit_predictions(sweep.predictions(), unit="Subject", keep=("Group",)), out
    )
    bare = sweep.predictions().drop(columns=["fit", "Model"])
    for dropped in (bare, sweep.predictions().drop(columns=["fit"])):
        with pytest.raises(KeyError):
            unit_predictions(dropped, unit="Subject", keep=("Group",))
    pd.testing.assert_frame_equal(
        unit_predictions(bare, unit="Subject", by=(), keep=("Group",)),
        out.drop(columns=["fit", "Model"]),
    )

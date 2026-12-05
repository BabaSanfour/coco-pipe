import numpy as np
import pandas as pd
import pytest

from coco_pipe.decoding import ExperimentResult, stamp_primary_metric
from coco_pipe.io.quality import QCResult, SubjectDropRecord
from coco_pipe.report.core import Report, Section
from coco_pipe.report.decoding_sweep import (
    add_paired_prediction_tests,
    add_scientific_overview,
    build_classical_taxonomy_sections,
    build_comparison_section,
    collect_mode_results,
    collect_results,
    enrich_head_to_head_frame,
    failures_section,
    feature_selection_section,
    flat_section,
    hp_tuning_section,
    leaderboard_section,
    make_decoding_report,
    make_decoding_sweep_report,
    make_head_to_head_report,
    paired_delta_vs_baseline,
    prepare_sweep_frame,
    summary_collection,
)
from coco_pipe.report.elements import InteractiveTableElement
from coco_pipe.report.qc import build_qc_section
from coco_pipe.report.tables import make_cv_signature, signature_compatibility
from tests.fixtures.synthetic_result import (
    make_synthetic_result,
    make_synthetic_sweep,
)


def test_summary_collection_adds_descriptor_family_and_sensor():
    frame = pd.DataFrame(
        [
            {
                "status": "success",
                "scope": "EO",
                "target": "adhd",
                "analysis_mode": "descriptor_sensor",
                "unit_name": "log_abs_alpha",
                "unit_key": "log_abs_alpha_Fz",
                "model": "rf",
                "primary_metric": 0.62,
            }
        ]
    )

    collection = summary_collection(
        frame,
        descriptor_family={"log_abs_alpha": "log_abs"},
        include_sensor=True,
    )

    assert collection is not None
    row = collection.summary.iloc[0]
    assert row["Model"] == "rf"
    assert row["descriptor_family"] == "log_abs"
    assert row["sensor"] == "Fz"


def test_paired_delta_vs_baseline_skips_incompatible_groups():
    frame = pd.DataFrame(
        [
            {
                "scope": "EO",
                "target": "adhd",
                "comparison_family": "descriptor_flat_baseline",
                "model_label": "logreg",
                "primary_metric": 0.6,
            },
            {
                "scope": "EO",
                "target": "adhd",
                "comparison_family": "foundation_linear_probe",
                "model_label": "labram",
                "primary_metric": 0.67,
            },
            {
                "scope": "EC",
                "target": "adhd",
                "comparison_family": "descriptor_flat_baseline",
                "model_label": "logreg",
                "primary_metric": 0.61,
            },
            {
                "scope": "EC",
                "target": "adhd",
                "comparison_family": "foundation_linear_probe",
                "model_label": "labram",
                "primary_metric": 0.7,
            },
        ]
    )

    delta = paired_delta_vs_baseline(
        frame,
        group_columns=("scope", "target"),
        baseline_family="descriptor_flat_baseline",
        compatible_lookup={("EO", "adhd"): True, ("EC", "adhd"): False},
    )

    assert len(delta) == 1
    assert delta.loc[0, "scope"] == "EO"
    assert (
        delta.loc[0, "comparison_pair"] == "foundation_linear_probe | labram - logreg"
    )
    assert delta.loc[0, "comparison_delta"] == pytest.approx(0.07)


def test_paired_delta_success_path():
    collection = collect_results(
        [
            ({"comparison": name}, make_synthetic_result(n_models=1, n_times=1))
            for name in ("A", "B")
        ],
        by=("comparison",),
    )
    collection.summary = pd.DataFrame(
        {
            "comparison": ["A", "B"],
            "delta": [0.02, -0.01],
            "ci_lower": [0.0, -0.03],
            "ci_upper": [0.04, 0.01],
            "_status": ["success", "success"],
        }
    )
    section = build_comparison_section(
        collection, kind="paired_delta", axis="comparison", value="delta"
    )
    assert section is not None and section.children


def test_paired_delta_rejects_mismatched_cv_designs():
    frame = pd.DataFrame(
        {
            "comparison": ["A", "B"],
            "delta": [0.02, -0.01],
            "cv_signature": ["groupkfold-5", "groupkfold-10"],
            "_status": ["success", "success"],
        }
    )
    collection = collect_results(
        [
            (
                {"comparison": name},
                make_synthetic_result(n_models=1, n_times=1),
            )
            for name in ("A", "B")
        ],
        by=("comparison",),
    )
    collection.summary = frame

    section = build_comparison_section(
        collection,
        kind="paired_delta",
        axis="comparison",
        value="delta",
    )

    assert section is not None
    assert "Incompatible comparison design" in section.render()


def _interactive_tables(element):
    """Recursively collect InteractiveTableElement instances under *element*."""
    found = []
    if isinstance(element, InteractiveTableElement):
        found.append(element)
    for child in getattr(element, "children", []):
        found.extend(_interactive_tables(child))
    return found


def _sweep_frame():
    """A small classical decoding-sweep result frame with successes + a failure."""
    return pd.DataFrame(
        [
            {
                "status": "success",
                "scope": "EO",
                "condition": "rest",
                "target": "adhd",
                "analysis_mode": "sensor",
                "unit_name": "Fz",
                "family": "sensor",
                "subfamily": "frontal",
                "model": "rf",
                "model_key": "rf",
                "train_mode": "scratch",
                "selection_mode": "baseline",
                "primary_metric_name": "balanced_accuracy",
                "primary_metric": 0.71,
                "p_value": 0.01,
                "p_value_fdr": 0.02,
                "significant_fdr": True,
            },
            {
                "status": "success",
                "scope": "EO",
                "condition": "rest",
                "target": "adhd",
                "analysis_mode": "sensor",
                "unit_name": "Cz",
                "family": "sensor",
                "subfamily": "central",
                "model": "svm",
                "model_key": "svm",
                "train_mode": "scratch",
                "selection_mode": "sfs",
                "primary_metric_name": "balanced_accuracy",
                "primary_metric": 0.66,
                "p_value": 0.04,
                "p_value_fdr": 0.05,
                "significant_fdr": False,
            },
            {
                "status": "failed",
                "scope": "EO",
                "condition": "rest",
                "target": "adhd",
                "analysis_mode": "sensor",
                "unit_name": "Pz",
                "family": "sensor",
                "subfamily": "parietal",
                "model": "rf",
                "model_key": "rf",
                "train_mode": "scratch",
                "selection_mode": "baseline",
                "primary_metric_name": "balanced_accuracy",
                "primary_metric": float("nan"),
                "reason": "not enough samples",
            },
        ]
    )


def test_leaderboard_section_ranks_and_applies_labels():
    section = leaderboard_section(
        _sweep_frame(),
        title="Primary Leaderboard",
        table_title="Best per unit",
        filters={"analysis_mode": "sensor"},
        comparison_axis="model",
        group_by=("scope",),
    )

    assert section is not None
    tables = _interactive_tables(section)
    assert tables, "leaderboard should render an interactive table"
    columns = list(tables[0].data.columns)
    # Columns are relabeled for display (no raw sweep column names remain).
    assert "Primary Score" in columns
    assert "primary_metric" not in columns
    assert section.children[-1] is not tables[0]  # score-comparison sub-section added


def test_leaderboard_section_returns_none_when_filter_column_missing():
    assert (
        leaderboard_section(
            _sweep_frame(),
            title="t",
            table_title="tt",
            filters={"does_not_exist": 1},
            comparison_axis="model",
            group_by=(),
        )
        is None
    )


def test_failures_section_lists_only_non_success_rows():
    section = failures_section(_sweep_frame())

    assert section is not None
    tables = _interactive_tables(section)
    assert len(tables) == 1
    display = tables[0].data
    assert len(display) == 1  # only the failed Pz row
    assert "Status" in display.columns
    assert "status" not in display.columns


def test_failures_section_returns_none_when_all_successful():
    frame = _sweep_frame()
    frame = frame[frame["status"] == "success"].reset_index(drop=True)
    assert failures_section(frame) is None


def test_feature_selection_section_selects_non_baseline_rows():
    section = feature_selection_section(_sweep_frame(), feature_metadata=None)

    assert section is not None
    tables = _interactive_tables(section)
    assert tables
    display = tables[0].data
    assert len(display) == 1  # only the sfs (non-baseline, successful) Cz row
    assert "Feature Selection" in display.columns


def test_feature_selection_section_returns_none_without_non_baseline():
    frame = _sweep_frame()
    frame["selection_mode"] = "baseline"
    assert feature_selection_section(frame, feature_metadata=None) is None


def test_add_scientific_overview_builds_cards_and_strategy():
    report = Report("Overview")
    add_scientific_overview(
        report,
        _sweep_frame(),
        dataset_name="DemoDS",
        kind="classical",
        strategy_note="Flat baseline is the primary comparison.",
    )

    assert len(report.children) == 1
    html = report.render()
    assert "Scientific Overview" in html
    assert "DemoDS" in html
    assert "Flat baseline is the primary comparison." in html


def test_add_scientific_overview_empty_frame_uses_message():
    report = Report("Overview")
    add_scientific_overview(
        report,
        pd.DataFrame(),
        dataset_name="DemoDS",
        kind="foundation",
        strategy_note="unused",
        empty_message="No units were produced for this run.",
    )

    assert len(report.children) == 1
    assert "No units were produced for this run." in report.render()


def test_flat_section_builds_from_persisted_results(tmp_path):
    frame_rows = []
    fit_results = {}
    for unit in ("Fz", "Cz"):
        result = make_synthetic_result(n_models=2, n_times=1)
        fit_results[unit] = result
        # One row per model with its summary metrics, as a sweep records them.
        for row in result.summary().reset_index().to_dict("records"):
            frame_rows.append(
                stamp_primary_metric(
                    {
                        "status": "success",
                        "scope": "EO",
                        "target": "adhd",
                        "analysis_mode": "sensor",
                        "unit_name": unit,
                        "fit": unit,
                        "model": row.pop("Model"),
                        **row,
                    }
                )
            )
    sweep = make_synthetic_sweep(tmp_path, fit_results, frame_rows)

    section = flat_section(
        sweep.results,
        sweep=sweep,
        scope_label="EO",
        feature_metadata=None,
        kind="model_bars",
        title_prefix="Sensors",
        group_by=(),
        axis="unit_name",
    )

    assert section is not None


def test_flat_section_returns_none_without_successful_results():
    frame = pd.DataFrame(
        [
            {
                "status": "failed",
                "scope": "EO",
                "target": "adhd",
                "analysis_mode": "sensor",
                "unit_name": "Fz",
                "output_dir": "/nonexistent",
            }
        ]
    )
    assert (
        flat_section(
            frame,
            scope_label="EO",
            feature_metadata=None,
            kind="model_bars",
            title_prefix="Sensors",
            group_by=(),
            axis="unit_name",
        )
        is None
    )


def test_make_decoding_sweep_report_runs_skeleton_in_order():
    frame = _sweep_frame()
    seen = {}

    def body(report, body_frame):
        seen["called"] = True
        report.add_section(Section("Custom Body"))

    report = make_decoding_sweep_report(
        [],
        frame=frame,
        title="Sweep",
        kind="classical",
        dataset_name="DemoDS",
        strategy_note="Flat baseline is primary.",
        leaderboards=[
            {
                "title": "Primary Leaderboard",
                "table_title": "Flat baseline",
                "filters": {"analysis_mode": "sensor"},
                "comparison_axis": "model",
                "group_by": ("scope",),
            }
        ],
        body=body,
        asset_urls={"plotly": "", "tailwind": "", "pako": ""},
    )
    titles = [child.title for child in report.children]
    assert seen.get("called") is True
    assert titles[0] == "Scientific Overview"
    assert "Custom Body" in titles
    # failures section (the frame has a failed row) comes last
    assert titles[-1] == "Skipped and Failed Units"


def test_make_decoding_sweep_report_empty_skips_body():
    called = {"body": False}

    def body(report, body_frame):
        called["body"] = True

    report = make_decoding_sweep_report(
        [],
        title="Sweep",
        kind="foundation",
        strategy_note="note",
        empty_message="No units were produced.",
        body=body,
        asset_urls={"plotly": "", "tailwind": "", "pako": ""},
    )
    assert called["body"] is False
    assert "No units were produced." in report.render()


def _classical_sweep(tmp_path, scope="EO"):
    rows = []
    fit_results = {}
    for unit in ("Fz", "Cz"):
        fit_id = f"{scope}/{unit}"
        fit_results[fit_id] = make_synthetic_result(n_models=2, n_times=1)
        rows.append(
            {
                "status": "success",
                "scope": scope,
                "target": "adhd",
                "analysis_mode": "flat",
                "selection_mode": "baseline",
                "unit_name": unit,
                "model": "logreg",
                "balanced_accuracy_mean": 0.7,
                "fit": fit_id,
            }
        )
    return rows, make_synthetic_sweep(tmp_path, fit_results, rows)


def test_make_decoding_report_classical_builds_overview_and_taxonomy(tmp_path):
    rows, sweep = _classical_sweep(tmp_path)
    report = make_decoding_report(
        rows,
        sweep=sweep,
        title="Classical",
        scope_order=["EO"],
        asset_urls={"plotly": "", "tailwind": "", "pako": ""},
    )
    titles = [child.title for child in report.children]
    assert titles[0] == "Scientific Overview"
    # the classical taxonomy body renders one section per scope
    assert "EO" in titles


def test_make_decoding_report_flags_missing_configured_scope(tmp_path):
    # A configured scope with no rows is kept and flagged, not dropped.
    rows, sweep = _classical_sweep(tmp_path)
    report = make_decoding_report(
        rows,
        sweep=sweep,
        title="Classical",
        scope_order=["EO", "EC"],
        asset_urls={"plotly": "", "tailwind": "", "pako": ""},
    )
    assert "The full analysis is missing or incomplete." in report.render()


def test_make_decoding_report_summary_detail(tmp_path):
    fit_specs = [
        ("flat", "baseline", "all_features", "model_1", 0.72),
        ("flat", "sfs", "all_features", "model_1", 0.70),
        ("sensor", "baseline", "Fz", "model_1", 0.66),
        ("sensor", "baseline", "Cz", "model_1", 0.64),
        ("descriptor", "baseline", "alpha", "model_1", 0.61),
    ]
    rows = []
    fit_results = {}
    for mode, selection, unit, model, score in fit_specs:
        fit_id = f"EO/{mode}/{selection}/{unit}"
        fit_results[fit_id] = make_synthetic_result(n_models=2, n_times=1)
        rows.append(
            {
                "status": "success",
                "scope": "EO",
                "target": "adhd",
                "analysis_mode": mode,
                "selection_mode": selection,
                "unit_name": unit,
                "model": model,
                "balanced_accuracy_mean": score,
                "p_value": 0.01,
                "p_value_fdr": 0.02,
                "significant_fdr": True,
                "fit": fit_id,
            }
        )
    rows.append(
        {
            "status": "failed",
            "scope": "EO",
            "target": "adhd",
            "analysis_mode": "sensor",
            "selection_mode": "baseline",
            "unit_name": "Pz",
            "model": "model_1",
            "balanced_accuracy_mean": float("nan"),
            "reason": "insufficient samples",
        }
    )
    sweep = make_synthetic_sweep(tmp_path, fit_results, rows)
    qc_section = build_qc_section(
        QCResult(
            n_obs_in=10,
            n_obs_out=8,
            per_family_dropped={
                "band": [
                    SubjectDropRecord(
                        subject_id="sub-01", outlier_fraction=0.8, n_outlier_features=4
                    )
                ]
            },
            subject_outlier_burden=pd.DataFrame({"outlier_fraction": [0.1, 0.2, 0.8]}),
            family_qc=pd.DataFrame({"family": ["band"], "status": ["pass"]}),
        )
    )
    qc_titles_before = [getattr(child, "title", None) for child in qc_section.children]
    assets = {"plotly": "", "tailwind": "", "pako": ""}

    summary_html = make_decoding_report(
        rows,
        sweep=sweep,
        scope_order=["EO"],
        pre_sections=[qc_section],
        detail="summary",
        asset_urls=assets,
    ).render()

    assert [getattr(child, "title", None) for child in qc_section.children] == (
        qc_titles_before
    )
    for expected in (
        "Scientific Overview",
        "QC Funnel Summary",
        "Per-Group Retention",
        "Family-Level Quality Summary",
        "Mean per-epoch outlier burden",
        "Primary Leaderboard",
        "Primary Leaderboard: score comparison",
        "Flat baseline leaderboard",
        "Full Analysis: All Sensors x All Features",
        "Sensor-wise Analyses",
        "Single Descriptor (all stats): All Sensors",
        "Skipped and Failed Units",
    ):
        assert expected in summary_html
    for omitted in (
        "Show result diagnostics",
        "Show top selected-feature diagnostics",
        "ROC Curve",
        "Confusion Matrix",
        "Comparison Data",
        "Conditional Drops",
        "Hyperparameter Tuning",
    ):
        assert omitted not in summary_html

    full_html = make_decoding_report(
        rows,
        sweep=sweep,
        scope_order=["EO"],
        pre_sections=[qc_section],
        detail="full",
        asset_urls=assets,
    ).render()
    for present_in_full in (
        "Show result diagnostics",
        "ROC Curve",
        "Confusion Matrix",
        "Comparison Data",
        "Conditional Drops",
        "Hyperparameter Tuning",
    ):
        assert present_in_full in full_html
    assert len(summary_html) < len(full_html)

    with pytest.raises(ValueError, match="detail"):
        make_decoding_report(rows, detail="invalid")


def test_build_classical_taxonomy_sections_needs_analysis_mode():
    report = Report(title="x", asset_urls={"plotly": "", "tailwind": "", "pako": ""})
    build_classical_taxonomy_sections(report, pd.DataFrame([{"scope": "EO"}]))
    assert report.children == []


def test_hp_tuning_section_renders_for_tuned_runs(tmp_path):
    rows, sweep = _classical_sweep(tmp_path)
    section = hp_tuning_section(pd.DataFrame(rows), sweep=sweep)
    assert section is not None
    assert section.title == "Hyperparameter Tuning"


def test_hp_tuning_section_returns_none_without_output_dirs():
    # No loadable artifacts -> nothing to inspect -> section omitted.
    frame = pd.DataFrame(
        [{"status": "success", "analysis_mode": "flat", "primary_metric": 0.7}]
    )
    assert hp_tuning_section(frame) is None


def test_prepare_sweep_frame_defaults_scope_and_primary_metric():
    frame = prepare_sweep_frame(
        [{"target": "adhd", "balanced_accuracy_mean": 0.7}],
        scope_from=None,
        default_scope="all",
    )
    assert (frame["scope"] == "all").all()
    assert "primary_metric" in frame.columns


_SIGNATURE = {
    "cv_strategy": "stratified_group_kfold",
    "effective_n_splits": 5,
    "cv_random_state": 42,
    "cohort_signature": "same-samples",
}


def _head_to_head_frame(signature=_SIGNATURE):
    return pd.DataFrame(
        [
            {
                "comparison_family": "descriptor_flat_baseline",
                "scope": "EO",
                "condition": "EO",
                "target": "adhd",
                "model": "logreg",
                "primary_metric": 0.60,
                "primary_metric_name": "balanced_accuracy",
                **signature,
            },
            {
                "comparison_family": "foundation_linear_probe",
                "scope": "EO",
                "condition": "EO",
                "target": "adhd",
                "model_key": "labram",
                "primary_metric": 0.70,
                "primary_metric_name": "balanced_accuracy",
                **signature,
            },
        ]
    )


def test_enrich_head_to_head_frame_derives_labels():
    enriched = enrich_head_to_head_frame(_head_to_head_frame())
    assert "comparison_label" in enriched.columns
    assert "model_label" in enriched.columns
    assert set(enriched["model_label"]) == {"logreg", "labram"}


def test_make_head_to_head_report_builds_sections():
    report = make_head_to_head_report(
        _head_to_head_frame(),
        baseline_family="descriptor_flat_baseline",
        group_columns=("scope", "target"),
        title="Head-to-Head",
        asset_urls={"plotly": "", "tailwind": "", "pako": ""},
    )
    html = report.render()
    assert "Head-to-Head Comparison" in html
    assert "Head-to-Head Accuracy" in html
    assert "Paired Delta vs descriptor_flat_baseline" in html


def test_head_to_head_without_signatures_reports_no_paired_delta():
    # Rows that record no CV/cohort design are unverified, not compatible.
    report = make_head_to_head_report(
        _head_to_head_frame(signature={}),
        baseline_family="descriptor_flat_baseline",
        group_columns=("scope", "target"),
        title="Head-to-Head",
        asset_urls={"plotly": "", "tailwind": "", "pako": ""},
    )
    html = report.render()
    assert "Paired Delta vs descriptor_flat_baseline" not in html
    assert "Paired Comparisons Limited" in html


def test_signature_compatibility_requires_every_field_on_every_row():
    frame = _head_to_head_frame()
    frame.loc[1, "cohort_signature"] = np.nan
    compatibility = signature_compatibility(frame, ("scope", "target"))
    assert not compatibility.loc[0, "paired_compatible"]
    assert "cohort_signature missing" in compatibility.loc[0, "mismatched_fields"]

    frame.loc[1, "cohort_signature"] = "other-samples"
    compatibility = signature_compatibility(frame, ("scope", "target"))
    assert not compatibility.loc[0, "paired_compatible"]
    assert compatibility.loc[0, "mismatched_fields"] == "cohort_signature"

    assert signature_compatibility(_head_to_head_frame(), ("scope", "target")).loc[
        0, "paired_compatible"
    ]


def test_make_cv_signature_leaves_incomplete_rows_unsigned():
    frame = pd.DataFrame(
        {
            "cv_strategy": ["stratified_group_kfold", np.nan],
            "effective_n_splits": [5, np.nan],
            "cv_random_state": [42, np.nan],
        }
    )
    signature = make_cv_signature(frame)
    assert signature.iloc[0] == "stratified_group_kfold | 5 | 42"
    assert pd.isna(signature.iloc[1])


def _prediction_result(model, y_pred):
    """Build a result holding only predictions, two folds over up to six samples."""
    n = len(y_pred)
    folds = np.array([0, 0, 1, 1, 0, 1])[:n]
    predictions = [
        {
            "sample_index": np.flatnonzero(folds == fold),
            "sample_id": np.array([f"s{i}" for i in np.flatnonzero(folds == fold)]),
            "group": np.array(["g0", "g0", "g1", "g1", "g2", "g2"])[:n][folds == fold],
            "y_true": np.array([0, 1, 0, 1, 0, 1])[:n][folds == fold],
            "y_pred": np.asarray(y_pred)[folds == fold],
        }
        for fold in (0, 1)
    ]
    return ExperimentResult({model: {"metrics": {}, "predictions": predictions}})


def test_paired_deltas_carry_a_paired_permutation_p_value(tmp_path):
    # The challenger's folds differ from the baseline's; pairing is by sample.
    sweep = make_synthetic_sweep(
        tmp_path,
        {
            "base": _prediction_result("logreg", [0, 0, 0, 0, 0, 0]),
            "probe": _prediction_result("labram", [0, 1, 0, 1, 0, 1]),
        },
        [],
    )
    frame = _head_to_head_frame()
    frame["fit"] = ["base", "probe"]
    frame.loc[1, "model"] = "labram"

    delta = add_paired_prediction_tests(
        paired_delta_vs_baseline(
            enrich_head_to_head_frame(frame),
            group_columns=("scope", "target"),
            baseline_family="descriptor_flat_baseline",
            compatible_lookup={("EO", "adhd"): True},
        ),
        sweeps=sweep,
        n_permutations=50,
    )

    assert delta.loc[0, "paired_test_note"] == ""
    assert 0 < delta.loc[0, "paired_p_value"] <= 1
    assert delta.loc[0, "paired_p_value_fdr"] == pytest.approx(
        delta.loc[0, "paired_p_value"]
    )


def test_paired_test_refuses_runs_scored_on_different_samples(tmp_path):
    sweep = make_synthetic_sweep(
        tmp_path,
        {
            "base": _prediction_result("logreg", [0] * 6),
            "probe": _prediction_result("labram", [0, 1, 0, 1, 0]),
        },
        [],
    )
    delta = pd.DataFrame(
        [
            {
                "model": "labram",
                "fit": "probe",
                "primary_metric_name": "balanced_accuracy",
                "baseline_model": "logreg",
                "baseline_fit": "base",
            }
        ]
    )
    tested = add_paired_prediction_tests(delta, sweeps=sweep, n_permutations=10)
    assert pd.isna(tested.loc[0, "paired_p_value"])
    assert "same samples" in tested.loc[0, "paired_test_note"]


def test_make_head_to_head_report_handles_empty():
    report = make_head_to_head_report(
        pd.DataFrame(),
        baseline_family="descriptor_flat_baseline",
        title="Head-to-Head",
        asset_urls={"plotly": "", "tailwind": "", "pako": ""},
    )
    assert "Head-to-Head Comparison" in report.render()


def test_collect_mode_results_loads_successful_unique_artifacts(tmp_path):
    rows = [
        {
            "status": "success",
            "scope": "EO",
            "target": "adhd",
            "analysis_mode": "sensor",
            "unit_name": "Fz",
            "fit": "unit",
        },
        {
            "status": "failed",
            "scope": "EO",
            "target": "adhd",
            "analysis_mode": "sensor",
            "unit_name": "Cz",
            "fit": "failed",
        },
    ]
    sweep = make_synthetic_sweep(
        tmp_path,
        {"unit": make_synthetic_result(n_models=1, n_times=1)},
        rows,
    )

    collection = collect_mode_results(
        sweep.results,
        sweep=sweep,
        context_columns=("scope", "target", "analysis_mode", "unit_name"),
    )

    assert collection is not None
    assert len(collection.results) == 1
    assert set(collection.summary["unit_name"]) == {"Fz"}
    loaded = collection.result(next(iter(collection.results)))
    assert not loaded.summary().empty

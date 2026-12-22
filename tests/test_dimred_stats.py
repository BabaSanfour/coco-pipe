import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array
from scipy.stats import t

from coco_pipe.dim_reduction.evaluation.result import TrajectoryResult
from coco_pipe.dim_reduction.evaluation.stats import (
    grouped_condition_stats,
    leave_one_out_lag,
    paired_condition_stats,
    permutation_covariate_cluster_table,
    permutation_familywise_separation_auc,
    permutation_null_separation_auc,
    window_mask,
)
from coco_pipe.utils import permute_labels_within_strata


def test_paired_condition_stats():
    data = []
    # metric, condition, subject, value
    for sub in range(4):
        data.append(
            {"metric": "speed", "condition": "A", "subject": f"s{sub}", "value": sub}
        )
        data.append(
            {
                "metric": "speed",
                "condition": "B",
                "subject": f"s{sub}",
                "value": sub + 1,
            }
        )
        data.append(
            {"metric": "acc", "condition": "A", "subject": f"s{sub}", "value": sub * 2}
        )
        data.append(
            {
                "metric": "acc",
                "condition": "B",
                "subject": f"s{sub}",
                "value": sub * 2 + 0.5,
            }
        )

    df = pd.DataFrame(data)
    result = paired_condition_stats(df, conditions=["A", "B"])

    assert len(result) == 2
    assert set(result["metric"]) == {"speed", "acc"}
    speed_res = result[result["metric"] == "speed"].iloc[0]
    # A - B = sub - (sub + 1) = -1
    assert speed_res["mean_diff"] == -1.0
    assert "p_fdr" in result.columns


def test_grouped_condition_stats():
    data = []
    for sub in range(4):
        # A1 and A2 will be grouped into G1
        data.append(
            {"metric": "speed", "condition": "A1", "subject": f"s{sub}", "value": sub}
        )
        data.append(
            {
                "metric": "speed",
                "condition": "A2",
                "subject": f"s{sub}",
                "value": sub + 2,
            }
        )
        # B will be G2
        data.append(
            {
                "metric": "speed",
                "condition": "B",
                "subject": f"s{sub}",
                "value": sub + 0.5,
            }
        )

    df = pd.DataFrame(data)
    condition_sets = {
        "set1": {
            "G1": ["A1", "A2"],
            "G2": ["B"],
        }
    }
    result = grouped_condition_stats(df, condition_sets=condition_sets)
    assert len(result) == 1
    # G1 mean is (sub + sub + 2) / 2 = sub + 1
    # G2 mean is sub + 0.5
    # diff = (sub + 1) - (sub + 0.5) = 0.5
    assert result.iloc[0]["mean_diff"] == 0.5
    assert result.iloc[0]["set"] == "set1"


def test_grouped_condition_stats_min_pairs():
    df = pd.DataFrame(
        {
            "subject": [1, 2],
            "condition": ["A", "B"],
            "metric": ["speed", "speed"],
            "value": [1.0, 2.0],
        }
    )
    sets = {"Set1": {"G1": ["A"], "G2": ["B"]}}
    out = grouped_condition_stats(df, sets, min_pairs=3)
    assert len(out) == 0


def test_permutation_null_separation_auc_missing():
    traj = np.zeros((2, 3, 2))
    times = np.array([0, 1, 2])
    subjects = np.array([1, 1])
    conditions = np.array([1, 2])
    res = TrajectoryResult(traj, times, subjects, conditions)
    with pytest.raises(ValueError, match=r"Unknown condition\(s\) \[3\]"):
        permutation_null_separation_auc(res, group_a=[3], group_b=[2])

    # identical trajectories: no permutation changes the AUC
    with pytest.raises(ValueError, match="zero spread"):
        permutation_null_separation_auc(res, group_a=[1], group_b=[2], n_perm=10)


def test_paired_condition_stats_missing_conditions():
    df = pd.DataFrame(
        {
            "subject": ["s1", "s2", "s3"],
            "condition": ["A", "A", "A"],
            "metric": ["speed"] * 3,
            "value": [1.0, 2.0, 3.0],
        }
    )
    out = paired_condition_stats(df, conditions=["A", "B"])
    assert len(out) == 0


def test_paired_condition_stats_min_pairs():
    df = pd.DataFrame(
        {
            "subject": ["s1", "s2", "s1", "s2"],
            "condition": ["A", "A", "B", "B"],
            "metric": ["speed"] * 4,
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    out = paired_condition_stats(df, conditions=["A", "B"], min_pairs=3)
    assert len(out) == 0


def test_grouped_condition_stats_missing_conditions():
    df = pd.DataFrame(
        {
            "subject": ["s1", "s2", "s3"],
            "condition": ["A", "A", "A"],
            "metric": ["speed"] * 3,
            "value": [1.0, 2.0, 3.0],
        }
    )
    sets = {"Set1": {}}
    out = grouped_condition_stats(df, sets)
    assert len(out) == 0

    sets2 = {"Set1": {"G1": ["A"], "G2": ["B"]}}
    out2 = grouped_condition_stats(df, sets2)
    assert len(out2) == 0


def test_permutation_null_separation_auc_window():
    rng = np.random.default_rng(0)
    conditions = np.repeat([1, 2], 10)
    traj = rng.normal(size=(20, 5, 2))
    traj[conditions == 2, :, 0] += 4
    times = np.arange(5.0)
    res = TrajectoryResult(traj, times, np.arange(20), conditions)
    obs, null, _ = permutation_null_separation_auc(
        res, group_a=[1], group_b=[2], n_perm=10, window=(0.5, 2.5)
    )
    curve = np.linalg.norm(
        traj[conditions == 1].mean(axis=0) - traj[conditions == 2].mean(axis=0), axis=-1
    )
    assert obs == pytest.approx(np.trapezoid(curve[1:3], times[1:3]))
    assert null.shape == (10,)


# --- permutation p-values -------------------------------------------------------

CONTRASTS = [(["famous", "unfamiliar"], "scrambled"), ("famous", "unfamiliar")]


def _band_family(effect, seed=0, n_subjects=8, n_trials=3):
    """Two bands of the same trials; ``scrambled`` sits ``effect`` away in alpha."""
    rng = np.random.default_rng(seed)
    conditions = np.tile(
        np.repeat(["famous", "unfamiliar", "scrambled"], n_trials), n_subjects
    )
    subjects = np.repeat([f"s{i}" for i in range(n_subjects)], 3 * n_trials)
    times = np.linspace(0, 1, 15)

    def band(scale):
        traj = rng.normal(size=(conditions.size, times.size, 3))
        traj[conditions == "scrambled", :, 0] += scale * effect
        return TrajectoryResult(traj, times, subjects, conditions)

    return {"alpha": band(1.0), "beta": band(0.0)}


SPEED = (["fast-easy", "fast-hard"], ["slow-easy", "slow-hard"])


def _speed_by_class(speed_effect, seed=0, scale=1.0, class_effect=3.0):
    """Speed x class conditions with a large class effect.

    Returns the result, the subject of each trial and its subject x class
    stratum, inside which only the speed label can move.
    """
    rng = np.random.default_rng(seed)
    names = np.array(["fast-easy", "fast-hard", "slow-easy", "slow-hard"])
    conditions = np.tile(np.repeat(names, 3), 8)
    subjects = np.repeat([f"s{i}" for i in range(8)], 12)
    speed, cls = np.array([c.split("-") for c in conditions]).T
    traj = rng.normal(size=(conditions.size, 15, 3))
    traj[cls == "hard", :, 0] += class_effect
    traj[speed == "slow", :, 1] += speed_effect
    result = TrajectoryResult(traj * scale, np.linspace(0, 1, 15), subjects, conditions)
    return result, subjects, np.char.add(subjects, cls)


def test_a_known_separation_gets_the_smallest_p():
    family = _band_family(effect=3.0)
    subjects = family["alpha"].subjects
    table, max_null, null_aucs = permutation_familywise_separation_auc(
        family, CONTRASTS, strata=subjects, n_perm=99
    )
    p = table.set_index(["key", "contrast"])["p_fwer"]
    assert p["alpha", "famous+unfamiliar_vs_scrambled"] == pytest.approx(1 / 100)
    assert p["beta", "famous_vs_unfamiliar"] > 0.2
    assert max_null.shape == (99,)
    assert null_aucs.shape == (99, 2, 2)

    _, _, p_single = permutation_null_separation_auc(
        family["alpha"],
        ["famous", "unfamiliar"],
        ["scrambled"],
        n_perm=99,
        strata=subjects,
    )
    assert p_single == pytest.approx(1 / 100)


def test_p_values_are_uniform_under_exchangeable_labels():
    smallest_fwer, single = [], []
    for seed in range(100):
        family = _band_family(effect=0.0, seed=seed)
        rng = np.random.default_rng(seed)
        table, _, _ = permutation_familywise_separation_auc(
            family, CONTRASTS, strata=family["alpha"].subjects, n_perm=49, rng=rng
        )
        smallest_fwer.append(table["p_fwer"].min())
        single.append(
            permutation_null_separation_auc(
                family["alpha"], "famous", "unfamiliar", n_perm=49, rng=rng
            )[2]
        )
    # 100 draws: the mean of uniform p-values has sd 0.029, P(p <= 0.1) sd 0.03
    for p_values in (np.array(smallest_fwer), np.array(single)):
        assert 0.41 < p_values.mean() < 0.59
        assert 0.01 < np.mean(p_values <= 0.1) < 0.19


def test_strata_keep_the_other_factors_fixed():
    # no speed effect: swapping speed across classes puts the class effect in
    # the null, which then is too wide; within subject x class it is not
    p_by_subject, p_by_class = [], []
    for seed in range(60):
        result, subjects, subject_class = _speed_by_class(0.0, seed=seed)
        for strata, p_values in ((subjects, p_by_subject), (subject_class, p_by_class)):
            p_values.append(
                permutation_null_separation_auc(
                    result,
                    *SPEED,
                    n_perm=49,
                    strata=strata,
                    rng=np.random.default_rng(seed),
                )[2]
            )
    # measured: mean p 0.80 within subject, 0.51 within subject x class
    assert np.mean(p_by_subject) > 0.7
    assert 0.41 < np.mean(p_by_class) < 0.59

    # and a small speed effect is found only with the right strata
    result, subjects, subject_class = _speed_by_class(0.5)
    p_subject = permutation_null_separation_auc(
        result, *SPEED, n_perm=199, strata=subjects
    )[2]
    p_class = permutation_null_separation_auc(
        result, *SPEED, n_perm=199, strata=subject_class
    )[2]
    assert p_class == pytest.approx(1 / 200)
    assert p_subject > 0.1


def test_standardising_lets_every_member_reach_significance():
    # one PCA per band: alpha carries the effect, beta is noise ten times larger
    alpha, _, subject_class = _speed_by_class(1.0, seed=1)
    beta, _, _ = _speed_by_class(0.0, seed=2, scale=10.0)
    family = {"alpha": alpha, "beta": beta}

    def p_alpha(standardize):
        table, _, _ = permutation_familywise_separation_auc(
            family, [SPEED], strata=subject_class, n_perm=199, standardize=standardize
        )
        return table.set_index("key").loc["alpha", "p_fwer"]

    assert p_alpha(standardize=True) == pytest.approx(1 / 200)
    assert p_alpha(standardize=False) > 0.5  # beta's raw AUCs set the maximum


def test_the_max_null_is_the_maximum_over_standardised_member_nulls():
    family = _band_family(effect=1.0)
    table, max_null, null_aucs = permutation_familywise_separation_auc(
        family, CONTRASTS, strata=family["alpha"].subjects, n_perm=30
    )
    z_null = (null_aucs - null_aucs.mean(axis=0)) / null_aucs.std(axis=0, ddof=1)
    np.testing.assert_allclose(max_null, z_null.max(axis=(1, 2)))
    np.testing.assert_allclose(
        table["z"], (table["observed_auc"] - table["null_mean"]) / table["null_sd"]
    )


def test_one_relabelling_per_permutation_is_shared_across_the_family():
    alpha = _band_family(effect=1.0)["alpha"]
    # two identical members: shared relabellings give them identical AUCs
    family = {
        "a": alpha,
        "b": TrajectoryResult(
            alpha.trajectories.copy(), alpha.times, alpha.subjects, alpha.conditions
        ),
    }
    _, max_null, null_aucs = permutation_familywise_separation_auc(
        family,
        CONTRASTS,
        strata=alpha.subjects,
        n_perm=30,
        rng=np.random.default_rng(5),
        standardize=False,
    )
    np.testing.assert_array_equal(null_aucs[:, 0], null_aucs[:, 1])
    nulls = [
        permutation_null_separation_auc(
            alpha, a, b, n_perm=30, rng=np.random.default_rng(5), strata=alpha.subjects
        )[1]
        for a, b in CONTRASTS
    ]
    np.testing.assert_array_equal(max_null, np.maximum(*nulls))


def test_strata_per_contrast_draw_one_relabelling_per_contrast():
    alpha = _band_family(effect=1.0)["alpha"]
    twice = [CONTRASTS[0], CONTRASTS[0]]
    _, _, shared = permutation_familywise_separation_auc(
        {"alpha": alpha}, twice, strata=alpha.subjects, n_perm=20
    )
    _, _, separate = permutation_familywise_separation_auc(
        {"alpha": alpha}, twice, strata=[alpha.subjects, alpha.subjects], n_perm=20
    )
    np.testing.assert_array_equal(shared[:, 0, 0], shared[:, 0, 1])
    assert not np.array_equal(separate[:, 0, 0], separate[:, 0, 1])
    with pytest.raises(ValueError, match="one row per contrast"):
        permutation_familywise_separation_auc(
            {"alpha": alpha}, twice, strata=[alpha.subjects] * 3, n_perm=5
        )


def test_per_subject_averages_the_subjects_separation_curves():
    result, subjects, subject_class = _speed_by_class(1.0)
    observed, _, _ = permutation_null_separation_auc(
        result, *SPEED, n_perm=5, strata=subject_class, per_subject=True
    )
    slow = np.char.startswith(result.conditions, "slow")
    curves = [
        np.linalg.norm(
            result.trajectories[(subjects == s) & ~slow].mean(axis=0)
            - result.trajectories[(subjects == s) & slow].mean(axis=0),
            axis=-1,
        )
        for s in np.unique(subjects)
    ]
    assert observed == pytest.approx(
        np.trapezoid(np.mean(curves, axis=0), result.times)
    )

    with pytest.raises(ValueError, match="strata nested in subjects"):
        permutation_null_separation_auc(result, *SPEED, n_perm=5, per_subject=True)
    by_class_only = [condition.split("-")[1] for condition in result.conditions]
    with pytest.raises(ValueError, match="strata nested in subjects"):
        permutation_familywise_separation_auc(
            {"r": result}, [SPEED], strata=by_class_only, n_perm=5, per_subject=True
        )


def test_a_missing_point_raises_naming_the_member_and_contrast():
    family = _band_family(effect=0.0)
    family["beta"].trajectories[0, 3] = np.nan
    with pytest.raises(
        ValueError, match=r"of 'beta', 'famous\+unfamiliar_vs_scrambled'"
    ):
        permutation_familywise_separation_auc(
            family, CONTRASTS, strata=family["alpha"].subjects, n_perm=5
        )
    with pytest.raises(ValueError, match="AUC of the contrast is NaN"):
        permutation_null_separation_auc(family["beta"], "famous", "scrambled", n_perm=5)


def test_strata_that_fix_labels_raise_naming_them():
    result, subjects, subject_class = _speed_by_class(1.0)
    # subject x condition by mistake: every stratum holds one condition
    by_condition = np.char.add(subjects, result.conditions)
    with pytest.raises(ValueError, match=r"32 strata hold trials of the contrast"):
        permutation_null_separation_auc(result, *SPEED, n_perm=5, strata=by_condition)
    with pytest.raises(ValueError, match="strata hold trials of 'fast-easy"):
        permutation_familywise_separation_auc(
            {"r": result}, [SPEED], strata=by_condition, n_perm=5
        )

    # a subject without the slow rows of one class: that stratum cannot swap
    keep = ~((subjects == "s0") & (result.conditions == "slow-hard"))
    partial = TrajectoryResult(
        result.trajectories[keep], result.times, subjects[keep], result.conditions[keep]
    )
    with pytest.raises(ValueError, match=r"1 strata .* such as \['s0hard'\]"):
        permutation_null_separation_auc(
            partial, *SPEED, n_perm=5, strata=subject_class[keep]
        )


def test_a_null_with_zero_spread_raises():
    result, _, subject_class = _speed_by_class(0.0)
    flat = TrajectoryResult(
        np.zeros_like(result.trajectories),
        result.times,
        result.subjects,
        result.conditions,
    )
    with pytest.raises(ValueError, match="zero spread"):
        permutation_null_separation_auc(flat, *SPEED, n_perm=5, strata=subject_class)
    for standardize in (True, False):
        with pytest.raises(ValueError, match=r"'r', 'fast-easy.*zero spread"):
            permutation_familywise_separation_auc(
                {"r": flat},
                [SPEED],
                strata=subject_class,
                n_perm=5,
                standardize=standardize,
            )


def test_familywise_results_must_be_aligned():
    family = _band_family(effect=0.0)
    beta = family["beta"]
    order = np.argsort(beta.conditions, kind="stable")
    family["beta"] = TrajectoryResult(
        beta.trajectories[order],
        beta.times,
        beta.subjects[order],
        beta.conditions[order],
    )
    strata = family["alpha"].subjects
    with pytest.raises(ValueError, match="'beta' does not hold the subjects"):
        permutation_familywise_separation_auc(
            family, CONTRASTS, strata=strata, n_perm=5
        )
    with pytest.raises(ValueError, match="Unknown condition"):
        permutation_familywise_separation_auc(
            _band_family(effect=0.0), [("famous", "scrambeld")], strata=strata, n_perm=5
        )
    with pytest.raises(ValueError, match="one value per trajectory"):
        permutation_familywise_separation_auc(
            _band_family(effect=0.0), CONTRASTS, strata=strata[:-1], n_perm=5
        )


FAST_VS_SLOW = (["fast-right", "fast-left"], ["slow-right", "slow-left"])
RIGHT_VS_LEFT = (["fast-right", "slow-right"], ["fast-left", "slow-left"])


def _speed_by_run(speed_effect=0.0, side_effect=0.0, run_drift=1.0, seed=0):
    """Speed x side conditions with speed constant within a run.

    Six subjects have two fast and two slow runs, each mixing two right and two
    left trials, and ``run_drift`` shifts all the trials of a run together.
    Returns the result, the subject of each trial and its subject x run.
    """
    rng = np.random.default_rng(seed)
    subjects = np.repeat([f"s{i}" for i in range(6)], 16)
    runs = np.char.add(subjects, np.tile(np.repeat(["r0", "r1", "r2", "r3"], 4), 6))
    speed = np.tile(np.repeat(["fast", "slow"], 8), 6)
    side = np.tile(["right", "right", "left", "left"], 24)
    traj = rng.normal(size=(96, 10, 3))
    traj += np.repeat(rng.normal(0.0, run_drift, size=(24, 1, 3)), 4, axis=0)
    traj[speed == "fast", :, 0] += speed_effect
    traj[side == "right", :, 1] += side_effect
    conditions = np.char.add(np.char.add(speed, "-"), side)
    result = TrajectoryResult(traj, np.linspace(0, 1, 10), subjects, conditions)
    return result, subjects, runs


def _familywise_design(blocked, per_subject):
    """Arguments of a two-result, two-contrast familywise test."""
    if blocked:
        alpha, subjects, runs = _speed_by_run(0.6, 0.8, seed=3)
        beta, _, _ = _speed_by_run(seed=4)
        return {
            "results": {"alpha": alpha, "beta": beta},
            "contrasts": [FAST_VS_SLOW, RIGHT_VS_LEFT],
            "strata": [subjects, runs],
            "blocks": [runs, None],
            "per_subject": per_subject,
        }
    alpha, subjects, subject_class = _speed_by_class(0.8, seed=1)
    beta, _, _ = _speed_by_class(0.0, seed=2)
    return {
        "results": {"alpha": alpha, "beta": beta},
        "contrasts": [SPEED, (["fast-easy", "slow-easy"], ["fast-hard", "slow-hard"])],
        "strata": [subject_class, subjects] if per_subject else subjects,
        "window": (0.1, 0.8) if per_subject else None,
        "per_subject": per_subject,
    }


def _centroid_auc(result, in_a, in_b, window, per_subject):
    """Area under the distance between the two group centroids."""
    units = (
        [result.subjects == s for s in np.unique(result.subjects)]
        if per_subject
        else [np.ones(in_a.size, dtype=bool)]
    )
    curves = [
        np.linalg.norm(
            result.trajectories[unit & in_a].mean(axis=0)
            - result.trajectories[unit & in_b].mean(axis=0),
            axis=-1,
        )
        for unit in units
    ]
    mask = window_mask(result.times, window)
    return np.trapezoid(np.mean(curves, axis=0)[mask], result.times[mask])


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("per_subject", [False, True])
def test_familywise_values_match_a_loop_over_permutations(blocked, per_subject):
    design = _familywise_design(blocked, per_subject)
    table, max_null, null_aucs = permutation_familywise_separation_auc(
        **design, n_perm=25, rng=np.random.default_rng(17)
    )

    results, contrasts = design["results"], design["contrasts"]
    conditions = results["alpha"].conditions
    strata, blocks = design["strata"], design.get("blocks", [None, None])
    rng = np.random.default_rng(17)

    def aucs(labels_per_contrast):
        return [
            [
                _centroid_auc(
                    result,
                    np.isin(labels, a),
                    np.isin(labels, b),
                    design.get("window"),
                    per_subject,
                )
                for (a, b), labels in zip(contrasts, labels_per_contrast, strict=True)
            ]
            for result in results.values()
        ]

    def relabel():
        if isinstance(strata, np.ndarray):  # one draw shared by the contrasts
            return [permute_labels_within_strata(conditions, strata, random_state=rng)]
        return [
            permute_labels_within_strata(
                # a block carries one group of its contrast, not one condition
                conditions
                if block is None
                else np.where(np.isin(conditions, a), a[0], b[0]),
                stratum,
                blocks=block,
                random_state=rng,
            )
            for (a, b), stratum, block in zip(contrasts, strata, blocks, strict=True)
        ]

    observed = np.array(aucs([conditions] * 2))
    draws = [relabel() for _ in range(25)]
    null = np.array([aucs(d * 2 if len(d) == 1 else d) for d in draws])
    mean, sd = null.mean(axis=0), null.std(axis=0, ddof=1)
    z = (observed - mean) / sd
    expected_max = ((null - mean) / sd).max(axis=(1, 2))
    p_fwer = (1 + (expected_max[:, None] >= z.ravel()).sum(axis=0)) / 26

    np.testing.assert_allclose(null_aucs, null, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(max_null, expected_max, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        table[["observed_auc", "null_mean", "null_sd", "z"]],
        np.column_stack([observed.ravel(), mean.ravel(), sd.ravel(), z.ravel()]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(table["p_fwer"], p_fwer)


@pytest.mark.parametrize("method", ["centroid", "within_between_ratio"])
@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("per_subject", [False, True])
def test_familywise_results_do_not_depend_on_n_jobs(method, blocked, per_subject):
    design = _familywise_design(blocked, per_subject)
    (table, *nulls), (table_2, *nulls_2) = (
        permutation_familywise_separation_auc(
            **design,
            n_perm=10,
            rng=np.random.default_rng(3),
            method=method,
            n_jobs=n_jobs,
        )
        for n_jobs in (1, 2)
    )
    pd.testing.assert_frame_equal(table_2, table, check_exact=True)
    np.testing.assert_array_equal(nulls_2[0], nulls[0])
    np.testing.assert_array_equal(nulls_2[1], nulls[1])


def test_blocks_put_the_drift_between_runs_in_the_null():
    result, subjects, runs = _speed_by_run(run_drift=4.0, seed=11)
    by_trial, by_run = (
        permutation_familywise_separation_auc(
            {"band": result},
            [FAST_VS_SLOW],
            strata=subjects,
            blocks=blocks,
            n_perm=49,
            rng=np.random.default_rng(7),
            per_subject=True,
        )[0].loc[0]
        for blocks in (None, runs)
    )
    assert by_run["null_mean"] > 2.0 * by_trial["null_mean"]
    assert by_trial["p_fwer"] == pytest.approx(1 / 50)
    assert by_run["p_fwer"] > 0.1


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"blocks": [None, None, None]}, "one row per contrast"),
        ({"blocks": [["r0"], None]}, "one value per trajectory"),
        ({"n_jobs": 0}, "n_jobs"),
    ],
)
def test_familywise_rejects_invalid_arguments(override, match):
    design = _familywise_design(blocked=True, per_subject=False) | override
    with pytest.raises(ValueError, match=match):
        permutation_familywise_separation_auc(**design, n_perm=5)


def test_a_block_holding_both_groups_of_the_contrast_raises():
    result, subjects, runs = _speed_by_run()
    with pytest.raises(ValueError, match="more than one label"):
        permutation_familywise_separation_auc(
            {"r": result}, [RIGHT_VS_LEFT], strata=subjects, blocks=runs, n_perm=5
        )


LAG_TIMES = np.round(np.arange(-1.2, 0.801, 0.01), 6)
LAG_SEARCH = {"window": (-0.8, 0.4), "max_lag_s": 0.25}


def _bumps(shifts):
    """One Gaussian bump per subject, centred on its shift in seconds."""
    return np.exp(-(((LAG_TIMES - np.asarray(shifts)[:, None]) / 0.12) ** 2))


def test_leave_one_out_lag_recovers_each_subjects_shift():
    shifts = np.r_[-0.08, -0.04, 0.0, 0.04, 0.08, np.zeros(15)]
    curves = np.stack([_bumps(shifts), _bumps(shifts[::-1])], axis=-1)
    out = leave_one_out_lag(curves, LAG_TIMES, **LAG_SEARCH)
    expected = np.column_stack([shifts, shifts[::-1]])
    np.testing.assert_allclose(out["lags"], expected, atol=1e-9)
    assert out["valid"].all()
    assert not out["at_edge"].any()
    assert not out["tied"].any()


def test_a_shift_beyond_max_lag_is_at_edge_and_not_valid():
    shifts = np.r_[0.35, np.zeros(19)]
    out = leave_one_out_lag(_bumps(shifts)[..., None], LAG_TIMES, **LAG_SEARCH)
    assert out["lags"][0, 0] == pytest.approx(0.25)
    np.testing.assert_array_equal(out["at_edge"][:, 0], shifts > 0)
    np.testing.assert_array_equal(out["valid"][:, 0], shifts == 0)


def test_a_periodic_curve_has_tied_lags_and_is_not_valid():
    curve = np.cos(2.0 * np.pi * LAG_TIMES / 0.20)
    curves = np.repeat(curve[None, :, None], 4, axis=0)
    out = leave_one_out_lag(curves, LAG_TIMES, **LAG_SEARCH)
    assert out["tied"].all()
    assert not out["valid"].any()


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"curves": np.zeros((3, 201))}, "must be 3D"),
        ({"curves": np.zeros((1, 201, 1))}, "at least 2 subjects"),
        ({"times": LAG_TIMES[:-1]}, "matching `curves` axis 1"),
        ({"times": LAG_TIMES[::-1]}, "strictly increasing"),
        ({"max_lag_s": 0.0}, "must be positive"),
        ({"max_lag_s": 0.001}, "at least one time step"),
        ({"window": (0.0, 0.01)}, "at least 3 time samples"),
        ({"window": (-1.1, 0.4)}, "falls outside `times`"),
    ],
)
def test_leave_one_out_lag_rejects_invalid_arguments(override, match):
    arguments = {"curves": np.zeros((3, 201, 1)), "times": LAG_TIMES, **LAG_SEARCH}
    with pytest.raises(ValueError, match=match):
        leave_one_out_lag(**arguments | override)


def _two_slopes():
    """Four regions in a chain: slope -1 in ``r0`` and ``r1``, 0 in the others.

    The residual is orthogonal to the intercept and to the covariate, so the
    fitted slopes are exact. Returns the test's arguments and the absolute t of
    a region whose slope differs by 1 from the null slope.
    """
    x = np.linspace(0.35, 0.55, 16)
    x0 = x - x.mean()
    residual = np.cos(np.arange(16) * 1.7)
    residual -= residual.mean()
    residual -= (residual @ x0) / (x0 @ x0) * x0
    residual *= 0.01 / np.linalg.norm(residual)
    arguments = {
        "y": np.outer(x, [-1.0, -1.0, 0.0, 0.0]) + residual[:, None],
        "x": x,
        "adjacency": csr_array(np.eye(4, k=1) + np.eye(4, k=-1)),
        "space_labels": ["r0", "r1", "r2", "r3"],
        "n_permutations": 200,
        "random_state": 3,
    }
    return arguments, np.sqrt(14 * (x0 @ x0)) / 0.01


@pytest.mark.parametrize(
    ("null_slope", "regions", "mean_slope", "sign"),
    [(0.0, "r0;r1", -1.0, -1), (-1.0, "r2;r3", 0.0, 1)],
)
def test_covariate_clusters_hold_the_regions_off_the_null_slope(
    null_slope, regions, mean_slope, sign
):
    arguments, t_region = _two_slopes()
    table = permutation_covariate_cluster_table(**arguments, null_slope=null_slope)
    (row,) = table.to_dict("records")
    assert row["cluster_idx"] == 1
    assert row["n_regions"] == 2
    assert row["regions"] == regions
    assert row["mean_slope"] == pytest.approx(mean_slope, abs=1e-9)
    assert row["cluster_mass"] == pytest.approx(sign * 2 * t_region, abs=1e-9)
    assert row["p_cluster"] == pytest.approx(1 / 201, abs=1e-12)


@pytest.mark.parametrize(
    ("valid_mask", "forming_t"),
    [
        pytest.param([False, False, True, True], t.ppf(0.975, 14), id="no cluster"),
        pytest.param([False] * 4, np.nan, id="no region to test"),
    ],
)
def test_covariate_table_without_a_cluster_has_one_empty_row(valid_mask, forming_t):
    arguments, _ = _two_slopes()
    table = permutation_covariate_cluster_table(**arguments, valid_mask=valid_mask)
    expected = pd.DataFrame(
        {
            "n_subjects": [16],
            "cluster_forming_p": [0.05],
            "cluster_forming_t": [forming_t],
            "cluster_idx": [0],
            "n_regions": [0],
            "peak_region": [""],
            "regions": [""],
            "mean_slope": [np.nan],
            "cluster_mass": [np.nan],
            "p_cluster": [np.nan],
        }
    )
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"x": np.zeros(15)}, "axis 0 matching 1D `x`"),
        ({"adjacency": np.eye(3)}, "`adjacency` shape"),
        ({"space_labels": ["r0"]}, "`space_labels` length"),
        ({"valid_mask": [True]}, "`valid_mask` length"),
    ],
)
def test_covariate_table_rejects_mismatched_shapes(override, match):
    arguments, _ = _two_slopes()
    with pytest.raises(ValueError, match=match):
        permutation_covariate_cluster_table(**arguments | override)

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array
from scipy.stats import t

from coco_pipe.dim_reduction.evaluation import (
    TrajectoryResult,
    permutation_familywise_separation_auc,
    permutation_null_separation_auc,
)
from coco_pipe.dim_reduction.evaluation.stats import (
    _separation_auc,
    attach_cluster_p,
    cluster_p_adjust,
    cluster_passes,
    grouped_condition_stats,
    grouped_p_adjust,
    leave_one_out_lag,
    ols_slope_summary,
    paired_condition_stats,
    permutation_cluster_1samp_table,
    permutation_covariate_cluster_table,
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


def _reference_familywise_auc(
    results,
    contrasts,
    strata,
    n_perm,
    seed,
    window=None,
    per_subject=False,
    blocks=None,
):
    rng = np.random.default_rng(seed)
    members = list(results.items())
    ref = members[0][1]
    strata_arr = np.asarray(strata)
    shared_strata = strata_arr.ndim == 1
    strata_rows = [strata_arr] if shared_strata else list(strata_arr)
    if blocks is None:
        shared_blocks, block_rows = True, [None]
    elif isinstance(blocks, list) and all(b is None or np.ndim(b) == 1 for b in blocks):
        shared_blocks, block_rows = False, blocks
    else:
        shared_blocks, block_rows = True, [np.asarray(blocks)]
    shared = shared_strata and shared_blocks
    if not shared:
        if shared_strata:
            strata_rows = strata_rows * len(contrasts)
        if shared_blocks:
            block_rows = block_rows * len(contrasts)
    _, codes = ref._condition_coding()
    coded = [
        (ref._condition_codes_of(a), ref._condition_codes_of(b)) for a, b in contrasts
    ]
    masks = [window_mask(m.times, window) for _, m in members]

    def collapsed(a, b):
        in_a = np.isin(codes, a)
        in_b = np.isin(codes, b) & ~in_a
        outside = ~(in_a | in_b)
        other = codes[outside][0] if outside.any() else a[0]
        return np.where(in_a, a[0], np.where(in_b, b[0], other))

    def eval_one(labels_per_c):
        return np.array(
            [
                [
                    _separation_auc(m, lbl, a, b, "centroid", mask, per_subject)
                    for (a, b), lbl in zip(coded, labels_per_c, strict=True)
                ]
                for (_, m), mask in zip(members, masks, strict=True)
            ]
        )

    observed = eval_one([codes] * len(coded))
    null_aucs = np.empty((n_perm, len(members), len(coded)), dtype=float)
    for i in range(n_perm):
        if shared:
            b_row = block_rows[0]
            y_in = (
                collapsed(*coded[0]) if b_row is not None and len(coded) == 1 else codes
            )
            draws = [
                permute_labels_within_strata(
                    y_in, strata_rows[0], blocks=b_row, random_state=rng
                )
            ]
        else:
            draws = [
                permute_labels_within_strata(
                    codes if b_row is None else collapsed(a, b),
                    s_row,
                    blocks=b_row,
                    random_state=rng,
                )
                for (a, b), s_row, b_row in zip(
                    coded, strata_rows, block_rows, strict=True
                )
            ]
        null_aucs[i] = eval_one(draws * len(coded) if shared else draws)
    null_mean = null_aucs.mean(axis=0)
    null_sd = null_aucs.std(axis=0, ddof=1)
    z = (observed - null_mean) / null_sd
    max_null = ((null_aucs - null_mean) / null_sd).max(axis=(1, 2))
    p_fwer = np.array(
        [
            (1 + np.sum(max_null >= z[m, c])) / (n_perm + 1)
            for m in range(len(members))
            for c in range(len(coded))
        ]
    )
    return (
        {
            "observed_auc": observed.ravel(),
            "null_mean": null_mean.ravel(),
            "null_sd": null_sd.ravel(),
            "z": z.ravel(),
        },
        p_fwer,
        max_null,
        null_aucs,
    )


@pytest.mark.parametrize("per_subject", [False, True])
def test_vectorized_familywise_auc_matches_reference_and_parallel(per_subject):
    r1, subjects, subject_class = _speed_by_class(0.8, seed=1)
    r2, _, _ = _speed_by_class(0.0, seed=2)
    family = {"alpha": r1, "beta": r2}
    contrasts = [SPEED, (["fast-easy", "slow-easy"], ["fast-hard", "slow-hard"])]
    strata = [subject_class, subjects] if per_subject else subjects
    window = (0.1, 0.8) if per_subject else None

    ref_cols, ref_p, ref_max, ref_null = _reference_familywise_auc(
        family, contrasts, strata, 25, seed=17, window=window, per_subject=per_subject
    )
    tbl1, max1, null1 = permutation_familywise_separation_auc(
        family,
        contrasts,
        strata=strata,
        n_perm=25,
        rng=np.random.default_rng(17),
        window=window,
        per_subject=per_subject,
        n_jobs=1,
    )
    tbl2, max2, null2 = permutation_familywise_separation_auc(
        family,
        contrasts,
        strata=strata,
        n_perm=25,
        rng=np.random.default_rng(17),
        window=window,
        per_subject=per_subject,
        n_jobs=2,
    )
    np.testing.assert_allclose(null1, ref_null, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(max1, ref_max, rtol=1e-12, atol=1e-12)
    for col, expected in ref_cols.items():
        np.testing.assert_allclose(tbl1[col], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(tbl1["p_fwer"], ref_p)
    pd.testing.assert_frame_equal(tbl2, tbl1)
    np.testing.assert_array_equal(max2, max1)
    np.testing.assert_array_equal(null2, null1)


def test_familywise_non_centroid_parallel_and_batch_permuter():
    family = _band_family(effect=1.0)
    strata = family["alpha"].subjects
    t1, m1, n1 = permutation_familywise_separation_auc(
        family,
        CONTRASTS,
        strata=strata,
        n_perm=10,
        rng=np.random.default_rng(3),
        method="within_between_ratio",
        n_jobs=1,
    )
    t2, m2, n2 = permutation_familywise_separation_auc(
        family,
        CONTRASTS,
        strata=strata,
        n_perm=10,
        rng=np.random.default_rng(3),
        method="within_between_ratio",
        n_jobs=2,
    )
    pd.testing.assert_frame_equal(t2, t1)
    np.testing.assert_array_equal(m2, m1)
    np.testing.assert_array_equal(n2, n1)
    with pytest.raises(ValueError, match="n_jobs"):
        permutation_familywise_separation_auc(
            family, CONTRASTS, strata=strata, n_perm=5, n_jobs=0
        )

    y = np.tile([0, 1, 2], 6)
    s = np.repeat(np.arange(6), 3)
    batch = permute_labels_within_strata(
        y, s, random_state=np.random.default_rng(9), n_permutations=6
    )
    rng_ref = np.random.default_rng(9)
    singles = np.array(
        [permute_labels_within_strata(y, s, random_state=rng_ref) for _ in range(6)]
    )
    np.testing.assert_array_equal(batch, singles)
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="n_permutations"):
            permute_labels_within_strata(y, s, n_permutations=bad)


def _blocked_speed_by_side(
    speed_effect=0.0, side_effect=0.0, run_drift=0.0, seed=0, n_subjects=6
):
    """4 runs per subject (2 fast, 2 slow); each run mixes right and left trials."""
    rng = np.random.default_rng(seed)
    subjects, runs, conditions = [], [], []
    rows = []
    times = np.linspace(0, 1, 10)
    for s in range(n_subjects):
        sub = f"s{s}"
        for r, speed in enumerate(("fast", "fast", "slow", "slow")):
            run_id = f"{sub}_r{r}"
            drift = rng.normal(0.0, run_drift, size=(1, 1, 3)) if run_drift else 0.0
            for side in ("right", "right", "left", "left"):
                subjects.append(sub)
                runs.append(run_id)
                conditions.append(f"{speed}-{side}")
                x = rng.normal(size=(1, times.size, 3)) + drift
                if speed == "fast":
                    x[:, :, 0] += speed_effect
                if side == "right":
                    x[:, :, 1] += side_effect
                rows.append(x[0])
    traj = np.stack(rows, axis=0)
    sub_arr = np.array(subjects)
    run_arr = np.array(runs)
    cond_arr = np.array(conditions)
    res = TrajectoryResult(traj, times, sub_arr, cond_arr)
    return res, sub_arr, run_arr, np.char.add(np.char.add(sub_arr, "|"), run_arr)


def test_familywise_blocks_widen_null_under_block_drift():
    fast_vs_slow = (["fast-right", "fast-left"], ["slow-right", "slow-left"])
    res, subjects, runs, _ = _blocked_speed_by_side(
        speed_effect=0.0, run_drift=4.0, seed=11
    )
    tbl_trial, _, _ = permutation_familywise_separation_auc(
        {"band": res},
        [fast_vs_slow],
        strata=subjects,
        n_perm=49,
        rng=np.random.default_rng(7),
        per_subject=True,
    )
    tbl_block, _, _ = permutation_familywise_separation_auc(
        {"band": res},
        [fast_vs_slow],
        strata=subjects,
        blocks=runs,
        n_perm=49,
        rng=np.random.default_rng(7),
        per_subject=True,
    )
    assert tbl_block["null_mean"].iloc[0] > 2.0 * tbl_trial["null_mean"].iloc[0]
    assert tbl_trial["p_fwer"].iloc[0] < 0.05
    assert tbl_block["p_fwer"].iloc[0] > 0.1


@pytest.mark.parametrize("per_subject", [False, True])
def test_familywise_blocks_per_contrast_matches_reference(per_subject):
    fast_vs_slow = (["fast-right", "fast-left"], ["slow-right", "slow-left"])
    right_vs_left = (["fast-right", "slow-right"], ["fast-left", "slow-left"])
    r1, subjects, runs, sub_run = _blocked_speed_by_side(
        speed_effect=0.6, side_effect=0.8, run_drift=1.0, seed=3
    )
    r2, _, _, _ = _blocked_speed_by_side(
        speed_effect=0.0, side_effect=0.0, run_drift=1.0, seed=4
    )
    family = {"alpha": r1, "beta": r2}
    contrasts = [fast_vs_slow, right_vs_left]
    strata = [subjects, sub_run]
    blocks = [runs, None]

    ref_cols, ref_p, ref_max, ref_null = _reference_familywise_auc(
        family,
        contrasts,
        strata,
        20,
        seed=23,
        per_subject=per_subject,
        blocks=blocks,
    )
    tbl1, max1, null1 = permutation_familywise_separation_auc(
        family,
        contrasts,
        strata=strata,
        blocks=blocks,
        n_perm=20,
        rng=np.random.default_rng(23),
        per_subject=per_subject,
        n_jobs=1,
    )
    tbl2, max2, null2 = permutation_familywise_separation_auc(
        family,
        contrasts,
        strata=strata,
        blocks=blocks,
        n_perm=20,
        rng=np.random.default_rng(23),
        per_subject=per_subject,
        n_jobs=2,
    )
    np.testing.assert_allclose(null1, ref_null, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(max1, ref_max, rtol=1e-12, atol=1e-12)
    for col, expected in ref_cols.items():
        np.testing.assert_allclose(tbl1[col], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(tbl1["p_fwer"], ref_p)
    pd.testing.assert_frame_equal(tbl2, tbl1)
    np.testing.assert_array_equal(max2, max1)
    np.testing.assert_array_equal(null2, null1)

    with pytest.raises(ValueError, match="one row per contrast"):
        permutation_familywise_separation_auc(
            family, contrasts, strata=strata, blocks=[runs, None, None], n_perm=5
        )
    with pytest.raises(ValueError, match="one value per trajectory"):
        permutation_familywise_separation_auc(
            family, contrasts, strata=strata, blocks=[runs[:-1], None], n_perm=5
        )
    # A run mixes right and left, so using runs as blocks for right_vs_left fails.
    with pytest.raises(ValueError, match="more than one label"):
        permutation_familywise_separation_auc(
            {"alpha": r1},
            [right_vs_left],
            strata=subjects,
            blocks=runs,
            n_perm=5,
        )


# --- grouped BH-FDR and one-sample cluster permutation tables -------------------

_CL_HEAD = ["n_subjects", "cluster_forming_p", "cluster_forming_t", "cluster_idx"]
_CL_TAIL = [
    "mean_diff",
    "ci95_low",
    "ci95_high",
    "cohens_dz",
    "cluster_mass",
    "p_cluster",
]


def test_grouped_p_adjust():
    df = pd.DataFrame(
        {"group": ["A", "A", "A", "B", "B"], "p": [0.01, np.nan, 0.04, 0.03, 0.20]},
        index=["r0", "r1", "r2", "r3", "r4"],
    )
    grouped = grouped_p_adjust(df, ("group",), q_col="q", reject_col="sig")
    assert "q" not in df.columns and list(grouped.index) == list(df.index)
    np.testing.assert_allclose(
        grouped["q"], [0.02, np.nan, 0.04, 0.06, 0.20], equal_nan=True
    )
    assert grouped["sig"].tolist() == [True, False, True, False, False]

    ungrouped = grouped_p_adjust(df, (), reject_col="sig")
    np.testing.assert_allclose(
        ungrouped["p_adjusted"],
        [0.04, np.nan, 0.16 / 3, 0.16 / 3, 0.20],
        equal_nan=True,
    )
    assert ungrouped["sig"].tolist() == [True, False, False, False, False]
    # Holm over the four finite p-values: 4 x 0.01, max(3 x 0.03, 2 x 0.04), 1 x 0.20.
    holm = grouped_p_adjust(df, (), method="holm", reject_col="sig")
    np.testing.assert_allclose(
        holm["p_adjusted"], [0.04, np.nan, 0.09, 0.09, 0.20], equal_nan=True
    )
    assert holm["sig"].tolist() == [True, False, False, False, False]
    assert grouped_p_adjust(df.iloc[0:0], ("group",), reject_col="sig").empty

    with pytest.raises(KeyError):
        grouped_p_adjust(df, p_col="missing")
    with pytest.raises(KeyError):
        grouped_p_adjust(df, ("missing",))
    for bad in ({"alpha": 0.0}, {"alpha": 1.0}, {"method": "bonferroni"}):
        with pytest.raises(ValueError):
            grouped_p_adjust(df, **bad)


def test_cluster_p_adjust():
    # Unit a: two clusters (smallest p 0.01); b: test ran, no cluster (p 1); c: too few
    # subjects (NaN, not counted). BH over a and b: 2 x 0.01 and 1.
    table = pd.DataFrame(
        {
            "unit": ["a", "a", "b", "c"],
            "cluster_idx": [1, 2, 0, 0],
            "cluster_forming_t": [2.0, 2.0, 2.0, np.nan],
            "p_cluster": [0.04, 0.01, np.nan, np.nan],
        }
    )
    out = cluster_p_adjust(table, ["unit"])
    np.testing.assert_allclose(out["q_fdr"], [0.02, 0.02, 1.0, np.nan], equal_nan=True)
    assert cluster_passes(out).tolist() == [True, True, False, False]


def test_permutation_cluster_1samp_table_temporal():
    offsets = np.linspace(-0.35, 0.35, 8)
    sd = float(np.std(offsets, ddof=1))
    times = np.arange(8, dtype=float) * 0.1
    data = offsets[:, None] * np.ones((1, 8))
    data[:, 2:5] += 3.0
    data[:, 3] += 2.0
    out = permutation_cluster_1samp_table(
        np.vstack([np.full((1, 8), np.nan), data]), times, n_permutations=200
    )
    assert list(out.columns) == [
        *_CL_HEAD,
        "t_start_s",
        "t_end_s",
        "peak_t_s",
        *_CL_TAIL,
    ]
    assert len(out) == 1
    row = out.iloc[0]
    t_crit = float(t.ppf(0.975, 7))
    half = t_crit * sd / np.sqrt(8)
    assert [row["n_subjects"], row["cluster_idx"]] == [8, 1]
    assert [row["t_start_s"], row["t_end_s"], row["peak_t_s"]] == pytest.approx(
        [0.2, 0.4, 0.3]
    )
    assert [row["cluster_forming_t"], row["mean_diff"]] == pytest.approx(
        [t_crit, 11.0 / 3.0]
    )
    assert [row["ci95_low"], row["ci95_high"]] == pytest.approx(
        [11.0 / 3.0 - half, 11.0 / 3.0 + half]
    )
    assert [row["cohens_dz"], row["cluster_mass"]] == pytest.approx(
        [(11.0 / 3.0) / sd, 11.0 / (sd / np.sqrt(8))]
    )
    assert 0.0 < row["p_cluster"] <= 0.02

    no_cl = permutation_cluster_1samp_table(
        offsets[:, None] * np.ones((1, 8)), times, n_permutations=50
    )
    assert len(no_cl) == 1 and no_cl.iloc[0]["cluster_idx"] == 0
    assert no_cl.iloc[0]["cluster_forming_t"] == pytest.approx(t_crit)
    assert np.isnan(no_cl.iloc[0]["p_cluster"])

    small = permutation_cluster_1samp_table(data[:1], times, n_permutations=50)
    assert len(small) == 1
    assert [small.iloc[0]["n_subjects"], small.iloc[0]["cluster_idx"]] == [1, 0]
    assert np.isnan(small.iloc[0]["cluster_forming_t"])


def test_permutation_cluster_1samp_table_spatial_and_spatiotemporal():
    offsets = np.linspace(-0.35, 0.35, 8)
    sd = float(np.std(offsets, ddof=1))
    adj = csr_array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    labels = ["r0", "r1", "r2", "r3"]

    spatial = offsets[:, None] * np.ones((1, 4))
    spatial[:, 0] += 3.0
    spatial[:, 1] += 5.0
    out_2d = permutation_cluster_1samp_table(
        spatial, adjacency=adj, space_labels=labels, n_permutations=200
    )
    assert list(out_2d.columns) == [
        *_CL_HEAD,
        "n_regions",
        "peak_region",
        "regions",
        *_CL_TAIL,
    ]
    r2 = out_2d.iloc[0]
    assert len(out_2d) == 1 and r2["n_regions"] == 2 and r2["peak_region"] == "r1"
    assert r2["regions"] == "r0;r1"
    assert [r2["mean_diff"], r2["cohens_dz"], r2["cluster_mass"]] == pytest.approx(
        [4.0, 4.0 / sd, 8.0 / (sd / np.sqrt(8))]
    )
    assert 0.0 < r2["p_cluster"] <= 0.02

    times = np.arange(6, dtype=float) * 0.1
    st = offsets[:, None, None] * np.ones((1, 6, 4))
    st[:, 2:5, 0:2] += 3.0
    st[:, 3, 1] += 3.0
    out_3d = permutation_cluster_1samp_table(
        st, times, adjacency=adj, space_labels=labels, n_permutations=200
    )
    assert list(out_3d.columns) == [
        *_CL_HEAD,
        "n_regions",
        "peak_region",
        "regions",
        "t_start_s",
        "t_end_s",
        "peak_t_s",
        *_CL_TAIL,
    ]
    r3 = out_3d.iloc[0]
    assert len(out_3d) == 1 and r3["n_regions"] == 2 and r3["peak_region"] == "r1"
    assert r3["regions"] == "r0;r1"
    assert [r3["t_start_s"], r3["t_end_s"], r3["peak_t_s"]] == pytest.approx(
        [0.2, 0.4, 0.3]
    )
    assert [r3["mean_diff"], r3["cohens_dz"], r3["cluster_mass"]] == pytest.approx(
        [3.5, 3.5 / sd, 21.0 / (sd / np.sqrt(8))]
    )
    assert 0.0 < r3["p_cluster"] <= 0.02


def test_permutation_cluster_1samp_table_validation():
    x2 = np.zeros((4, 2))
    t2 = np.arange(2.0)
    adj = csr_array([[0, 1], [1, 0]])
    cases = [
        ({"data": np.zeros(4), "times": np.arange(4.0)}, "2D or 3D"),
        ({"data": x2, "times": t2, "tail": 2}, "tail"),
        ({"data": x2, "times": t2, "cluster_forming_p": 1.0}, "cluster_forming_p"),
        ({"data": x2, "times": t2, "n_permutations": 0}, "n_permutations"),
        ({"data": x2, "times": np.arange(3.0)}, "times"),
        ({"data": x2}, "adjacency"),
        ({"data": x2, "adjacency": False}, "adjacency"),
        ({"data": x2, "times": t2, "adjacency": adj}, "adjacency=None"),
        ({"data": np.zeros((4, 2, 2))}, "times"),
        ({"data": np.zeros((4, 2, 2)), "times": t2}, "adjacency"),
        ({"data": np.zeros((4, 2, 2)), "times": t2, "adjacency": False}, "adjacency"),
        ({"data": x2, "adjacency": adj, "space_labels": ["a"]}, "space_labels"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            permutation_cluster_1samp_table(**kwargs)


def test_attach_cluster_p_overlapping_empty_and_grouped():
    table = pd.DataFrame(
        {
            "band": ["alpha", "alpha", "alpha", "beta", "beta"],
            "region_name": ["r0", "r1", "r2", "r0", "r1"],
            "val": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=[10, 20, 30, 40, 50],
    )
    clusters = pd.DataFrame(
        {
            "band": ["alpha", "alpha", "beta"],
            "cluster_idx": [1, 2, 0],
            "regions": ["r0;r1", "r1", ""],
            "p_cluster": [0.04, 0.01, np.nan],
            "q_fdr": [0.08, 0.02, np.nan],
        }
    )
    out = attach_cluster_p(table, clusters, "region_name", ["band"])
    assert list(out.index) == [10, 20, 30, 40, 50]
    assert out.loc[10, ["cluster_p", "cluster_q_fdr"]].tolist() == pytest.approx(
        [0.04, 0.08]
    )
    # r1 belongs to both alpha clusters; smallest p_cluster (0.01) and its q_fdr win.
    assert out.loc[20, ["cluster_p", "cluster_q_fdr"]].tolist() == pytest.approx(
        [0.01, 0.02]
    )
    assert out.loc[[30, 40, 50], ["cluster_p", "cluster_q_fdr"]].isna().all().all()

    empty_out = attach_cluster_p(table, pd.DataFrame(), "region_name", ["band"])
    assert empty_out[["cluster_p", "cluster_q_fdr"]].isna().all().all()
    assert list(empty_out.index) == [10, 20, 30, 40, 50]


def test_leave_one_out_lag_sign_edge_and_tie():
    times = np.round(np.arange(-1.2, 0.801, 0.01), 6)
    shifts = np.array([-0.08, -0.04, 0.0, 0.04, 0.08, 0.0, 0.0, 0.0])
    # Positive shift means later curve: y_i(t) = exp(-((t - shift_i) / 0.12)^2)
    curves = np.exp(-(((times[None, :] - shifts[:, None]) / 0.12) ** 2))
    out = leave_one_out_lag(curves, times, window=(-0.8, 0.4), max_lag_s=0.25)
    assert out["valid"].all()
    assert not out["at_edge"].any() and not out["tied"].any()
    assert out["lags"][:5] == pytest.approx(shifts[:5], abs=0.015)
    assert (out["peak_correlation"] > 0.99).all()

    # Edge hit (shifted past max_lag_s) and tie (periodic cosine)
    edge_curve = np.exp(-(((times - 0.35) / 0.12) ** 2))
    mixed = np.stack([curves, curves], axis=-1)
    mixed[0, :, 0] = edge_curve
    # Target 1: periodic cosine (0.20 s) creates tied peaks inside +/-0.25 s.
    mixed[:, :, 1] = np.cos(2.0 * np.pi * times / 0.20)[None, :]
    out3 = leave_one_out_lag(mixed, times, window=(-0.8, 0.4), max_lag_s=0.25)
    assert out3["at_edge"][0, 0] and not out3["valid"][0, 0]
    assert out3["tied"][:, 1].all() and not out3["valid"][:, 1].any()


def test_ols_slope_summary_exact_and_reference_null():
    x = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    y = 0.2 - 1.0 * x + np.array([0.02, -0.01, 0.01, -0.02, 0.01, -0.01])
    s0 = ols_slope_summary(x, y, null_slope=0.0)
    sm1 = ols_slope_summary(x, y, null_slope=-1.0)
    assert s0["n_subjects"] == 6
    assert s0["slope"] == pytest.approx(sm1["slope"], abs=1e-15)
    assert s0["slope_ci95_low"] < -1.0 < s0["slope_ci95_high"]
    assert s0["p"] < 1e-4 and sm1["p"] > 0.5
    # Exact noiseless line against its own slope vs another null
    exact_null = ols_slope_summary(x, 0.5 - x, null_slope=-1.0)
    exact_diff = ols_slope_summary(x, 0.5 - x, null_slope=0.0)
    assert exact_null["t"] == 0.0 and exact_null["p"] == 1.0
    assert np.isinf(exact_diff["t"]) and exact_diff["p"] == 0.0
    # Insufficient finite observations
    short = ols_slope_summary(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert short["n_subjects"] == 2 and np.isnan(short["slope"])


def test_permutation_covariate_cluster_table_null_shift_and_mask():
    rng = np.random.default_rng(11)
    n_sub, n_space = 16, 4
    x = np.linspace(0.35, 0.55, n_sub)
    noise = rng.normal(0.0, 0.015, size=(n_sub, n_space))
    # Regions 0 and 1 are adjacent with true slope -1.0; regions 2 and 3 have slope 0.0
    y = noise.copy()
    y[:, 0] += -1.0 * x
    y[:, 1] += -1.0 * x
    adj = csr_array(
        [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=float
    )
    labels = ["r0", "r1", "r2", "r3"]

    # Against null_slope=0: r0;r1 form one significant negative cluster
    cl0 = permutation_covariate_cluster_table(
        y,
        x,
        adjacency=adj,
        space_labels=labels,
        null_slope=0.0,
        n_permutations=200,
        random_state=3,
    )
    assert len(cl0) == 1 and cl0.loc[0, "regions"] == "r0;r1"
    assert cl0.loc[0, "mean_slope"] == pytest.approx(-1.0, abs=0.15)
    assert cl0.loc[0, "cluster_mass"] < 0.0 and cl0.loc[0, "p_cluster"] <= 0.02

    # Against null_slope=-1: r2;r3 (slope 0) form one positive cluster; r0;r1 do not.
    clm1 = permutation_covariate_cluster_table(
        y,
        x,
        adjacency=adj,
        space_labels=labels,
        null_slope=-1.0,
        n_permutations=200,
        random_state=3,
    )
    assert len(clm1) == 1 and clm1.loc[0, "regions"] == "r2;r3"
    assert clm1.loc[0, "cluster_mass"] > 0.0 and clm1.loc[0, "p_cluster"] <= 0.02

    # valid_mask excludes r0;r1 -> no cluster against null_slope=0
    masked = permutation_covariate_cluster_table(
        y,
        x,
        adjacency=adj,
        space_labels=labels,
        null_slope=0.0,
        valid_mask=np.array([False, False, True, True]),
        n_permutations=100,
        random_state=3,
    )
    assert masked.loc[0, "cluster_idx"] == 0 and np.isfinite(
        masked.loc[0, "cluster_forming_t"]
    )

    # Empty valid_mask -> untestable placeholder with NaN cluster_forming_t
    empty = permutation_covariate_cluster_table(
        y,
        x,
        adjacency=adj,
        space_labels=labels,
        valid_mask=np.zeros(n_space, dtype=bool),
        n_permutations=50,
    )
    assert empty.loc[0, "cluster_idx"] == 0 and np.isnan(
        empty.loc[0, "cluster_forming_t"]
    )

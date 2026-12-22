import math

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.account_ranking import (
    AGGREGATIONS,
    account_ranking_intervals,
    account_ranking_report,
    account_scores,
    carried_suspicion,
    decay_grid,
    decay_values,
    first_transfer_steps,
    mule_labels,
    r_precision,
    transfer_suspicion,
    warm_start_grid,
)
from fraud_detection.evaluation.metrics import pr_auc


def _row(type_, orig, dest, fraud=0):
    return {"type": type_, "nameOrig": orig, "nameDest": dest, "isFraud": fraud}


@pytest.fixture
def fold() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _row("TRANSFER", "C1", "M1", 1),
            _row("CASH_OUT", "M1", "C9", 1),
            _row("TRANSFER", "C2", "A1"),
            _row("TRANSFER", "C3", "A1"),
            _row("PAYMENT", "C4", "P1"),
            _row("TRANSFER", "C5", "A2"),
        ]
    )


SCORES = np.array([0.9, 0.8, 0.5, 0.5, 0.99, 0.1])


def test_candidates_are_transfer_receivers(fold):
    labels = mule_labels(fold)
    assert list(labels.index) == ["A1", "A2", "M1"]
    assert list(labels) == [0, 0, 1]


def test_aggregations(fold):
    accounts = mule_labels(fold).index
    top = account_scores(fold, SCORES, accounts, "max")
    assert top.to_dict() == {"A1": 0.5, "A2": 0.1, "M1": 0.9}
    mean = account_scores(fold, SCORES, accounts, "mean")
    assert mean["A1"] == pytest.approx(0.5)
    either = account_scores(fold, SCORES, accounts, "noisy_or")
    assert either["A1"] == pytest.approx(0.75)
    assert either["M1"] == pytest.approx(0.9)


def test_outgoing_rows_can_be_pooled(fold):
    accounts = mule_labels(fold).index
    mean = account_scores(fold, SCORES, accounts, "mean", include_outgoing=True)
    assert mean["M1"] == pytest.approx(0.85)
    either = account_scores(fold, SCORES, accounts, "noisy_or", True)
    assert either["M1"] == pytest.approx(1 - 0.1 * 0.2)


def test_noisy_or_is_finite_for_certain_rows(fold):
    accounts = mule_labels(fold).index
    scores = np.where(SCORES > 0.85, 1.0, SCORES)
    either = account_scores(fold, scores, accounts, "noisy_or")
    assert np.isfinite(either).all()
    assert either["M1"] == pytest.approx(1.0)


def test_invalid_requests(fold):
    accounts = mule_labels(fold).index
    with pytest.raises(ValueError, match="Unknown aggregation"):
        account_scores(fold, SCORES, accounts, "median")
    with pytest.raises(ValueError, match="one score per row"):
        account_scores(fold, SCORES[:3], accounts)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        account_scores(fold, SCORES * 2, accounts, "noisy_or")


def test_r_precision():
    assert r_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(0.5)
    assert r_precision([1, 1, 0], [0.9, 0.8, 0.1]) == 1.0
    assert math.isnan(r_precision([0, 0], [0.3, 0.2]))


def test_report_on_the_toy_fold(fold):
    report = account_ranking_report(fold, SCORES)
    assert report["accounts"] == 3
    assert report["mule_accounts"] == 1
    assert report["mule_share"] == pytest.approx(1 / 3)
    for aggregation in AGGREGATIONS:
        assert report[aggregation]["pr_auc"] == pytest.approx(1.0)
        assert report[aggregation]["r_precision"] == pytest.approx(1.0)


def test_report_needs_both_kinds_of_account(fold):
    assert account_ranking_report(fold.assign(isFraud=0), SCORES) is None


def test_oracle_transfer_scores_rank_synthetic_mules_first():
    df = generate_paysim_like(n_rows=3_000, fraud_rate=0.02, n_steps=40, seed=3)
    oracle = (df["isFraud"] == 1) & (df["type"] == "TRANSFER")
    report = account_ranking_report(df, oracle.to_numpy(dtype=float))
    assert report["mule_accounts"] > 0
    assert report["max"]["pr_auc"] == pytest.approx(1.0)
    assert report["max"]["r_precision"] == pytest.approx(1.0)


def test_pooling_outgoing_rows_lifts_victims():
    fold = pd.DataFrame(
        [
            _row("TRANSFER", "V1", "M1", 1),
            _row("TRANSFER", "C2", "V1"),
            _row("TRANSFER", "C3", "A1"),
        ]
    )
    scores = np.array([0.9, 0.2, 0.3])
    accounts = mule_labels(fold).index
    receiving = account_scores(fold, scores, accounts)
    pooled = account_scores(fold, scores, accounts, include_outgoing=True)
    assert receiving["V1"] == pytest.approx(0.2)
    assert pooled["V1"] == pytest.approx(0.9)


@pytest.fixture(scope="module")
def scored_log():
    df = generate_paysim_like(n_rows=4_000, fraud_rate=0.03, n_steps=40, seed=11)
    rng = np.random.default_rng(0)
    noisy = 0.6 * (df["isFraud"].to_numpy() == 1) + 0.5 * rng.random(len(df))
    return df, np.clip(noisy, 0.0, 1.0)


def test_first_transfer_step_of_each_account():
    fold = pd.DataFrame(
        [
            {**_row("TRANSFER", "C1", "A1"), "step": 4},
            {**_row("TRANSFER", "C2", "A1"), "step": 2},
            {**_row("CASH_OUT", "C3", "A2"), "step": 1},
            {**_row("TRANSFER", "C4", "A2"), "step": 7},
        ]
    )
    steps = first_transfer_steps(fold, pd.Index(["A1", "A2", "Z9"]))
    assert steps.iloc[:2].tolist() == [2, 7]
    assert math.isnan(steps["Z9"])


def test_intervals_bracket_the_report(scored_log):
    df, scores = scored_log
    report = account_ranking_report(df, scores)
    table = account_ranking_intervals(df, scores, n_resamples=300, seed=1)
    assert list(table.index) == list(AGGREGATIONS)
    for aggregation in AGGREGATIONS:
        row = table.loc[aggregation]
        assert row["pr_auc"] == pytest.approx(report[aggregation]["pr_auc"])
        assert row["lower"] <= row["pr_auc"] <= row["upper"]
        assert row["n_valid"] == 300
    assert table.loc["max", ["difference", "share_not_positive"]].isna().all()


def test_difference_is_paired_against_max(scored_log):
    df, scores = scored_log
    table = account_ranking_intervals(df, scores, n_resamples=300, seed=1)
    labels = mule_labels(df)
    top = account_scores(df, scores, labels.index, "max")
    for aggregation in ("mean", "noisy_or", "propagated"):
        ranked = account_scores(df, scores, labels.index, aggregation)
        expected = pr_auc(labels, ranked) - pr_auc(labels, top)
        row = table.loc[aggregation]
        assert row["difference"] == pytest.approx(expected)
        assert row["difference_lower"] <= row["difference"] <= row["difference_upper"]
        assert 0 <= row["share_not_positive"] <= 1
        # Pairing removes the shared variation, so the difference interval is
        # narrower than the sum of the two marginal widths
        paired = row["difference_upper"] - row["difference_lower"]
        marginal = (row["upper"] - row["lower"]) + (
            table.loc["max", "upper"] - table.loc["max", "lower"]
        )
        assert paired < marginal


def test_intervals_are_reproducible_and_validated(scored_log, fold):
    df, scores = scored_log
    first = account_ranking_intervals(df, scores, n_resamples=50, seed=4)
    second = account_ranking_intervals(df, scores, n_resamples=50, seed=4)
    pd.testing.assert_frame_equal(first, second)
    with pytest.raises(ValueError, match="confidence"):
        account_ranking_intervals(df, scores, confidence=1.0)
    legitimate = fold.assign(isFraud=0, step=1)
    assert account_ranking_intervals(legitimate, SCORES) is None


def _timed(type_, orig, dest, step, fraud=0):
    return {**_row(type_, orig, dest, fraud), "step": step}


def test_suspicion_follows_funds_down_a_chain():
    fold = pd.DataFrame(
        [
            _timed("TRANSFER", "V1", "I1", 1, 1),
            _timed("TRANSFER", "I1", "I2", 1, 1),
            _timed("TRANSFER", "I2", "M1", 2, 1),
            _timed("CASH_OUT", "M1", "C9", 2, 1),
            _timed("TRANSFER", "C2", "A1", 2),
        ]
    )
    scores = np.array([0.9, 0.1, 0.1, 0.3, 0.2])
    held = transfer_suspicion(fold, scores, decay=0.8)
    assert held.to_dict() == pytest.approx(
        {"A1": 0.2, "I1": 0.9, "I2": 0.72, "M1": 0.576}
    )
    accounts = mule_labels(fold).index
    top = account_scores(fold, scores, accounts, "max")
    propagated = account_scores(fold, scores, accounts, "propagated")
    assert top["M1"] == pytest.approx(0.1)
    assert propagated["M1"] == pytest.approx(0.8**2 * 0.9)
    assert propagated["A1"] == pytest.approx(top["A1"])


def test_suspicion_moves_forward_in_time_only():
    fold = pd.DataFrame(
        [
            _timed("TRANSFER", "A1", "B1", 1),
            _timed("TRANSFER", "V1", "A1", 2, 1),
            _timed("TRANSFER", "A1", "B2", 3),
        ]
    )
    held = transfer_suspicion(fold, np.array([0.1, 0.9, 0.1]), decay=0.5)
    # B1 was paid before A1 received the flagged transfer
    assert held["B1"] == pytest.approx(0.1)
    assert held["B2"] == pytest.approx(0.45)


def test_hops_within_a_step_are_limited():
    fold = pd.DataFrame(
        [
            _timed("TRANSFER", "I2", "I3", 1),
            _timed("TRANSFER", "I1", "I2", 1),
            _timed("TRANSFER", "V1", "I1", 1, 1),
        ]
    )
    scores = np.array([0.0, 0.0, 1.0])
    one = transfer_suspicion(fold, scores, decay=0.5, step_hops=1)
    three = transfer_suspicion(fold, scores, decay=0.5, step_hops=3)
    assert one.to_dict() == {"I1": 1.0, "I2": 0.0, "I3": 0.0}
    assert three.to_dict() == {"I1": 1.0, "I2": 0.5, "I3": 0.25}
    # Without a step column all rows count as one step
    untimed = transfer_suspicion(fold.drop(columns="step"), scores, 0.5, 3)
    pd.testing.assert_series_equal(untimed, three)


def test_no_decay_gives_the_received_transfer_maximum(scored_log):
    df, scores = scored_log
    held = transfer_suspicion(df, scores, decay=0.0)
    transfers = df[df["type"] == "TRANSFER"]
    expected = pd.Series(scores[transfers.index], index=transfers["nameDest"])
    expected = expected.groupby(level=0).max()
    np.testing.assert_allclose(held.to_numpy(), expected.sort_index().to_numpy())


def test_suspicion_validation(fold):
    with pytest.raises(ValueError, match="decay"):
        transfer_suspicion(fold, SCORES, decay=1.0)
    with pytest.raises(ValueError, match="step_hops"):
        transfer_suspicion(fold, SCORES, step_hops=0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        transfer_suspicion(fold, SCORES * 2)
    with pytest.raises(ValueError, match="one score per row"):
        transfer_suspicion(fold, SCORES[:2])


def test_decay_grid_holds_the_maximum_and_the_default(scored_log):
    df, scores = scored_log
    assert decay_values((0.95, 0.5, 0.5)) == (0.0, 0.5, 0.8, 0.95)
    with pytest.raises(ValueError, match="Decays"):
        decay_values((1.0,))
    grid = decay_grid(df, scores, (0.5,))
    assert grid.index.name == "decay"
    assert list(grid.index) == [0.0, 0.5, 0.8]
    report = account_ranking_report(df, scores)
    assert grid.loc[0.0, "pr_auc"] == pytest.approx(report["max"]["pr_auc"])
    assert grid.loc[0.8, "pr_auc"] == pytest.approx(report["propagated"]["pr_auc"])
    assert decay_grid(df.assign(isFraud=0), scores) is None


def test_a_higher_decay_lifts_the_end_of_a_chain():
    fold = pd.DataFrame(
        [
            _timed("TRANSFER", "V1", "I1", 1, 1),
            _timed("TRANSFER", "I1", "M1", 1, 1),
            _timed("TRANSFER", "C2", "A1", 1),
            _timed("TRANSFER", "C3", "A2", 1),
        ]
    )
    scores = np.array([0.9, 0.1, 0.3, 0.2])
    grid = decay_grid(fold, scores, (0.2,))
    # Only a decay above 1/3 carries M1 past the legitimate receivers
    assert grid.loc[0.0, "r_precision"] == pytest.approx(0.5)
    assert grid.loc[0.2, "r_precision"] == pytest.approx(0.5)
    assert grid.loc[0.8, "r_precision"] == pytest.approx(1.0)


def test_carried_suspicion_reaches_an_account_funded_before_the_fold():
    previous = pd.DataFrame(
        [
            _timed("TRANSFER", "V1", "I1", 1, 1),
            _timed("TRANSFER", "C2", "A1", 1),
        ]
    )
    fold = pd.DataFrame(
        [
            _timed("TRANSFER", "I1", "M1", 5, 1),
            _timed("CASH_OUT", "M1", "C9", 5, 1),
            _timed("TRANSFER", "C3", "A2", 5),
        ]
    )
    carried = carried_suspicion(previous, np.array([0.9, 0.2]), decay=0.5)
    # The boundary counts as one hop
    assert carried.to_dict() == pytest.approx({"A1": 0.1, "I1": 0.45})
    scores = np.array([0.1, 0.4, 0.3])
    cold = transfer_suspicion(fold, scores, decay=0.5)
    warm = transfer_suspicion(fold, scores, decay=0.5, initial=carried)
    assert cold["M1"] == pytest.approx(0.1)
    assert warm["M1"] == pytest.approx(0.5 * 0.45)
    assert warm["A2"] == pytest.approx(cold["A2"])


def test_initial_suspicion_validation(fold):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        transfer_suspicion(fold, SCORES, initial=pd.Series({"C1": 1.5}))
    with pytest.raises(ValueError, match="one value per account"):
        transfer_suspicion(
            fold, SCORES, initial=pd.Series([0.1, 0.2], index=["C1", "C1"])
        )


def test_warm_start_grid_on_consecutive_folds(scored_log):
    df, scores = scored_log
    early = (df["step"] < 20).to_numpy()
    previous, fold = df[early], df[~early].reset_index(drop=True)
    grid = warm_start_grid(previous, scores[early], fold, scores[~early], (0.5,))
    assert list(grid.index) == [0.0, 0.5, 0.8]
    cold = decay_grid(fold, scores[~early], (0.5,))
    np.testing.assert_allclose(grid["cold_pr_auc"], cold["pr_auc"])
    # A decay of 0 carries nothing and keeps the maximum
    assert grid.loc[0.0, "carried_accounts"] == 0
    assert grid.loc[0.0, "pr_auc_difference"] == pytest.approx(0.0)
    assert grid.loc[0.8, "carried_accounts"] >= grid.loc[0.8, "carried_mules"]
    np.testing.assert_allclose(
        grid["pr_auc_difference"], grid["warm_pr_auc"] - grid["cold_pr_auc"]
    )
    assert (
        warm_start_grid(previous, scores[early], fold.assign(isFraud=0), scores[~early])
        is None
    )

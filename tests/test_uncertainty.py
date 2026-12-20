from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.metrics import cost_report
from fraud_detection.evaluation.uncertainty import (
    METRICS,
    block_codes,
    bootstrap_metrics,
    circular_block_total,
    paired_pr_auc_difference,
    paired_recall_difference,
    resample_multiplicities,
    weighted_average_precision,
)


@pytest.fixture
def scored_fold() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 4_000
    step = np.sort(rng.integers(600, 700, size=n))
    y = (rng.random(n) < 0.03).astype(int)
    # Informative but imperfect scores, rounded to create ties
    score = np.round(np.clip(0.3 * y + rng.normal(0.2, 0.15, size=n), 0, 1), 2)
    return pd.DataFrame({"step": step, "y": y, "score": score})


def test_block_codes_are_dense_and_ordered() -> None:
    codes, n_blocks = block_codes([7, 3, 7, 9, 3])
    assert n_blocks == 3
    assert codes.tolist() == [1, 0, 1, 2, 0]


def test_multiplicities_sum_to_number_of_blocks() -> None:
    m = resample_multiplicities(12, 50, np.random.default_rng(0))
    assert m.shape == (50, 12)
    assert (m.sum(axis=1) == 12).all()
    assert (m >= 0).all()


def test_multiplicities_need_two_blocks() -> None:
    with pytest.raises(ValueError, match="two blocks"):
        resample_multiplicities(1, 10, np.random.default_rng(0))


def test_weighted_ap_matches_sklearn(scored_fold: pd.DataFrame) -> None:
    weights = np.random.default_rng(1).integers(0, 4, size=len(scored_fold))
    expected = average_precision_score(
        scored_fold["y"], scored_fold["score"], sample_weight=weights
    )
    result = weighted_average_precision(scored_fold["y"], scored_fold["score"], weights)
    assert result == pytest.approx(expected, rel=1e-12)


def test_integer_weights_equal_row_replication(scored_fold: pd.DataFrame) -> None:
    weights = np.random.default_rng(2).integers(0, 3, size=len(scored_fold))
    replicated = scored_fold.loc[scored_fold.index.repeat(weights)]
    expected = average_precision_score(replicated["y"], replicated["score"])
    result = weighted_average_precision(scored_fold["y"], scored_fold["score"], weights)
    assert result == pytest.approx(expected, rel=1e-12)


def test_weighted_ap_is_nan_without_weighted_positives() -> None:
    y = np.array([1, 0, 0, 1])
    weights = np.array([0.0, 1.0, 1.0, 0.0])
    assert np.isnan(weighted_average_precision(y, [0.9, 0.5, 0.1, 0.3], weights))


def test_estimates_equal_point_metrics(scored_fold: pd.DataFrame) -> None:
    threshold, c_fp, c_fn = 0.4, 1.0, 25.0
    table = bootstrap_metrics(
        scored_fold["y"],
        scored_fold["score"],
        scored_fold["step"],
        threshold,
        c_fp,
        c_fn,
        n_resamples=50,
    )
    decisions = (scored_fold["score"] >= threshold).astype(int)
    report = cost_report(
        scored_fold["y"],
        decisions,
        EvaluationConfig(cost_false_positive=c_fp, cost_false_negative=c_fn),
    )
    assert list(table.index) == list(METRICS)
    assert table.loc["pr_auc", "estimate"] == pytest.approx(
        average_precision_score(scored_fold["y"], scored_fold["score"])
    )
    for name in ("recall", "precision", "normalized_cost"):
        assert table.loc[name, "estimate"] == pytest.approx(report[name])


def test_intervals_contain_estimate_and_are_ordered(
    scored_fold: pd.DataFrame,
) -> None:
    table = bootstrap_metrics(
        scored_fold["y"],
        scored_fold["score"],
        scored_fold["step"],
        threshold=0.4,
        cost_fp=1.0,
        cost_fn=25.0,
        n_resamples=400,
    )
    assert (table["lower"] <= table["upper"]).all()
    assert (table["lower"] <= table["estimate"]).all()
    assert (table["estimate"] <= table["upper"]).all()
    assert (table["std_error"] > 0).all()
    assert (table["n_valid"] == 400).all()


def test_higher_confidence_gives_wider_intervals(scored_fold: pd.DataFrame) -> None:
    args = (scored_fold["y"], scored_fold["score"], scored_fold["step"], 0.4, 1, 25)
    narrow = bootstrap_metrics(*args, n_resamples=300, confidence=0.5, seed=4)
    wide = bootstrap_metrics(*args, n_resamples=300, confidence=0.99, seed=4)
    assert (
        (wide["upper"] - wide["lower"]) >= (narrow["upper"] - narrow["lower"])
    ).all()


def test_seed_reproduces_intervals(scored_fold: pd.DataFrame) -> None:
    args = (scored_fold["y"], scored_fold["score"], scored_fold["step"], 0.4, 1, 25)
    first = bootstrap_metrics(*args, n_resamples=100, seed=7)
    second = bootstrap_metrics(*args, n_resamples=100, seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_undefined_replicates_are_dropped() -> None:
    # Positives sit in a single block, so many resamples contain no fraud
    step = np.repeat(np.arange(10), 20)
    y = np.zeros(200, dtype=int)
    y[:3] = 1
    score = np.linspace(1, 0, 200)
    table = bootstrap_metrics(y, score, step, 0.5, 1, 25, n_resamples=300, seed=0)
    n_valid = table.loc["pr_auc", "n_valid"]
    assert 0 < n_valid < 300
    # Without the block, the share of resamples with fraud is 1 - (9/10)^10
    assert n_valid / 300 == pytest.approx(1 - 0.9**10, abs=0.08)


def test_block_resampling_is_wider_than_row_resampling() -> None:
    # Frauds of the same step are equally easy or hard to detect, so their
    # outcomes are correlated within a block
    rng = np.random.default_rng(5)
    n_steps, per_step = 60, 40
    step = np.repeat(np.arange(n_steps), per_step)
    y = (rng.random(len(step)) < 0.05).astype(int)
    step_effect = rng.normal(0.3, 0.4, size=n_steps)
    noise = rng.normal(0.3, 0.05, size=len(step))
    score = np.clip(y * step_effect[step] + noise, 0, 1)
    args = (y, score)
    blocks = bootstrap_metrics(*args, step, 0.5, 1, 25, n_resamples=500, seed=1)
    rows = bootstrap_metrics(
        *args, np.arange(len(step)), 0.5, 1, 25, n_resamples=500, seed=1
    )
    assert blocks.loc["recall", "std_error"] > rows.loc["recall", "std_error"]


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_confidence_must_be_inside_unit_interval(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_metrics([0, 1], [0.1, 0.9], [1, 2], 0.5, 1, 1, confidence=confidence)


def test_blocks_must_align_with_rows() -> None:
    with pytest.raises(ValueError, match="one label per row"):
        bootstrap_metrics([0, 1, 0], [0.1, 0.9, 0.2], [1, 2], 0.5, 1, 1)


def test_paired_difference_of_identical_scores_is_zero(
    scored_fold: pd.DataFrame,
) -> None:
    result = paired_pr_auc_difference(
        scored_fold["y"],
        scored_fold["score"],
        scored_fold["score"],
        scored_fold["step"],
        n_resamples=100,
    )
    assert result.interval.estimate == 0
    assert result.interval.lower == result.interval.upper == 0
    assert result.share_not_positive == 1


def test_paired_difference_estimate_and_sign(scored_fold: pd.DataFrame) -> None:
    rng = np.random.default_rng(8)
    weaker = scored_fold["score"] + rng.normal(0, 0.3, size=len(scored_fold))
    result = paired_pr_auc_difference(
        scored_fold["y"],
        scored_fold["score"],
        weaker,
        scored_fold["step"],
        n_resamples=300,
    )
    expected = average_precision_score(
        scored_fold["y"], scored_fold["score"]
    ) - average_precision_score(scored_fold["y"], weaker)
    assert result.interval.estimate == pytest.approx(expected)
    assert result.interval.lower > 0
    assert result.share_not_positive == 0


def test_pairing_narrows_the_interval(scored_fold: pd.DataFrame) -> None:
    # Two strongly correlated scorers: their shared variation cancels when paired
    rng = np.random.default_rng(9)
    other = scored_fold["score"] + rng.normal(0, 0.02, size=len(scored_fold))
    args = (scored_fold["y"], scored_fold["score"], other, scored_fold["step"])
    paired = paired_pr_auc_difference(*args, n_resamples=300, seed=2)
    single = bootstrap_metrics(
        scored_fold["y"],
        scored_fold["score"],
        scored_fold["step"],
        0.4,
        1,
        25,
        n_resamples=300,
        seed=2,
    )
    assert paired.interval.std_error < single.loc["pr_auc", "std_error"] / 2


def test_paired_recall_difference_estimate_and_bounds() -> None:
    rng = np.random.default_rng(11)
    blocks = np.repeat(np.arange(40), 5)
    detected_b = rng.random(200) < 0.5
    detected_a = detected_b | (rng.random(200) < 0.3)
    result = paired_recall_difference(detected_a, detected_b, blocks, 500, seed=2)
    expected = detected_a.mean() - detected_b.mean()
    assert result.interval.estimate == pytest.approx(expected)
    assert 0 <= result.interval.lower <= expected <= result.interval.upper
    # A detects a superset of B, so no replicate favours B
    assert result.share_not_positive == 0.0


def test_paired_recall_difference_matches_replication() -> None:
    blocks = np.array([0, 0, 1, 2, 2, 2])
    a = np.array([1, 1, 0, 1, 0, 1])
    b = np.array([0, 1, 0, 1, 0, 0])
    rng = np.random.default_rng(0)
    m = resample_multiplicities(3, 1, rng)[0]
    # Replicate each block as many times as it was drawn
    keep = np.repeat(np.arange(len(blocks)), m[blocks])
    expected = a[keep].mean() - b[keep].mean()
    result = paired_recall_difference(a, b, blocks, n_resamples=1, seed=0)
    assert result.interval.lower == pytest.approx(expected)


def test_paired_recall_difference_validates_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        paired_recall_difference([1, 0], [1], [0, 1])
    with pytest.raises(ValueError, match="one label per positive"):
        paired_recall_difference([1, 0], [1, 1], [0, 1, 2])
    with pytest.raises(ValueError, match="confidence"):
        paired_recall_difference([1, 0], [1, 1], [0, 1], confidence=1.0)


def test_circular_blocks_wrap_and_keep_the_length() -> None:
    values = np.arange(10.0)
    starts = np.random.default_rng(4).integers(10, size=3)
    runs = [values[(s + np.arange(4)) % 10] for s in starts]
    result = circular_block_total(values, 4, n_resamples=1, seed=4)
    assert result.estimate == 45.0
    assert result.lower == pytest.approx(np.concatenate(runs)[:10].sum())


def test_circular_block_interval_widens_under_dependence() -> None:
    # Runs of 10 equal values: single-step blocks understate the variance
    values = np.repeat(np.random.default_rng(0).normal(size=60), 10)
    single = circular_block_total(values, 1, seed=1)
    blocks = circular_block_total(values, 30, seed=1)
    assert single.lower <= values.sum() <= single.upper
    assert blocks.std_error > 2 * single.std_error


def test_circular_block_total_edge_cases() -> None:
    # A whole-series block would give the same total in every replicate
    assert circular_block_total(np.ones(7), 4).n_valid == 0
    assert circular_block_total(np.ones(8), 4, n_resamples=0).n_valid == 0
    with pytest.raises(ValueError, match="block_length"):
        circular_block_total(np.ones(8), 0)
    with pytest.raises(ValueError, match="one-dimensional"):
        circular_block_total([], 1)

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.capacity import (
    capacity_curve,
    capacity_flags,
    evaluate_capacity,
    select_capacity,
    step_ranks,
)
from fraud_detection.evaluation.metrics import cost_report

# Two steps of four rows; the frauds rank first in step 1 and second in step 2
STEPS = np.array([1, 1, 1, 1, 2, 2, 2, 2])
SCORES = np.array([0.9, 0.2, 0.5, 0.1, 0.3, 0.8, 0.6, 0.4])
LABELS = np.array([1, 0, 0, 0, 0, 0, 1, 0])


def test_step_ranks_order_scores_within_each_step() -> None:
    np.testing.assert_array_equal(step_ranks(SCORES, STEPS), [0, 2, 1, 3, 3, 0, 1, 2])


def test_ties_are_ranked_by_row_order() -> None:
    ranks = step_ranks([0.5, 0.5, 0.5, 0.9], [1, 1, 1, 1])
    np.testing.assert_array_equal(ranks, [1, 2, 3, 0])


def test_flags_never_exceed_k_per_step() -> None:
    rng = np.random.default_rng(0)
    steps = rng.integers(0, 30, size=2_000)
    scores = rng.random(2_000)
    for k in (0, 1, 5, 200):
        flags = capacity_flags(scores, steps, k)
        per_step = pd.Series(flags).groupby(steps).sum()
        sizes = pd.Series(steps).value_counts().sort_index()
        np.testing.assert_array_equal(per_step, np.minimum(sizes, k))


def test_curve_matches_explicit_flags() -> None:
    curve = capacity_curve(LABELS, SCORES, STEPS, 4, cost_fp=1.0, cost_fn=10.0)
    config = EvaluationConfig(cost_false_positive=1.0, cost_false_negative=10.0)
    for k in range(5):
        expected = cost_report(LABELS, capacity_flags(SCORES, STEPS, k), config)
        for column in ("tp", "fp", "fn", "cost", "normalized_cost"):
            assert curve.loc[k, column] == pytest.approx(expected[column])
    assert curve.loc[0, "flagged"] == 0
    assert np.isnan(curve.loc[0, "precision"])
    assert curve.loc[2, "alerts_per_step"] == 2
    assert curve.loc[2, "recall"] == 1.0


def test_selection_stays_within_budget_and_minimises_cost() -> None:
    choice = select_capacity(LABELS, SCORES, STEPS, 3, cost_fp=1.0, cost_fn=10.0)
    # k = 2 catches both frauds with two false alerts
    assert choice.k == 2
    assert choice.budget == 3
    assert choice.recall == 1.0
    assert choice.cost == 2.0

    tight = select_capacity(LABELS, SCORES, STEPS, 1, cost_fp=1.0, cost_fn=10.0)
    assert tight.k == 1
    assert tight.recall == 0.5


def test_expensive_alerts_leave_budget_unused() -> None:
    choice = select_capacity(LABELS, SCORES, STEPS, 4, cost_fp=10.0, cost_fn=1.0)
    assert choice.k == 0
    assert choice.flagged == 0


def test_evaluate_capacity_reports_alert_rate() -> None:
    config = EvaluationConfig(cost_false_positive=1.0, cost_false_negative=10.0)
    report = evaluate_capacity(LABELS, SCORES, STEPS, 1, config)
    assert report["k"] == 1
    assert report["alerts_per_step"] == 1
    assert report["tp"] == 1
    assert report["fp"] == 1


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative int"):
        capacity_flags(SCORES, STEPS, -1)
    with pytest.raises(ValueError, match="equal length"):
        step_ranks(SCORES, STEPS[:-1])
    with pytest.raises(ValueError, match="binary"):
        capacity_curve(LABELS * 2, SCORES, STEPS, 2, 1.0, 1.0)
    with pytest.raises(ValueError, match="Costs"):
        capacity_curve(LABELS, SCORES, STEPS, 2, 0.0, 0.0)


def test_score_floor_caps_a_threshold_rule() -> None:
    flags = capacity_flags(SCORES, STEPS, 2, min_score=0.55)
    np.testing.assert_array_equal(flags, SCORES >= 0.55)
    capped = capacity_flags(SCORES, STEPS, 1, min_score=0.55)
    np.testing.assert_array_equal(np.flatnonzero(capped), [0, 5])


def test_curve_with_floor_matches_explicit_flags() -> None:
    curve = capacity_curve(LABELS, SCORES, STEPS, 4, 1.0, 10.0, min_score=0.45)
    for k in range(5):
        flags = capacity_flags(SCORES, STEPS, k, min_score=0.45)
        assert curve.loc[k, "flagged"] == flags.sum()
        assert curve.loc[k, "tp"] == (flags & (LABELS == 1)).sum()
    # The floor admits two rows per step, so larger k changes nothing
    assert curve.loc[3, "flagged"] == curve.loc[2, "flagged"] == 4


def test_capped_steps_share() -> None:
    config = EvaluationConfig(cost_false_positive=1.0, cost_false_negative=10.0)
    report = evaluate_capacity(LABELS, SCORES, STEPS, 1, config, min_score=0.55)
    # Step 1 admits 0.9 only; step 2 admits 0.8 and 0.6
    assert report["capped_steps"] == 0.5
    assert report["alerts_per_step"] == 1

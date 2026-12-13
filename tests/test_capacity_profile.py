import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.capacity import capacity_flags
from fraud_detection.evaluation.capacity_profile import (
    PROFILE_COLUMNS,
    alert_matched_weights,
    allocate_profile,
    compare_profiles,
    profile_flags,
    step_hours,
)
from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue


def _daily_fold(n_steps: int = 96, seed: int = 0):
    # Busy days and quiet nights, as in PaySim
    rng = np.random.default_rng(seed)
    hours = step_hours(np.arange(1, n_steps + 1))
    per_step = np.where((hours >= 8) & (hours < 20), 40, 5)
    steps = np.repeat(np.arange(1, n_steps + 1), per_step)
    y = (rng.random(len(steps)) < 0.03).astype(int)
    scores = np.clip(0.6 * y + rng.normal(0.3, 0.15, len(steps)), 0, 1)
    amount = rng.lognormal(10, 1, len(steps))
    return y, scores, steps, amount


def test_step_hours_follow_the_hour_feature() -> None:
    assert step_hours([1, 2, 24, 25, 743]).tolist() == [0, 1, 23, 0, 22]


def test_allocation_keeps_the_daily_budget_exactly() -> None:
    weights = np.r_[np.ones(8), 3 * np.ones(12), np.ones(4)]
    profile = allocate_profile(100, weights)
    assert profile.sum() == 100
    assert profile.dtype.kind == "i"
    assert profile[10] > profile[2]
    target = 100 * weights / weights.sum()
    assert np.abs(profile - target).max() < 1


def test_uniform_weights_give_the_flat_budget() -> None:
    assert allocate_profile(24 * 3, np.ones(24)).tolist() == [3] * 24


def test_remainders_go_to_the_earliest_hours_on_ties() -> None:
    assert allocate_profile(2, np.ones(24)).tolist() == [1, 1] + [0] * 22


@pytest.mark.parametrize(
    ("budget", "weights"),
    [(0, np.ones(24)), (1.5, np.ones(24)), (5, np.zeros(24)), (5, np.ones(12))],
)
def test_invalid_allocation_rejected(budget, weights) -> None:
    with pytest.raises(ValueError):
        allocate_profile(budget, weights)


def test_alert_matched_weights_count_alerts_per_hour() -> None:
    steps = np.array([1, 1, 2, 25, 26])
    weights = alert_matched_weights(steps, [1, 1, 0, 1, 1])
    assert weights[0] == 3 and weights[1] == 1 and weights.sum() == 4
    with pytest.raises(ValueError, match="No alerts"):
        alert_matched_weights(steps, np.zeros(5))


def test_constant_profile_reproduces_the_capacity_rule() -> None:
    _, scores, steps, _ = _daily_fold()
    flat = profile_flags(scores, steps, np.full(24, 4), min_score=0.5)
    assert np.array_equal(flat, capacity_flags(scores, steps, 4, min_score=0.5))


def test_profile_caps_each_step_at_its_hour() -> None:
    _, scores, steps, _ = _daily_fold()
    capacity = np.arange(24) % 5
    flags = profile_flags(scores, steps, capacity)
    per_step = pd.Series(flags).groupby(steps).sum()
    expected = capacity[step_hours(per_step.index.to_numpy())]
    assert (per_step.to_numpy() == expected).all()


def test_compare_profiles_on_a_daily_cycle() -> None:
    y, scores, steps, amount = _daily_fold()
    threshold = 0.6
    weights = {"alert_matched": alert_matched_weights(steps, scores >= threshold)}
    table = compare_profiles(
        y,
        scores,
        steps,
        amount,
        threshold,
        budget=2,
        weights=weights,
        config=EvaluationConfig(),
    ).set_index("profile")

    assert list(table.reset_index().columns) == list(PROFILE_COLUMNS)
    assert table.index.tolist() == ["flat", "alert_matched"]
    assert (table["daily_budget"] == 48).all()
    flat = summarize_queue(simulate_queue(y, scores, steps, amount, threshold, 2))
    assert table.loc["flat", "mean_backlog"] == pytest.approx(flat["mean_backlog"])
    # Moving capacity to the busy hours shortens the queue and catches more
    matched = table.loc["alert_matched"]
    assert matched["mean_backlog"] < table.loc["flat", "mean_backlog"]
    assert matched["recall"] >= table.loc["flat", "recall"]
    assert matched["max_hourly_capacity"] > 2 > matched["min_hourly_capacity"]
    assert table["queue_alerts"].nunique() == 1


def test_flat_name_is_reserved() -> None:
    y, scores, steps, amount = _daily_fold(n_steps=24)
    with pytest.raises(ValueError, match="reserved"):
        compare_profiles(
            y, scores, steps, amount, 0.5, 2, {"flat": np.ones(24)}, EvaluationConfig()
        )

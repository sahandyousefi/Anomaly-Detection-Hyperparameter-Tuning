import numpy as np
import pytest

from fraud_detection.evaluation.review_queue import (
    simulate_queue,
    step_capacity,
    summarize_queue,
)


def _example():
    # Three alerts at step 0, none at step 1, one alert and one non-alert at 2
    y = np.array([1, 0, 1, 1, 0])
    scores = np.array([0.6, 0.9, 0.7, 0.8, 0.1])
    steps = np.array([0, 0, 0, 2, 2])
    amount = np.array([100.0, 10.0, 200.0, 50.0, 5.0])
    return y, scores, steps, amount


def test_hand_computed_queue() -> None:
    result = simulate_queue(*_example(), threshold=0.5, capacity=1)
    alerts = result.alerts
    # Within step 0 the queue is ordered by decreasing score
    assert alerts["row"].tolist() == [1, 2, 0, 3]
    assert alerts["review_step"].tolist()[:3] == [0.0, 1.0, 2.0]
    assert np.isnan(alerts["review_step"].iloc[3])
    assert alerts["delay"].tolist() == [0.0, 1.0, 2.0, 0.0]
    assert result.steps["arrivals"].tolist() == [3, 0, 1]
    assert result.steps["reviewed"].tolist() == [1, 1, 1]
    assert result.steps["backlog"].tolist() == [2, 1, 1]
    # Frauds waiting at the end of each step: rows 2 and 0, then 0, then 3
    assert result.steps["exposed_fraud_amount"].tolist() == [300.0, 100.0, 50.0]


def test_hand_computed_summary() -> None:
    summary = summarize_queue(simulate_queue(*_example(), threshold=0.5, capacity=1))
    assert summary["alerts"] == 4
    assert summary["reviewed"] == 3
    assert summary["unreviewed"] == 1
    assert summary["max_backlog"] == 2
    assert summary["mean_delay"] == pytest.approx(1.0)
    assert summary["max_delay"] == 2
    assert summary["frauds_alerted"] == 3
    assert summary["mean_fraud_delay"] == pytest.approx(1.5)
    assert summary["fraud_amount_steps"] == pytest.approx(200.0 * 1 + 100.0 * 2)
    assert summary["max_exposed_fraud_amount"] == 300.0
    assert summary["unreviewed_fraud_amount"] == 50.0


def test_ample_capacity_reviews_every_alert_on_arrival() -> None:
    result = simulate_queue(*_example(), threshold=0.5, capacity=10)
    summary = summarize_queue(result)
    assert result.steps["backlog"].eq(0).all()
    assert summary["unreviewed"] == 0
    assert summary["max_delay"] == 0
    assert summary["fraud_amount_steps"] == 0


def test_queue_is_first_in_first_out_and_conserves_alerts() -> None:
    rng = np.random.default_rng(3)
    n = 2_000
    steps = rng.integers(0, 100, size=n)
    scores = rng.random(n)
    y = (rng.random(n) < 0.05).astype(int)
    amount = rng.lognormal(8, 1, size=n)
    result = simulate_queue(y, scores, steps, amount, threshold=0.8, capacity=3)
    alerts = result.alerts
    done = alerts["review_step"].dropna().to_numpy()
    assert np.all(np.diff(done) >= 0)
    assert alerts["review_step"].notna().is_monotonic_decreasing
    assert (alerts["delay"] >= 0).all()
    assert result.steps["reviewed"].le(3).all()
    total = result.steps["reviewed"].sum() + result.steps["backlog"].iloc[-1]
    assert total == len(alerts) == (scores >= 0.8).sum()


def test_steps_without_transactions_still_have_capacity() -> None:
    y = np.array([0, 0, 0, 0])
    result = simulate_queue(
        y, np.ones(4), np.array([0, 0, 0, 3]), np.ones(4), threshold=0.5, capacity=1
    )
    assert result.steps.index.tolist() == [0, 1, 2, 3]
    assert result.steps["reviewed"].tolist() == [1, 1, 1, 1]
    assert result.steps["backlog"].iloc[-1] == 0


def test_no_alerts() -> None:
    summary = summarize_queue(simulate_queue(*_example(), threshold=2.0, capacity=1))
    assert summary["alerts"] == 0
    assert summary["max_backlog"] == 0
    assert np.isnan(summary["mean_delay"])


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True])
def test_invalid_capacity_rejected(capacity: object) -> None:
    with pytest.raises(ValueError, match="capacity"):
        simulate_queue(*_example(), threshold=0.5, capacity=capacity)


def test_hourly_profile_sets_the_capacity_of_each_step() -> None:
    # Steps 0, 1, 2 fall in hours 23, 0, and 1
    profile = np.zeros(24, dtype=int)
    profile[23] = 3
    result = simulate_queue(*_example(), threshold=0.5, capacity=profile)
    assert result.steps["capacity"].tolist() == [3, 0, 0]
    assert result.steps["reviewed"].tolist() == [3, 0, 0]
    assert result.steps["backlog"].tolist() == [0, 0, 1]
    assert result.capacity == pytest.approx(1.0)
    assert summarize_queue(result)["unreviewed"] == 1


def test_step_capacity_wraps_around_the_day() -> None:
    profile = np.arange(24)
    assert step_capacity(np.array([1, 24, 25, 49]), profile).tolist() == [0, 23, 0, 0]
    assert step_capacity(np.array([5, 6]), 2).tolist() == [2, 2]


@pytest.mark.parametrize(
    "profile", [np.zeros(24, dtype=int), np.ones(23, dtype=int), np.full(24, 0.5)]
)
def test_invalid_profiles_rejected(profile: np.ndarray) -> None:
    with pytest.raises(ValueError, match="profile"):
        simulate_queue(*_example(), threshold=0.5, capacity=profile)


def test_long_reviews_carry_over_to_later_steps() -> None:
    # Queue order is rows 1, 2, 0, 3 with durations 1.5, 1.5, 0.5, 1
    durations = np.array([0.5, 1.5, 1.5, 1.0, 9.0])
    y, scores, _, amount = _example()
    steps = np.array([0, 0, 0, 2, 5])
    result = simulate_queue(y, scores, steps, amount, 0.5, 1, durations)
    assert result.alerts["duration"].tolist() == [1.5, 1.5, 0.5, 1.0]
    assert result.alerts["review_step"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert result.steps["backlog"].tolist() == [3, 2, 2, 1, 0, 0]
    assert result.steps["backlog_work"].tolist() == [2.5, 1.5, 1.5, 0.5, 0.0, 0.0]
    assert result.steps["reviewed"].sum() == 4


def test_short_reviews_fit_several_in_one_step() -> None:
    durations = np.full(5, 1 / 3)
    result = simulate_queue(*_example(), 0.5, 1, durations)
    assert result.steps["reviewed"].tolist() == [3, 0, 1]
    assert result.alerts["delay"].eq(0).all()


@pytest.mark.parametrize(
    ("durations", "match"),
    [(np.zeros(5), "positive"), (np.full(5, np.nan), "positive"), (np.ones(4), "row")],
)
def test_invalid_durations_rejected(durations: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        simulate_queue(*_example(), 0.5, 1, durations)


def test_mismatched_inputs_rejected() -> None:
    y, scores, steps, amount = _example()
    with pytest.raises(ValueError, match="equal length"):
        simulate_queue(y, scores, steps, amount[:-1], threshold=0.5, capacity=1)
    with pytest.raises(ValueError, match="integers"):
        simulate_queue(y, scores, steps + 0.5, amount, threshold=0.5, capacity=1)

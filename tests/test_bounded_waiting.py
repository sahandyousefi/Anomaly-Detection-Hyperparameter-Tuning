import numpy as np
import pytest

from fraud_detection.evaluation.bounded_waiting import compare_waiting_bounds
from fraud_detection.evaluation.review_order import ORDER_METRICS, compare_review_orders
from fraud_detection.evaluation.review_queue import simulate_queue


def _fold(n_steps: int = 120, seed: int = 0):
    # About 4.5 alerts arrive per step at threshold 0.7
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(1, n_steps + 1), 15)
    probability = rng.random(len(steps))
    y = (rng.random(len(steps)) < probability).astype(int)
    amount = rng.lognormal(10, 1.5, len(steps))
    return y, probability, steps, amount


def _stepwise_review_steps(arrival, score, priority, capacity, max_wait, last):
    """Reference for equal review times: pick reviews one by one, step by step."""
    review = np.full(len(arrival), np.nan)
    for step in range(1, last + 1):
        budget = capacity if np.isscalar(capacity) else capacity[(step - 1) % 24]
        for _ in range(budget):
            waiting = np.flatnonzero(np.isnan(review) & (arrival <= step))
            if not len(waiting):
                break
            overdue = waiting[arrival[waiting] + max_wait < step]
            if len(overdue):
                chosen = min(overdue, key=lambda i: (arrival[i], -score[i]))
            else:
                chosen = max(waiting, key=lambda i: priority[i])
            review[chosen] = step
    return review


@pytest.mark.parametrize("max_wait", [0, 1, 3])
@pytest.mark.parametrize("capacity", [2, [0] * 8 + [6] * 8 + [1] * 8])
def test_matches_a_step_by_step_simulation(max_wait: int, capacity) -> None:
    y, score, steps, amount = _fold(48, seed=1)
    alerts = simulate_queue(
        y, score, steps, amount, 0.85, capacity, priority=amount, max_wait=max_wait
    ).alerts
    expected = _stepwise_review_steps(
        alerts["step"].to_numpy(),
        alerts["score"].to_numpy(),
        alerts["amount"].to_numpy(),
        capacity,
        max_wait,
        48,
    )
    np.testing.assert_array_equal(alerts["review_step"], expected)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("max_wait", [0, 2, 8])
def test_delay_bound_for_equal_review_times(seed: int, max_wait: int) -> None:
    fold = _fold(seed=seed)
    fifo = simulate_queue(*fold, 0.7, 4).alerts["delay"].max()
    weight = fold[1] * fold[3]
    bounded = simulate_queue(*fold, 0.7, 4, priority=weight, max_wait=max_wait)
    assert bounded.alerts["delay"].max() <= max_wait + fifo


def test_bound_lies_between_the_two_orders() -> None:
    y, score, steps, amount = _fold()
    table = compare_waiting_bounds(
        y, score, steps, amount, 0.7, 4, score, [10, 0, 3, 10, 500]
    )
    assert table.index.tolist() == [
        "arrival",
        "max_wait_0",
        "max_wait_3",
        "max_wait_10",
        "max_wait_500",
        "expected_loss",
    ]
    assert table.columns.tolist() == list(ORDER_METRICS)
    # No alert can be overdue within the horizon under the longest wait
    assert table.loc["max_wait_500"].equals(table.loc["expected_loss"])
    expected = table["expected_amount_steps"]
    assert expected.idxmin() in {"expected_loss", "max_wait_500"}
    assert expected["max_wait_10"] < expected["arrival"]
    assert table["max_delay"].idxmax() in {"expected_loss", "max_wait_500"}
    orders = compare_review_orders(y, score, steps, amount, 0.7, 4, score)
    for name in ("arrival", "expected_loss"):
        assert table.loc[name].equals(orders.loc[name])


def test_review_times_and_team_keep_every_alert() -> None:
    fold = _fold()
    durations = np.random.default_rng(2).lognormal(-0.2, 0.6, len(fold[0]))
    result = simulate_queue(
        *fold, 0.7, 4, durations, priority=fold[3], reviewers=3, max_wait=2
    )
    assert len(result.alerts) == int((fold[1] >= 0.7).sum())
    assert (result.alerts["delay"] >= 0).all()
    table = compare_waiting_bounds(*fold, 0.7, 4, fold[1], [2], durations)
    assert table.loc["max_wait_2", "max_delay"] < table.loc["expected_loss"].max_delay


def test_invalid_inputs_rejected() -> None:
    y, score, steps, amount = _fold(5)
    for max_wait in (-1, 1.5, True):
        with pytest.raises(ValueError, match="max_wait"):
            simulate_queue(
                y, score, steps, amount, 0.5, 1, priority=score, max_wait=max_wait
            )
    with pytest.raises(ValueError, match="At least one"):
        compare_waiting_bounds(y, score, steps, amount, 0.5, 1, score, [])

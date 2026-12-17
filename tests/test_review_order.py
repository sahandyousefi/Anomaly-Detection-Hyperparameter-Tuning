from itertools import permutations

import numpy as np
import pytest

from fraud_detection.evaluation.review_order import (
    ORDER_METRICS,
    compare_review_orders,
    expected_loss,
)
from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue


def _fold(n_steps: int = 120, seed: int = 0):
    # About 4.5 alerts arrive per step; labels are drawn from the probabilities
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(1, n_steps + 1), 15)
    probability = rng.random(len(steps))
    y = (rng.random(len(steps)) < probability).astype(int)
    amount = rng.lognormal(10, 1.5, len(steps))
    return y, probability, steps, amount


def test_hand_computed_orders() -> None:
    # Three alerts at step 1 and one at step 2, one review per step
    y = np.array([0, 1, 1, 1])
    scores = np.array([0.9, 0.8, 0.6, 0.7])
    steps = np.array([1, 1, 1, 2])
    amount = np.array([1.0, 10.0, 100.0, 1.0])
    table = compare_review_orders(y, scores, steps, amount, 0.5, 1, scores)
    assert table.index.tolist() == ["arrival", "score", "expected_loss"]
    assert table.columns.tolist() == list(ORDER_METRICS)
    # Arrival and score review row 0, then row 1; expected loss rows 2, then 1
    assert table["fraud_amount_steps"].tolist() == [110.0, 110.0, 10.0]
    assert table["unreviewed_frauds"].tolist() == [2.0, 2.0, 1.0]
    assert table["mean_fraud_delay"].tolist() == pytest.approx([2 / 3, 2 / 3, 1 / 3])
    assert table.loc["expected_loss", "exposure_vs_arrival"] == pytest.approx(1 / 11)


def test_later_arrivals_overtake_waiting_alerts() -> None:
    result = simulate_queue(
        np.ones(4, dtype=int),
        np.array([0.9, 0.6, 0.7, 0.8]),
        np.array([1, 1, 2, 3]),
        np.ones(4),
        0.5,
        1,
        priority=np.array([0.9, 0.6, 0.7, 0.8]),
    )
    assert result.alerts["row"].tolist() == [0, 1, 2, 3]
    review_step = result.alerts["review_step"].to_numpy()
    np.testing.assert_array_equal(review_step, [1.0, np.nan, 2.0, 3.0])
    assert result.steps["backlog"].tolist() == [1, 1, 1]


@pytest.mark.parametrize("seed", range(5))
def test_expected_loss_order_is_optimal_for_equal_review_times(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 6
    steps = np.r_[1, np.sort(rng.integers(1, 5, n - 2)), 4]
    probability = rng.random(n)
    amount = rng.lognormal(0, 1, n)
    arguments = (np.zeros(n, dtype=int), np.ones(n), steps, amount, 0.5, 1)
    weight = expected_loss(probability, amount)

    def exposure(priority: np.ndarray) -> float:
        alerts = simulate_queue(*arguments, priority=priority).alerts
        return float((weight[alerts["row"]] * alerts["delay"]).sum())

    best = min(exposure(np.array(order, float)) for order in permutations(range(n)))
    assert exposure(weight) == pytest.approx(best)


@pytest.mark.parametrize("seed", range(5))
def test_loss_rate_order_is_optimal_when_all_alerts_are_present(seed: int) -> None:
    # Smith's rule holds for completion times, so one unit of work per step and
    # integer durations make the delay a completion time
    rng = np.random.default_rng(seed)
    n = 5
    durations = rng.integers(1, 5, n).astype(float)
    steps = np.r_[np.ones(n, dtype=int), int(durations.sum()) + 1]
    durations = np.r_[durations, 1.0]
    weight = np.r_[rng.lognormal(0, 1, n), 0.0]
    scores = np.r_[np.ones(n), 0.0]

    def exposure(priority: np.ndarray) -> float:
        alerts = simulate_queue(
            np.zeros(n + 1, dtype=int),
            scores,
            steps,
            weight,
            0.5,
            1,
            durations,
            priority=priority,
        ).alerts
        return float((alerts["amount"] * alerts["delay"]).sum())

    orders = (np.r_[np.array(order, float), 0.0] for order in permutations(range(n)))
    assert exposure(weight / durations) == pytest.approx(min(map(exposure, orders)))


def test_loss_rate_uses_the_review_times() -> None:
    y, scores, steps, amount = _fold()
    durations = np.where(np.arange(len(y)) % 2, 1.6, 0.4)
    table = compare_review_orders(
        y, scores, steps, amount, 0.7, 4, scores, durations=durations
    )
    assert table.index.tolist() == ["arrival", "score", "expected_loss", "loss_rate"]
    expected = table["expected_amount_steps"]
    assert expected["loss_rate"] < expected["expected_loss"] < expected["arrival"]
    timed = simulate_queue(y, scores, steps, amount, 0.7, 4, durations)
    reference = summarize_queue(timed)["mean_delay"]
    assert table.loc["arrival", "mean_delay"] == pytest.approx(reference)


@pytest.mark.parametrize("capacity", [4, [0] * 8 + [12] * 8 + [3] * 8])
def test_arrival_priority_reproduces_the_fifo_queue(capacity) -> None:
    y, scores, steps, amount = _fold()
    durations = np.random.default_rng(1).lognormal(-0.2, 0.6, len(y))
    fifo = simulate_queue(y, scores, steps, amount, 0.7, capacity, durations)
    ranked = simulate_queue(
        y,
        scores,
        steps,
        amount,
        0.7,
        capacity,
        durations,
        # Earlier steps first, then the higher score
        priority=-steps + scores,
    )
    assert ranked.alerts.equals(fifo.alerts)
    np.testing.assert_allclose(
        ranked.steps.to_numpy(float), fifo.steps.to_numpy(float), atol=1e-6
    )


def test_orders_share_alerts_backlog_and_budget() -> None:
    y, scores, steps, amount = _fold()
    table = compare_review_orders(y, scores, steps, amount, 0.7, 4, scores)
    # With equal review times the order changes which alerts wait, not how many
    assert table["unreviewed"].nunique() == 1
    plain = summarize_queue(simulate_queue(y, scores, steps, amount, 0.7, 4))
    assert table.loc["arrival", "mean_delay"] == pytest.approx(plain["mean_delay"])
    expected = table["expected_amount_steps"]
    assert expected.idxmin() == "expected_loss"
    assert table.loc["expected_loss", "exposure_vs_arrival"] < 1


def test_no_probability_and_no_waiting() -> None:
    y, scores, steps, amount = _fold(20)
    table = compare_review_orders(y, scores, steps, amount, 0.7, 100)
    assert table.index.tolist() == ["arrival", "score"]
    assert table["fraud_amount_steps"].eq(0).all()
    assert (
        table[["exposure_vs_arrival", "expected_amount_steps"]].isna().to_numpy().all()
    )
    empty = compare_review_orders(y, scores, steps, amount, 2.0, 5, scores)
    assert empty["unreviewed"].eq(0).all()


def test_invalid_inputs_rejected() -> None:
    y, scores, steps, amount = _fold(5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        expected_loss(scores + 1, amount)
    with pytest.raises(ValueError, match="equal length"):
        expected_loss(scores[:-1], amount)
    with pytest.raises(ValueError, match="one value per row"):
        simulate_queue(y, scores, steps, amount, 0.5, 1, priority=scores[:-1])
    with pytest.raises(ValueError, match="NaN"):
        simulate_queue(y, scores, steps, amount, 0.5, 1, priority=scores * np.nan)

import numpy as np
import pytest

from fraud_detection.evaluation.queue_threshold import (
    QUEUE_AWARE,
    QUEUE_COST_METRICS,
    UNCONSTRAINED,
    ReviewCosts,
    ReviewFold,
    compare_queue_thresholds,
    queue_cost_report,
    select_queue_threshold,
)
from fraud_detection.evaluation.review_queue import simulate_queue


def _fold(seed: int = 0, n_steps: int = 40, per_step: int = 12) -> ReviewFold:
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(1, n_steps + 1), per_step)
    y = (rng.random(len(steps)) < 0.1).astype(int)
    # Rounded scores create ties between frauds and legitimate rows
    score = np.round(rng.normal(1.2 * y, 1.0), 1)
    amount = rng.lognormal(0, 1, len(steps))
    priorities = {"arrival": None, "expected_loss": amount * np.exp(score)}
    return ReviewFold(y, score, steps, amount, priorities)


def test_hand_computed_costs() -> None:
    # One review per step: the fraud of row 2 waits one step for row 1
    fold = ReviewFold(
        np.array([0, 1, 1]),
        np.array([0.9, 0.8, 0.2]),
        np.array([1, 1, 3]),
        np.array([5.0, 10.0, 7.0]),
        {"arrival": None},
    )
    report = queue_cost_report(fold, 0.5, 1, ReviewCosts(1.0, 25.0, 0.1), "arrival")
    assert tuple(report) == QUEUE_COST_METRICS
    assert report["misclassification_cost"] == 26.0
    assert report["fraud_amount_steps"] == 10.0
    assert report["total_cost"] == pytest.approx(27.0)
    assert (report["recall"], report["precision"]) == (0.5, 0.5)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("order", ["arrival", "expected_loss"])
@pytest.mark.parametrize("amount_step", [0.0, 0.05, 1.0])
def test_search_matches_every_distinct_score(
    seed: int, order: str, amount_step: float
) -> None:
    fold = _fold(seed)
    costs = ReviewCosts(1.0, 10.0, amount_step)
    chosen = select_queue_threshold(fold, 2, costs, order)
    grid = np.r_[np.inf, np.unique(fold.y_score)[::-1]]
    totals = [queue_cost_report(fold, t, 2, costs, order)["total_cost"] for t in grid]
    best = min(totals)
    assert chosen.total_cost == pytest.approx(best)
    # The grid decreases, so the first minimiser is the highest threshold
    first = next(t for t, total in zip(grid, totals, strict=True) if total <= best)
    assert chosen.threshold == first
    assert chosen.simulations <= len(grid)


@pytest.mark.parametrize("order", ["arrival", "expected_loss"])
def test_extra_alerts_never_advance_a_review(order: str) -> None:
    fold = _fold(3)

    def review_steps(threshold: float) -> dict[int, float]:
        alerts = simulate_queue(
            fold.y_true,
            fold.y_score,
            fold.steps,
            fold.amount,
            threshold,
            2,
            priority=fold.priorities[order],
        ).alerts
        return dict(zip(alerts["row"], alerts["review_step"].fillna(1e9), strict=True))

    few, many = review_steps(1.0), review_steps(0.0)
    assert set(few) < set(many)
    assert all(many[row] >= step for row, step in few.items())


def test_queue_aware_threshold_costs_no_more_on_validation() -> None:
    table = compare_queue_thresholds(_fold(0), _fold(1), 2, ReviewCosts(1.0, 10.0, 0.5))
    assert table.columns.tolist() == ["order", "rule", "fold", *QUEUE_COST_METRICS]
    assert len(table) == 8
    cells = table.set_index(["order", "rule", "fold"])
    for order in ("arrival", "expected_loss"):
        aware = cells.loc[(order, QUEUE_AWARE, "validation")]
        plain = cells.loc[(order, UNCONSTRAINED, "validation")]
        assert aware["total_cost"] <= plain["total_cost"]
        assert aware["misclassification_cost"] >= plain["misclassification_cost"]
        assert aware["fraud_amount_steps"] < plain["fraud_amount_steps"]
        # Both folds are scored at the threshold fitted on validation
        assert cells.loc[(order, QUEUE_AWARE, "test"), "threshold"] == aware.threshold
    # The unconstrained threshold does not depend on the review order
    assert table.loc[table["rule"] == UNCONSTRAINED, "threshold"].nunique() == 1


def test_ample_capacity_gives_the_cost_optimal_threshold() -> None:
    table = compare_queue_thresholds(_fold(0), _fold(1), 50, ReviewCosts(1.0, 10.0, 5))
    assert table["threshold"].nunique() == 1
    assert table["delay_cost"].eq(0).all()


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ReviewCosts(1.0, 1.0, -0.1)
    fold = _fold()
    other = ReviewFold(
        fold.y_true, fold.y_score, fold.steps, fold.amount, {"arrival": None}
    )
    with pytest.raises(ValueError, match="same review orders"):
        compare_queue_thresholds(fold, other, 2, ReviewCosts(1.0, 10.0, 0.5))

import numpy as np
import pytest

from fraud_detection.evaluation.queue_sensitivity import (
    SENSITIVITY_COLUMNS,
    queue_threshold_sensitivity,
)
from fraud_detection.evaluation.queue_threshold import (
    QUEUE_AWARE,
    ReviewCosts,
    ReviewFold,
    compare_queue_thresholds,
    cost_optimal_threshold,
    queue_cost_report,
)

COSTS = ReviewCosts(1.0, 10.0, 0.5)
CAPACITIES = [1, 2, 4]
DELAY_COSTS = [0.02, 0.1, 0.5, 2.0]


def _fold(seed: int) -> ReviewFold:
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(1, 41), 12)
    y = (rng.random(len(steps)) < 0.1).astype(int)
    score = np.round(rng.normal(1.2 * y, 1.0), 1)
    amount = rng.lognormal(0, 1, len(steps))
    priorities = {"arrival": None, "expected_loss": amount * np.exp(score)}
    return ReviewFold(y, score, steps, amount, priorities)


@pytest.fixture(scope="module")
def grid():
    return queue_threshold_sensitivity(
        _fold(0), _fold(1), CAPACITIES, DELAY_COSTS, COSTS
    )


def test_one_row_per_cell(grid) -> None:
    assert grid.columns.tolist() == list(SENSITIVITY_COLUMNS)
    cells = grid[["order", "capacity", "amount_step_cost"]]
    assert len(cells.drop_duplicates()) == len(grid) == 2 * 3 * 4


def test_cells_match_the_single_comparison(grid) -> None:
    table = compare_queue_thresholds(_fold(0), _fold(1), 2, COSTS)
    table = table[table["rule"] == QUEUE_AWARE].set_index(["order", "fold"])
    cells = grid[(grid["capacity"] == 2) & (grid["amount_step_cost"] == 0.5)]
    for _, cell in cells.iterrows():
        for fold in ("validation", "test"):
            expected = table.loc[(cell["order"], fold)]
            assert cell["threshold"] == expected["threshold"]
            for metric in ("recall", "delay_cost", "total_cost"):
                assert cell[f"{fold}_{metric}"] == pytest.approx(expected[metric])


def test_monotone_in_the_cost_of_delay(grid) -> None:
    for _, rows in grid.groupby(["order", "capacity"]):
        assert rows["amount_step_cost"].is_monotonic_increasing
        assert rows["threshold"].is_monotonic_increasing
        assert rows["validation_recall"].is_monotonic_decreasing
        assert rows["validation_misclassification_cost"].is_monotonic_increasing
        assert rows["validation_total_cost"].is_monotonic_increasing
    # The grid is wide enough for the threshold to move
    assert grid.groupby(["order", "capacity"])["threshold"].nunique().max() > 1


def test_minimum_cost_falls_with_capacity(grid) -> None:
    for _, rows in grid.groupby(["order", "amount_step_cost"]):
        assert rows["validation_total_cost"].is_monotonic_decreasing


def test_change_is_measured_against_the_cost_optimal_threshold(grid) -> None:
    assert (grid["validation_change_vs_unconstrained"] <= 0).all()
    validation, test = _fold(0), _fold(1)
    unconstrained = cost_optimal_threshold(validation, COSTS)
    cell = grid[(grid["capacity"] == 2) & (grid["amount_step_cost"] == 0.5)].iloc[0]
    reference = queue_cost_report(test, unconstrained, 2, COSTS, cell["order"])
    assert cell["test_change_vs_unconstrained"] == pytest.approx(
        cell["test_total_cost"] - reference["total_cost"]
    )


def test_summaries_are_reused() -> None:
    fold, summaries = _fold(0), {}
    first = queue_cost_report(fold, 1.0, 2, COSTS, "arrival", summaries)
    assert set(summaries) == {1.0}
    assert queue_cost_report(fold, 1.0, 2, COSTS, "arrival", summaries) == first


def test_invalid_inputs_rejected() -> None:
    fold = _fold(0)
    with pytest.raises(ValueError, match="at least one value"):
        queue_threshold_sensitivity(fold, fold, [], DELAY_COSTS, COSTS)
    other = ReviewFold(
        fold.y_true, fold.y_score, fold.steps, fold.amount, {"arrival": None}
    )
    with pytest.raises(ValueError, match="same review orders"):
        queue_threshold_sensitivity(fold, other, [1], [0.1], COSTS)

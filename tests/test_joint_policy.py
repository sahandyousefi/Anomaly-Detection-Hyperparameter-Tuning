import numpy as np
import pytest

from fraud_detection.evaluation.joint_policy import (
    JOINT,
    REFERENCE,
    ReviewPolicy,
    compare_joint_policy,
    policy_candidates,
    step_costs,
)
from fraud_detection.evaluation.queue_threshold import (
    ReviewCosts,
    ReviewFold,
    cost_optimal_threshold,
    queue_cost_report,
    select_queue_threshold,
)

COSTS = ReviewCosts(1.0, 10.0, 0.3)
WAITS = [0, 3]


def _fold(seed: int, n_steps: int = 60) -> ReviewFold:
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(5, n_steps + 5), 12)
    y = (rng.random(len(steps)) < 0.1).astype(int)
    score = np.round(rng.normal(1.2 * y, 1.0), 1)
    amount = rng.lognormal(0, 1, len(steps))
    priorities = {
        "arrival": None,
        "score": score,
        "expected_loss": amount * np.exp(score),
    }
    return ReviewFold(y, score, steps, amount, priorities)


@pytest.fixture(scope="module")
def comparison() -> dict:
    return compare_joint_policy(_fold(0), _fold(1), 2, COSTS, WAITS, n_resamples=200)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("max_wait", [0, 1, 4])
def test_threshold_search_stays_exact_with_a_maximum_wait(
    seed: int, max_wait: int
) -> None:
    fold, order = _fold(seed, n_steps=30), "expected_loss"
    chosen = select_queue_threshold(fold, 2, COSTS, order, max_wait=max_wait)
    grid = np.r_[np.inf, np.unique(fold.y_score)[::-1]]
    totals = [
        queue_cost_report(fold, t, 2, COSTS, order, max_wait=max_wait)["total_cost"]
        for t in grid
    ]
    assert chosen.total_cost == pytest.approx(min(totals))
    assert chosen.threshold == grid[int(np.argmin(totals))]


def test_candidates_cover_every_order_and_wait() -> None:
    table = policy_candidates(_fold(0), 2, COSTS, [3, 0, 3])
    pairs = list(zip(table["order"], table["max_wait"], strict=True))
    assert pairs == [
        ("arrival", None),
        ("score", None),
        ("score", 3),
        ("score", 0),
        ("expected_loss", None),
        ("expected_loss", 3),
        ("expected_loss", 0),
    ]


@pytest.mark.parametrize("max_wait", [None, 2])
@pytest.mark.parametrize("threshold", [0.5, 1.5, np.inf])
def test_step_costs_sum_to_the_total_cost(
    threshold: float, max_wait: int | None
) -> None:
    fold = _fold(2)
    policy = ReviewPolicy(threshold, "score", max_wait)
    per_step = step_costs(fold, policy, 2, COSTS)
    report = queue_cost_report(fold, threshold, 2, COSTS, "score", max_wait=max_wait)
    assert len(per_step) == 60
    assert per_step.sum() == pytest.approx(report["total_cost"])


def test_joint_policy_is_the_cheapest_candidate(comparison: dict) -> None:
    candidates = comparison["candidates"]
    policies = comparison["policies"].set_index(["policy", "fold"])
    joint = policies.loc[(JOINT, "validation")]
    best = candidates.loc[candidates["validation_total_cost"].idxmin()]
    assert joint["total_cost"] == pytest.approx(best["validation_total_cost"])
    assert (joint["order"], joint["max_wait"]) == (best["order"], best["max_wait"])
    assert policies.loc[(JOINT, "test"), "total_cost"] == pytest.approx(
        best["test_total_cost"]
    )
    reference = policies.loc[(REFERENCE, "validation")]
    assert reference["threshold"] == cost_optimal_threshold(_fold(0), COSTS)
    assert reference["order"] == "arrival"
    assert joint["total_cost"] <= reference["total_cost"]


def test_difference_interval_brackets_the_observed_difference(
    comparison: dict,
) -> None:
    test = comparison["policies"].query("fold == 'test'").set_index("policy")
    interval = comparison["test_difference"]
    expected = test.loc[JOINT, "total_cost"] - test.loc[REFERENCE, "total_cost"]
    assert interval["estimate"] == pytest.approx(expected)
    assert interval["lower"] <= expected <= interval["upper"]
    assert interval["n_valid"] == 200


def test_ample_capacity_leaves_nothing_to_choose() -> None:
    result = compare_joint_policy(_fold(0), _fold(1), 50, COSTS, WAITS, 50)
    policies = result["policies"].set_index(["policy", "fold"])
    # Every policy ties, and the first candidate is the arrival order
    assert policies.loc[(JOINT, "test")].equals(policies.loc[(REFERENCE, "test")])
    assert result["test_difference"]["lower"] == 0.0


def test_no_interval_on_a_short_fold() -> None:
    short = _fold(1, n_steps=40)
    interval = compare_joint_policy(_fold(0), short, 2, COSTS)["test_difference"]
    assert interval["n_valid"] == 0
    assert np.isnan(interval["lower"])


def test_orders_must_match_and_include_arrival() -> None:
    fold = _fold(0)
    scores = {"score": fold.y_score}
    other = ReviewFold(fold.y_true, fold.y_score, fold.steps, fold.amount, scores)
    with pytest.raises(ValueError, match="same review orders"):
        compare_joint_policy(fold, other, 2, COSTS)
    with pytest.raises(ValueError, match="order of arrival"):
        compare_joint_policy(other, other, 2, COSTS)

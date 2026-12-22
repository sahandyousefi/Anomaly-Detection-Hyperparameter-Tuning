import numpy as np
import pytest

from fraud_detection.evaluation.joint_policy import compare_joint_policy
from fraud_detection.evaluation.joint_policy_choice import (
    CHOICE_SOURCES,
    choose_policies,
    joint_choice_uncertainty,
    resample_review_fold,
)
from fraud_detection.evaluation.queue_threshold import ReviewCosts, ReviewFold

COSTS = ReviewCosts(1.0, 10.0, 0.3)
WAITS = [0, 3]


def _fold(seed: int, n_steps: int = 72, first: int = 5) -> ReviewFold:
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(first, first + n_steps), 12)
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
def uncertainty() -> dict:
    return joint_choice_uncertainty(
        _fold(0), _fold(1), 2, COSTS, WAITS, n_resamples=30, seed=4
    )


def test_identity_draw_returns_the_fold() -> None:
    fold = _fold(0)
    same = resample_review_fold(fold, [0, 1, 2])
    np.testing.assert_array_equal(same.steps, fold.steps)
    np.testing.assert_array_equal(same.y_score, fold.y_score)
    assert same.priorities["arrival"] is None


def test_drawn_blocks_keep_their_hour_of_day() -> None:
    fold = _fold(0, n_steps=60)
    moved = resample_review_fold(fold, [2, 2, 0])
    # The last block is partial, so drawing it twice leaves empty steps
    assert len(moved.steps) == 12 * (12 + 12 + 24)
    np.testing.assert_array_equal(moved.steps % 24, np.sort(moved.steps) % 24)
    assert moved.steps.min() == fold.steps.min()
    first_block = fold.steps >= fold.steps.min() + 48
    np.testing.assert_array_equal(
        moved.y_score[: first_block.sum()], fold.y_score[first_block]
    )
    np.testing.assert_array_equal(moved.steps[:12], fold.steps[:12])


def test_resample_validation() -> None:
    fold = _fold(0)
    with pytest.raises(ValueError, match="one source block"):
        resample_review_fold(fold, [0, 1])
    with pytest.raises(ValueError, match="blocks of the fold"):
        resample_review_fold(fold, [0, 1, 3])


def test_observed_choice_matches_the_comparison(uncertainty) -> None:
    single = compare_joint_policy(_fold(0), _fold(1), 2, COSTS, WAITS, 0)
    estimate = single["test_difference"]["estimate"]
    for source in CHOICE_SOURCES:
        assert uncertainty["test_difference"][source]["estimate"] == pytest.approx(
            estimate
        )
    joint = single["policies"].set_index(["policy", "fold"]).loc[("joint", "test")]
    observed = uncertainty["choices"].query("observed")
    assert observed[["order", "max_wait"]].values.tolist() == [
        [joint["order"], joint["max_wait"]]
    ]


def test_replicates_and_intervals(uncertainty) -> None:
    replicates = uncertainty["replicates"]
    assert len(replicates) == 30
    np.testing.assert_allclose(
        replicates["validation"],
        replicates["test_total_cost"] - replicates["reference_test_total_cost"],
    )
    assert uncertainty["choices"]["share"].sum() == pytest.approx(1.0)
    for source in CHOICE_SOURCES:
        interval = uncertainty["test_difference"][source]
        assert interval["n_valid"] == 30
        assert interval["lower"] <= interval["upper"]
    both, validation = (
        uncertainty["test_difference"][s] for s in ("both", "validation")
    )
    # Test sampling adds variation on top of the choice
    assert both["std_error"] > validation["std_error"]


def test_short_test_fold_gives_no_joint_interval() -> None:
    result = joint_choice_uncertainty(
        _fold(0), _fold(1, n_steps=30), 2, COSTS, WAITS, n_resamples=5
    )
    assert result["test_difference"]["both"]["n_valid"] == 0
    assert result["test_difference"]["validation"]["n_valid"] == 5


def test_choice_needs_a_fraud() -> None:
    fold = _fold(0)
    clean = ReviewFold(
        np.zeros_like(fold.y_true),
        fold.y_score,
        fold.steps,
        fold.amount,
        fold.priorities,
    )
    assert choose_policies(clean, 2, COSTS) is None
    with pytest.raises(ValueError, match="at least one fraud"):
        joint_choice_uncertainty(clean, fold, 2, COSTS)
    with pytest.raises(ValueError, match="n_resamples"):
        joint_choice_uncertainty(fold, fold, 2, COSTS, n_resamples=0)

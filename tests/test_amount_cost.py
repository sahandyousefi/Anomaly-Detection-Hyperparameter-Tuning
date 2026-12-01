import numpy as np
import pytest

from fraud_detection.config import ConfigError, EvaluationConfig
from fraud_detection.evaluation.metrics import amount_cost_curve, amount_cost_report
from fraud_detection.evaluation.thresholds import (
    amount_cost_optimal_threshold,
    apply_threshold,
    evaluate_threshold,
    select_threshold,
)

Y = np.array([1, 1, 0, 1, 0, 0, 0, 0])
S = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
A = np.array([10.0, 1000.0, 5.0, 50.0, 5.0, 5.0, 5.0, 5.0])


def test_amount_cost_curve_by_hand() -> None:
    curve = amount_cost_curve(Y, S, A, review_cost=20.0)
    assert curve["threshold"].iloc[0] == np.inf
    assert curve["missed_amount"].tolist()[:5] == [1060, 1050, 50, 50, 0]
    assert curve["cost"].tolist()[:5] == [1060, 1070, 90, 110, 80]
    # Flagging everything costs 8 reviews, cheaper than missing every fraud
    assert curve["normalized_cost"].iloc[4] == pytest.approx(80 / 160)
    assert (curve["tp"] + curve["fp"] + curve["fn"] + curve["tn"] == len(Y)).all()


def test_optimal_threshold_follows_the_review_cost() -> None:
    cheap = amount_cost_optimal_threshold(Y, S, A, review_cost=20.0)
    assert (cheap.threshold, cheap.cost, cheap.recall) == (0.6, 80.0, 1.0)

    # Expensive reviews stop after the large fraud and accept missing 50
    costly = amount_cost_optimal_threshold(Y, S, A, review_cost=60.0)
    assert costly.threshold == 0.8
    assert costly.cost == pytest.approx(170.0)
    assert costly.recall == pytest.approx(2 / 3)
    assert costly.strategy == "amount_cost"


def test_curve_matches_direct_evaluation() -> None:
    rng = np.random.default_rng(11)
    y = (rng.random(500) < 0.05).astype(int)
    s = np.round(rng.random(500) + 0.3 * y, 2)
    a = rng.lognormal(8, 1.5, 500)
    curve = amount_cost_curve(y, s, a, review_cost=200.0)
    for row in curve.sample(20, random_state=0).itertuples():
        direct = amount_cost_report(y, apply_threshold(s, row.threshold), a, 200.0)
        assert direct["amount_cost"] == pytest.approx(row.cost)
        assert direct["missed_amount"] == pytest.approx(row.missed_amount)


def test_amount_cost_report_by_hand() -> None:
    report = amount_cost_report(Y, apply_threshold(S, 0.8), A, review_cost=20.0)
    assert report == pytest.approx(
        {
            "missed_amount": 50.0,
            "caught_amount": 1010.0,
            "review_spend": 40.0,
            "amount_cost": 90.0,
            "amount_normalized_cost": 90 / 160,
        }
    )


def test_select_threshold_requires_amounts() -> None:
    config = EvaluationConfig(threshold_strategy="amount_cost", review_cost=20.0)
    with pytest.raises(ValueError, match="amounts"):
        select_threshold(Y, S, config)
    choice = select_threshold(Y, S, config, amounts=A)
    assert choice.threshold == 0.6


def test_evaluate_threshold_adds_amount_cost_when_given() -> None:
    config = EvaluationConfig(cost_false_negative=10.0, review_cost=20.0)
    choice = select_threshold(Y, S, config)
    without = evaluate_threshold(Y, S, choice, config)
    with_amounts = evaluate_threshold(Y, S, choice, config, amounts=A)
    assert "amount_cost" not in without
    assert with_amounts["cost"] == without["cost"]
    assert with_amounts["amount_cost"] == pytest.approx(80.0)


@pytest.mark.parametrize("bad", [np.array([1.0, -1.0]), np.array([1.0, np.nan])])
def test_invalid_amounts_rejected(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="amounts"):
        amount_cost_curve([0, 1], [0.1, 0.9], bad, review_cost=1.0)


def test_review_cost_must_be_positive() -> None:
    with pytest.raises(ConfigError, match="review_cost"):
        EvaluationConfig(review_cost=0.0)
    with pytest.raises(ValueError, match="review_cost"):
        amount_cost_curve(Y, S, A, review_cost=-1.0)

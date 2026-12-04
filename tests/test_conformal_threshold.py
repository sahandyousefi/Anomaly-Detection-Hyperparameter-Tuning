import numpy as np
import pytest
from scipy.stats import beta

from fraud_detection.config import ConfigError, EvaluationConfig
from fraud_detection.evaluation.thresholds import (
    apply_threshold,
    conformal_rank,
    conformal_recall_guarantee,
    conformal_recall_threshold,
    select_threshold,
    target_recall_threshold,
)


@pytest.mark.parametrize(
    ("n", "target", "rank"),
    [(20, 0.9, 2), (19, 0.9, 2), (9, 0.9, 1), (8, 0.9, 0), (99, 0.95, 5), (5, 1.0, 0)],
)
def test_conformal_rank(n, target, rank) -> None:
    assert conformal_rank(n, target) == rank


def test_threshold_is_the_kth_smallest_fraud_score() -> None:
    fraud = np.array([0.9, 0.2, 0.5, 0.7, 0.4, 0.8, 0.6, 0.3, 0.95, 0.85])
    legit = np.linspace(0.0, 0.6, 50)
    y = np.r_[np.ones_like(fraud), np.zeros_like(legit)]
    s = np.r_[fraud, legit]
    # n = 10, alpha = 0.2: k = floor(0.2 * 11) = 2, so the second smallest
    choice = conformal_recall_threshold(y, s, target_recall=0.8)
    assert choice.strategy == "conformal_recall"
    assert choice.threshold == 0.3
    assert choice.recall == pytest.approx(0.9)
    assert choice.flagged == int((s >= 0.3).sum())


def test_too_few_frauds_flag_everything() -> None:
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.1, 0.2, 0.3])
    choice = conformal_recall_threshold(y, s, target_recall=0.9)
    assert choice.threshold == -np.inf
    assert apply_threshold(np.array([-5.0, 0.0]), choice.threshold).all()
    assert conformal_recall_guarantee(2, 0.9).expected_recall == 1.0


def test_no_fraud_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one fraud"):
        conformal_recall_threshold(np.zeros(4), np.arange(4.0), 0.9)


def _simulated_recalls(rule, n_cal: int, target: float, reps: int = 3_000):
    rng = np.random.default_rng(0)
    recalls = np.empty(reps)
    legit = rng.normal(0.0, 1.0, 200)
    for r in range(reps):
        # Validation and test frauds are drawn from one distribution
        cal = rng.normal(2.0, 1.0, n_cal)
        test = rng.normal(2.0, 1.0, 400)
        y = np.r_[np.ones(n_cal), np.zeros(legit.size)]
        choice = rule(y, np.r_[cal, legit], target)
        recalls[r] = (test >= choice.threshold).mean()
    return recalls


def test_expected_recall_matches_the_guarantee() -> None:
    recalls = _simulated_recalls(conformal_recall_threshold, n_cal=20, target=0.9)
    guarantee = conformal_recall_guarantee(20, 0.9)
    assert guarantee.expected_recall == pytest.approx(1 - 2 / 21)
    assert recalls.mean() == pytest.approx(guarantee.expected_recall, abs=0.006)
    assert recalls.mean() >= 0.9
    # The recall given the validation draw follows Beta(n + 1 - k, k)
    assert np.quantile(recalls, 0.05) == pytest.approx(
        guarantee.recall_quantile, abs=0.02
    )
    assert guarantee.recall_quantile == pytest.approx(beta.ppf(0.05, 19, 2))


def test_empirical_target_recall_falls_short_of_its_target() -> None:
    recalls = _simulated_recalls(target_recall_threshold, n_cal=20, target=0.9)
    # Order statistic j = floor(0.1 * 20) + 1 = 3 gives 1 - 3 / 21
    assert recalls.mean() == pytest.approx(1 - 3 / 21, abs=0.006)
    assert recalls.mean() < 0.9


def test_select_threshold_dispatches_to_conformal() -> None:
    config = EvaluationConfig(threshold_strategy="conformal_recall", target_recall=0.8)
    y = np.r_[np.ones(10), np.zeros(10)]
    s = np.r_[np.linspace(0.5, 1.0, 10), np.linspace(0.0, 0.6, 10)]
    assert select_threshold(y, s, config) == conformal_recall_threshold(y, s, 0.8)


def test_guarantee_validates_inputs() -> None:
    with pytest.raises(ValueError):
        conformal_recall_guarantee(10, 0.9, level=1.0)
    with pytest.raises(ValueError):
        conformal_rank(10, 0.0)
    with pytest.raises(ConfigError):
        EvaluationConfig(threshold_strategy="conformal")

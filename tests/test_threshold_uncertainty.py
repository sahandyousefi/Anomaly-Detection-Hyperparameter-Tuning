import numpy as np
import pytest

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.metrics import cost_report
from fraud_detection.evaluation.threshold_uncertainty import (
    DECISION_METRICS,
    SOURCES,
    bootstrap_thresholds,
    threshold_uncertainty,
)
from fraud_detection.evaluation.thresholds import apply_threshold, select_threshold
from fraud_detection.evaluation.uncertainty import (
    bootstrap_metrics,
    resample_multiplicities,
)

STRATEGIES = ("cost", "target_recall", "amount_cost", "conformal_recall")


def _fold(seed: int, n: int = 600, n_steps: int = 30):
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.integers(1, n_steps + 1, n))
    y = (rng.random(n) < 0.1).astype(int)
    # Rounded scores create ties
    scores = np.round(np.clip(0.3 * y + rng.normal(0.4, 0.15, n), 0, 1), 2)
    return y, scores, steps, np.round(rng.lognormal(5, 1, n))


def _config(strategy: str = "cost", **kwargs: float) -> EvaluationConfig:
    return EvaluationConfig(
        threshold_strategy=strategy, cost_false_negative=10.0, **kwargs
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_replicates_equal_the_choice_on_repeated_rows(strategy: str) -> None:
    y, scores, steps, amounts = _fold(0)
    config = _config(strategy, target_recall=0.8, review_cost=50.0)
    drawn = bootstrap_thresholds(y, scores, steps, config, amounts, 40, seed=5)
    _, codes = np.unique(steps, return_inverse=True)
    multiplicities = resample_multiplicities(
        codes.max() + 1, 40, np.random.default_rng([5, 1])
    )
    for threshold, m in zip(drawn, multiplicities, strict=True):
        rows = np.repeat(np.arange(len(y)), m[codes])
        expected = select_threshold(y[rows], scores[rows], config, amounts[rows])
        assert threshold == expected.threshold


def test_expensive_reviews_choose_no_alert() -> None:
    y, scores, steps, _ = _fold(1)
    config = EvaluationConfig(cost_false_positive=1e6, cost_false_negative=1.0)
    scores = np.where(y == 1, 0.2, scores)
    drawn = bootstrap_thresholds(y, scores, steps, config, n_resamples=10)
    assert np.isposinf(drawn).all()
    table = threshold_uncertainty(
        y, scores, steps, y, scores, steps, config, n_resamples=10
    ).set_index(["quantity", "source"])
    assert table.loc[("threshold", "validation"), "n_valid"] == 0
    assert table.loc[("recall", "both"), "upper"] == 0.0


def test_sources_of_variation() -> None:
    config = _config()
    y_v, s_v, b_v, _ = _fold(2)
    y_t, s_t, b_t, _ = _fold(3)
    arguments = (y_v, s_v, b_v, y_t, s_t, b_t, config)
    table = threshold_uncertainty(*arguments, n_resamples=300, seed=4)
    assert len(table) == 1 + len(DECISION_METRICS) * len(SOURCES)
    indexed = table.set_index(["quantity", "source"])

    threshold = select_threshold(y_v, s_v, config).threshold
    report = cost_report(y_t, apply_threshold(s_t, threshold), config)
    fixed = bootstrap_metrics(y_t, s_t, b_t, threshold, 1.0, 10.0, 300, seed=4)
    for metric in DECISION_METRICS:
        for source in SOURCES:
            row = indexed.loc[(metric, source)]
            assert row["estimate"] == pytest.approx(report[metric])
            assert row["lower"] <= row["upper"]
        assert indexed.loc[(metric, "test")].to_dict() == fixed.loc[metric].to_dict()
    # Adding the threshold choice widens the interval of the recall
    spread = indexed["std_error"]
    assert spread[("recall", "both")] > spread[("recall", "test")]
    assert spread[("recall", "both")] > spread[("recall", "validation")]
    assert table.equals(threshold_uncertainty(*arguments, n_resamples=300, seed=4))


def test_resamples_without_fraud_are_dropped() -> None:
    y_t, s_t, b_t, _ = _fold(3)
    y = np.array([1, 0, 0, 0, 0, 0])
    steps = np.array([1, 1, 2, 2, 3, 3])
    scores = np.array([0.9, 0.1, 0.2, 0.3, 0.1, 0.2])
    drawn = bootstrap_thresholds(y, scores, steps, _config(), n_resamples=200)
    missing = int(np.isnan(drawn).sum())
    assert 0 < missing < 200
    assert set(drawn[~np.isnan(drawn)]) == {0.9}
    table = threshold_uncertainty(
        y, scores, steps, y_t, s_t, b_t, _config(), n_resamples=200
    ).set_index(["quantity", "source"])
    assert table.loc[("recall", "validation"), "n_valid"] == 200 - missing
    assert table.loc[("recall", "test"), "n_valid"] == 200


def test_invalid_inputs_rejected() -> None:
    y, scores, steps, _ = _fold(0)
    with pytest.raises(ValueError, match="amounts"):
        bootstrap_thresholds(y, scores, steps, _config("amount_cost"))
    with pytest.raises(ValueError, match="one value per row"):
        bootstrap_thresholds(y, scores, steps[:-1], _config())
    with pytest.raises(ValueError, match="confidence"):
        threshold_uncertainty(
            y, scores, steps, y, scores, steps, _config(), confidence=1.0
        )

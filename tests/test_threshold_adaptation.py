import numpy as np
import pytest

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.threshold_adaptation import (
    POLICIES,
    REPORT_COLUMNS,
    bayes_cutoff,
    threshold_adaptation,
)

CONFIG = EvaluationConfig(cost_false_positive=1.0, cost_false_negative=10.0)


def _period(n: int, prior: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prior).astype(int)
    x = rng.normal(loc=2.0 * y, scale=1.0)
    # A monotone but uncalibrated score, as from a rebalanced model
    return y, 1 / (1 + np.exp(-(x + 1.5)))


def test_bayes_cutoff() -> None:
    assert bayes_cutoff(1.0, 9.0) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        bayes_cutoff(0.0, 0.0)


def test_table_layout() -> None:
    y_s, s_s = _period(4_000, 0.05, seed=0)
    y_t, s_t = _period(4_000, 0.05, seed=1)
    table = threshold_adaptation(y_s, s_s, s_t, y_t, CONFIG)
    assert list(table.index) == list(POLICIES)
    assert list(table.columns) == list(REPORT_COLUMNS)
    assert table.loc["validation_threshold", "cost_change"] == 0
    assert np.isnan(table.loc["validation_threshold", "assumed_prior"])
    assert table.loc["bayes_source_prior", "assumed_prior"] == pytest.approx(y_s.mean())


def test_adaptation_lowers_cost_when_the_rate_rises() -> None:
    y_s, s_s = _period(30_000, 0.02, seed=2)
    y_t, s_t = _period(30_000, 0.10, seed=3)
    table = threshold_adaptation(y_s, s_s, s_t, y_t, CONFIG)
    assert table.loc["bayes_em_prior", "assumed_prior"] == pytest.approx(0.10, abs=0.01)
    # A higher rate lowers the optimal threshold, so the fixed rule misses frauds
    assert (
        table.loc["bayes_em_prior", "recall"]
        > table.loc["validation_threshold", "recall"]
    )
    assert table.loc["bayes_em_prior", "cost_change"] < -0.05
    assert table.loc["bayes_em_prior", "cost"] == pytest.approx(
        table.loc["bayes_observed_prior", "cost"], rel=0.03
    )


def test_adaptation_is_neutral_without_shift() -> None:
    y_s, s_s = _period(30_000, 0.05, seed=4)
    y_t, s_t = _period(30_000, 0.05, seed=5)
    table = threshold_adaptation(y_s, s_s, s_t, y_t, CONFIG)
    assert abs(table.loc["bayes_em_prior", "cost_change"]) < 0.05


def test_single_class_target_leaves_the_reference_empty() -> None:
    y_s, s_s = _period(4_000, 0.05, seed=6)
    _, s_t = _period(500, 0.05, seed=7)
    table = threshold_adaptation(y_s, s_s, s_t, np.zeros(500, int), CONFIG)
    assert table.loc["bayes_observed_prior"].isna().all()
    assert table.loc["bayes_em_prior", "flagged"] >= 0

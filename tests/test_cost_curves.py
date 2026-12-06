import numpy as np
import pytest

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.cost_curves import (
    cost_curve,
    cost_curve_summary,
    plot_cost_curve,
    probability_cost,
)
from fraud_detection.evaluation.metrics import cost_report


@pytest.fixture(scope="module")
def scored() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    y = (rng.random(3_000) < 0.05).astype(int)
    scores = np.clip(0.3 * y + rng.normal(0.3, 0.15, size=y.size), 0, 1)
    return y, scores


def test_probability_cost() -> None:
    assert probability_cost(0.5, 1.0, 1.0) == pytest.approx(0.5)
    assert probability_cost(0.01, 25.0, 1.0) == pytest.approx(0.25 / 1.24)
    assert probability_cost(0.0, 25.0, 1.0) == 0.0


@pytest.mark.parametrize(
    ("prior", "cost_fn", "cost_fp"), [(1.5, 1.0, 1.0), (0.5, -1.0, 1.0), (0.0, 1, 0)]
)
def test_probability_cost_rejects_invalid_conditions(
    prior: float, cost_fn: float, cost_fp: float
) -> None:
    with pytest.raises(ValueError):
        probability_cost(prior, cost_fn, cost_fp)


def test_threshold_line_ends_at_its_error_rates(scored) -> None:
    y, scores = scored
    curve = cost_curve(y, scores, threshold=0.5)
    flags = scores >= 0.5
    fpr = flags[y == 0].mean()
    fnr = (~flags[y == 1]).mean()
    assert curve["threshold"].iloc[0] == pytest.approx(fpr)
    assert curve["threshold"].iloc[-1] == pytest.approx(fnr)


def test_envelope_bounds_every_threshold_and_the_trivial_classifiers(scored) -> None:
    y, scores = scored
    envelope = cost_curve(y, scores, threshold=0.5)["envelope"]
    for t in (0.2, 0.4, 0.5, 0.7):
        line = cost_curve(y, scores, threshold=t)["threshold"]
        assert (envelope <= line + 1e-12).all()
    trivial = cost_curve(y, scores, threshold=0.5)["trivial"]
    assert (envelope <= trivial + 1e-12).all()
    assert envelope.iloc[0] == 0.0
    assert envelope.iloc[-1] == 0.0


def test_nec_matches_the_misclassification_cost(scored) -> None:
    y, scores = scored
    cost_fn, cost_fp = 25.0, 1.0
    summary = cost_curve_summary(y, scores, 0.5, cost_fn, cost_fp)
    p = y.mean()
    report = cost_report(y, scores >= 0.5, EvaluationConfig(cost_false_negative=25.0))
    expected = report["cost"] / (len(y) * (p * cost_fn + (1 - p) * cost_fp))
    assert summary["threshold_nec"] == pytest.approx(expected)
    assert summary["regret"] >= 0
    assert 0 <= summary["envelope_area"] <= summary["threshold_area"]
    assert 0 <= summary["pc_better_than_trivial"] <= 1


def test_perfect_scores_have_zero_envelope() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    curve = cost_curve(y, scores, threshold=0.5)
    assert np.allclose(curve["envelope"], 0.0)
    assert np.allclose(curve["threshold"], 0.0)


def test_single_class_rejected() -> None:
    with pytest.raises(ValueError, match="both classes"):
        cost_curve(np.zeros(5), np.linspace(0, 1, 5), threshold=0.5)


def test_plot_has_all_lines(scored) -> None:
    y, scores = scored
    fig = plot_cost_curve(cost_curve(y, scores, 0.5), operating_pc=0.3)
    assert len(fig.axes[0].get_lines()) == 5

import numpy as np
import pytest

from fraud_detection.evaluation.prior_shift import (
    adjust_posteriors,
    calibrated_prior_shift,
    em_prior_estimate,
    prior_shift_report,
)

SHIFT = 2.0


def _sample(n: int, prior: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prior).astype(int)
    x = rng.normal(loc=SHIFT * y, scale=1.0)
    return y, x


def _true_posterior(x: np.ndarray, prior: float) -> np.ndarray:
    # Exact posterior for N(0, 1) negatives and N(SHIFT, 1) positives
    log_odds = SHIFT * x - SHIFT**2 / 2 + np.log(prior / (1 - prior))
    return 1 / (1 + np.exp(-log_odds))


def test_adjust_posteriors_is_identity_at_the_source_prior():
    p = np.array([0.01, 0.2, 0.5, 0.97])
    np.testing.assert_allclose(adjust_posteriors(p, 0.1, 0.1), p)


def test_adjust_posteriors_matches_bayes_rule():
    _, x = _sample(500, 0.1, seed=0)
    source = _true_posterior(x, 0.1)
    np.testing.assert_allclose(
        adjust_posteriors(source, 0.1, 0.02), _true_posterior(x, 0.02), rtol=1e-9
    )


@pytest.mark.parametrize("target_prior", [0.01, 0.05, 0.2])
def test_em_recovers_the_target_prior(target_prior):
    source_prior = 0.08
    y, x = _sample(40_000, target_prior, seed=1)
    estimate = em_prior_estimate(_true_posterior(x, source_prior), source_prior)
    assert estimate.converged
    assert estimate.prior == pytest.approx(y.mean(), abs=0.01)


def test_em_beats_the_mean_posterior_under_shift():
    source_prior, target_prior = 0.2, 0.02
    y, x = _sample(40_000, target_prior, seed=2)
    report = prior_shift_report(_true_posterior(x, source_prior), source_prior, y)
    assert report["observed_rate"] == pytest.approx(y.mean())
    assert report["em_error"] < report["mean_posterior_error"]
    assert report["em_error"] < 0.005


def test_report_without_labels_leaves_errors_empty():
    report = prior_shift_report(np.array([0.1, 0.3, 0.6]), 0.2)
    assert report["observed_rate"] is None
    assert report["em_error"] is None
    assert report["n"] == 3


def test_calibrated_prior_shift_handles_inflated_scores():
    # Scores of a model trained on a 50/50 fold overstate the fraud odds
    y_source, x_source = _sample(20_000, 0.05, seed=3)
    y_target, x_target = _sample(20_000, 0.015, seed=4)
    report = calibrated_prior_shift(
        y_source,
        _true_posterior(x_source, 0.5),
        _true_posterior(x_target, 0.5),
        y_target,
    )
    assert report["source_prior"] == pytest.approx(y_source.mean())
    assert report["em_error"] < 0.005
    assert report["em_error"] < report["mean_posterior_error"]


@pytest.mark.parametrize(
    ("probs", "prior"),
    [([0.1, 1.2], 0.1), ([], 0.1), ([0.1, 0.2], 0.0), ([0.1, 0.2], 1.0)],
)
def test_invalid_inputs_raise(probs, prior):
    with pytest.raises(ValueError):
        em_prior_estimate(np.array(probs, dtype=float), prior)


def test_label_length_mismatch_raises():
    with pytest.raises(ValueError):
        prior_shift_report(np.array([0.1, 0.2]), 0.1, np.array([0, 1, 0]))

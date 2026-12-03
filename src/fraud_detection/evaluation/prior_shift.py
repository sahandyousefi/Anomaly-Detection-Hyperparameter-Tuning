r"""Label-free estimate of the fraud rate of a new period.

Labels of recent transactions arrive with a delay, so the fraud rate of the
period being scored is unknown at scoring time. Under prior shift the class
conditional densities :math:`p(x \mid y)` stay fixed and only the class prior
changes from :math:`\pi_s` (source, labelled) to :math:`\pi_t` (target,
unlabelled). Given posteriors :math:`p_i = P_s(Y = 1 \mid x_i)` that are
calibrated on the source period, the posteriors under a candidate prior
:math:`\pi` follow from Bayes' rule,

.. math::

    p_i(\pi) = \frac{(\pi / \pi_s) \, p_i}
        {(\pi / \pi_s) \, p_i + ((1 - \pi) / (1 - \pi_s)) \, (1 - p_i)},

and the EM procedure of Saerens et al. (2002) iterates

.. math::

    \pi^{(m + 1)} = \frac{1}{n} \sum_{i=1}^{n} p_i\bigl(\pi^{(m)}\bigr),
    \qquad \pi^{(0)} = \pi_s,

which increases the likelihood of the unlabelled target sample in :math:`\pi`
at every step. The mean of the unadjusted posteriors,
:math:`\bar{p} = n^{-1} \sum_i p_i` (probabilistic classify and count), is
the first EM step and is reported alongside as a reference estimate.

The estimate is only as good as the calibration of :math:`p_i` on the source
period. Scores from a model trained on a rebalanced fold are inflated and must
be recalibrated first; :func:`calibrated_prior_shift` fits a Platt calibrator
on the labelled source fold, so that :math:`\pi_s` is its observed fraud rate.
When :math:`p(x \mid y)` itself changes (new fraud patterns), the prior-shift
assumption fails and the estimate is biased.

References
----------
Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs
of a classifier to new a priori probabilities: a simple procedure. Neural
Computation, 14(1), 21-41.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from fraud_detection.evaluation.calibration import fit_calibrator

# Keeps the odds finite for posteriors of exactly 0 or 1
_EPS = 1e-12


@dataclass(frozen=True)
class PriorEstimate:
    """Result of the EM prior estimate.

    Attributes
    ----------
    prior
        Estimated positive rate of the target sample.
    iterations
        EM iterations performed.
    converged
        Whether successive estimates differed by less than the tolerance.
    """

    prior: float
    iterations: int
    converged: bool


def _check_prior(prior: float, name: str) -> None:
    if not 0.0 < prior < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1.")


def _posteriors(y_prob: ArrayLike) -> np.ndarray:
    p = np.asarray(y_prob, dtype="float64")
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("Posteriors must be a non-empty 1-D array.")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Posteriors must lie in [0, 1].")
    return np.clip(p, _EPS, 1 - _EPS)


def adjust_posteriors(
    y_prob: ArrayLike, source_prior: float, target_prior: float
) -> np.ndarray:
    """Posteriors re-weighted from the source prior to a target prior.

    Parameters
    ----------
    y_prob
        Posteriors calibrated on the source period.
    source_prior
        Positive rate under which ``y_prob`` is calibrated.
    target_prior
        Positive rate to adjust to.

    Returns
    -------
    numpy.ndarray
        Adjusted posteriors.
    """
    _check_prior(source_prior, "source_prior")
    _check_prior(target_prior, "target_prior")
    p = _posteriors(y_prob)
    positive = p * (target_prior / source_prior)
    negative = (1 - p) * ((1 - target_prior) / (1 - source_prior))
    return positive / (positive + negative)


def em_prior_estimate(
    y_prob: ArrayLike,
    source_prior: float,
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> PriorEstimate:
    """Estimate the positive rate of an unlabelled sample by EM.

    Parameters
    ----------
    y_prob
        Posteriors on the target sample, calibrated on the source period.
    source_prior
        Positive rate of the source period.
    tol
        Absolute change in the estimate below which the iteration stops.
    max_iter
        Upper bound on the number of iterations.

    Returns
    -------
    PriorEstimate
        Estimated prior and convergence information.
    """
    if tol <= 0 or max_iter < 1:
        raise ValueError("tol must be positive and max_iter at least 1.")
    p = _posteriors(y_prob)
    prior = source_prior
    for iteration in range(1, max_iter + 1):
        updated = float(adjust_posteriors(p, source_prior, prior).mean())
        # Keep the next adjustment defined if the estimate collapses to 0 or 1
        updated = min(max(updated, _EPS), 1 - _EPS)
        if abs(updated - prior) < tol:
            return PriorEstimate(updated, iteration, True)
        prior = updated
    return PriorEstimate(prior, max_iter, False)


def prior_shift_report(
    y_prob: ArrayLike, source_prior: float, y_true: ArrayLike | None = None
) -> dict[str, float | int | bool | None]:
    """EM and mean-posterior estimates of the target prior, with the truth.

    Parameters
    ----------
    y_prob
        Posteriors on the target sample, calibrated on the source period.
    source_prior
        Positive rate of the source period.
    y_true
        Labels of the target sample, when available, to measure the error of
        both estimates.

    Returns
    -------
    dict
        ``source_prior``, ``mean_posterior``, ``em_prior``, ``em_iterations``,
        ``em_converged``, and, with labels, ``observed_rate`` and the absolute
        errors ``mean_posterior_error`` and ``em_error``.
    """
    p = _posteriors(y_prob)
    estimate = em_prior_estimate(p, source_prior)
    report: dict[str, float | int | bool | None] = {
        "n": len(p),
        "source_prior": float(source_prior),
        "mean_posterior": float(p.mean()),
        "em_prior": estimate.prior,
        "em_iterations": estimate.iterations,
        "em_converged": estimate.converged,
        "observed_rate": None,
        "mean_posterior_error": None,
        "em_error": None,
    }
    if y_true is not None:
        y = np.asarray(y_true)
        if y.shape != p.shape or not np.isin(y, (0, 1)).all():
            raise ValueError("y_true must be binary and match y_prob in length.")
        observed = float(y.mean())
        report["observed_rate"] = observed
        report["mean_posterior_error"] = abs(float(p.mean()) - observed)
        report["em_error"] = abs(estimate.prior - observed)
    return report


def calibrated_prior_shift(
    y_source: ArrayLike,
    source_scores: ArrayLike,
    target_scores: ArrayLike,
    y_target: ArrayLike | None = None,
) -> dict[str, float | int | bool | None]:
    """Prior-shift report after Platt calibration on the labelled source fold.

    Parameters
    ----------
    y_source
        Labels of the source fold (the validation fold in a training run).
    source_scores
        Model scores on the source fold.
    target_scores
        Model scores on the target fold.
    y_target
        Labels of the target fold, used only to measure the error.

    Returns
    -------
    dict
        Output of :func:`prior_shift_report` on the calibrated target scores.
    """
    y = np.asarray(y_source)
    calibrator = fit_calibrator(y, source_scores, method="platt")
    source_prior = float(y.mean())
    target = calibrator.transform(target_scores)
    return prior_shift_report(target, source_prior, y_target)

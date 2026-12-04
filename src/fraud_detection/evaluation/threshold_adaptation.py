r"""Decision threshold re-derived for the estimated fraud rate of a new period.

The validation threshold is cost-optimal for the validation fraud rate. Under
prior shift the class-conditional densities stay fixed and only the rate
changes, so the threshold that minimises the expected cost moves with it. If
:math:`q(x)` is the posterior calibrated on the validation period, whose fraud
rate is :math:`\pi_s`, the posterior under a rate :math:`\pi` is
:math:`q_\pi(x)`, given by Bayes' rule in
:func:`fraud_detection.evaluation.prior_shift.adjust_posteriors`. The decision
that minimises :math:`c_{FN} \, FN + c_{FP} \, FP` flags :math:`x` when

.. math::

    q_\pi(x) \ge \frac{c_{FP}}{c_{FP} + c_{FN}}

(Elkan, 2001). The rate :math:`\pi_t` of the scored period is unknown, since
its labels arrive late, so it is replaced by the EM estimate of Saerens et al.
(2002) computed from the unlabelled scores.

:func:`threshold_adaptation` scores one target period with four policies:

``validation_threshold``
    The empirical cost-optimal threshold of the validation fold, held fixed.
``bayes_source_prior``
    The Bayes rule on Platt-calibrated posteriors at :math:`\pi_s`. It differs
    from the first policy only through calibration error and the variance of
    the empirical threshold, and isolates that effect.
``bayes_em_prior``
    The Bayes rule after adjusting the posteriors to the EM estimate of
    :math:`\pi_t`; the adaptive policy.
``bayes_observed_prior``
    The same rule at the observed target rate. It needs the labels and is
    reported only as the reference that a perfect rate estimate would reach.

All four are monotone in the raw score, so each is a score threshold. The
comparison inherits the assumptions of the EM estimate: posteriors calibrated
on the validation period, and :math:`p(x \mid y)` unchanged between periods.

References
----------
Elkan, C. (2001). The foundations of cost-sensitive learning. Proceedings of
the 17th International Joint Conference on Artificial Intelligence, 973-978.

Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs
of a classifier to new a priori probabilities: a simple procedure. Neural
Computation, 14(1), 21-41.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.calibration import fit_calibrator
from fraud_detection.evaluation.metrics import cost_report
from fraud_detection.evaluation.prior_shift import (
    adjust_posteriors,
    em_prior_estimate,
)
from fraud_detection.evaluation.thresholds import (
    apply_threshold,
    cost_optimal_threshold,
)

POLICIES: tuple[str, ...] = (
    "validation_threshold",
    "bayes_source_prior",
    "bayes_em_prior",
    "bayes_observed_prior",
)

REPORT_COLUMNS: tuple[str, ...] = (
    "assumed_prior",
    "flagged",
    "recall",
    "precision",
    "cost",
    "normalized_cost",
    "cost_change",
)


def bayes_cutoff(cost_fp: float, cost_fn: float) -> float:
    """Posterior above which flagging is cheaper than not flagging."""
    if cost_fp < 0 or cost_fn < 0 or cost_fp + cost_fn == 0:
        raise ValueError("Costs must be non-negative and not both zero.")
    return cost_fp / (cost_fp + cost_fn)


def _row(
    y_target: np.ndarray,
    decisions: np.ndarray,
    config: EvaluationConfig,
    prior: float,
) -> dict[str, float]:
    report = cost_report(y_target, decisions, config)
    return {
        "assumed_prior": prior,
        "flagged": report["tp"] + report["fp"],
        "recall": report["recall"],
        "precision": report["precision"],
        "cost": report["cost"],
        "normalized_cost": report["normalized_cost"],
    }


def threshold_adaptation(
    y_source: ArrayLike,
    source_scores: ArrayLike,
    target_scores: ArrayLike,
    y_target: ArrayLike,
    config: EvaluationConfig,
) -> pd.DataFrame:
    """Test cost of the fixed and the prior-adapted decision rules.

    Parameters
    ----------
    y_source
        Labels of the source fold (the validation fold), with both classes.
    source_scores
        Model scores on the source fold.
    target_scores
        Model scores on the target fold.
    y_target
        Labels of the target fold, used to evaluate the decisions and for the
        observed-rate reference only.
    config
        Unit costs :math:`c_{FP}` and :math:`c_{FN}`.

    Returns
    -------
    pandas.DataFrame
        One row per policy in :data:`POLICIES`, with the columns in
        :data:`REPORT_COLUMNS`. ``assumed_prior`` is the rate the rule is
        tuned to (NaN for the empirical threshold), and ``cost_change`` is the
        relative change in cost against ``validation_threshold``. The
        observed-rate row is NaN when the target fold has a single class.
    """
    y_s = np.asarray(y_source)
    y_t = np.asarray(y_target)
    c_fp, c_fn = config.cost_false_positive, config.cost_false_negative
    fixed = cost_optimal_threshold(y_s, source_scores, c_fp, c_fn).threshold
    rows = {
        "validation_threshold": _row(
            y_t, apply_threshold(target_scores, fixed), config, np.nan
        )
    }

    calibrator = fit_calibrator(y_s, source_scores, method="platt")
    posteriors = calibrator.transform(target_scores)
    source_prior = float(y_s.mean())
    observed = float(y_t.mean())
    priors = {
        "bayes_source_prior": source_prior,
        "bayes_em_prior": em_prior_estimate(posteriors, source_prior).prior,
        "bayes_observed_prior": observed if 0 < observed < 1 else np.nan,
    }
    cutoff = bayes_cutoff(c_fp, c_fn)
    for policy, prior in priors.items():
        if np.isnan(prior):
            rows[policy] = dict.fromkeys(REPORT_COLUMNS[:-1], np.nan)
            continue
        adjusted = adjust_posteriors(posteriors, source_prior, prior)
        rows[policy] = _row(y_t, (adjusted >= cutoff).astype("int8"), config, prior)

    table = pd.DataFrame.from_dict(rows, orient="index").reindex(list(POLICIES))
    base = table.loc["validation_threshold", "cost"]
    table["cost_change"] = table["cost"] / base - 1 if base > 0 else np.nan
    table.index.name = "policy"
    return table[list(REPORT_COLUMNS)]

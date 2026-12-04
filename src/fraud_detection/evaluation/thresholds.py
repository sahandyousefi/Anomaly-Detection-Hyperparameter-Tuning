r"""Decision threshold selection on the validation fold.

The threshold is a model parameter like any other and is chosen on the
validation fold only. The test fold is then scored once at the chosen value,
so the reported cost and recall are not optimistically biased by the choice.

Four strategies are supported.

``cost``
    Minimize the validation misclassification cost

    .. math::

        t^\ast = \arg\min_t \; c_{FN} \, FN(t) + c_{FP} \, FP(t),

    searched over every distinct score (plus :math:`t = \infty`, flag nothing).
    Among equal-cost thresholds the highest is kept, since it raises fewer
    alerts.

``target_recall``
    Take the highest threshold whose validation recall is at least
    :math:`r^\ast`. Lowering the threshold can only add false positives, so
    this is the threshold with the fewest false positives that meets the
    recall requirement.

``amount_cost``
    Minimize the amount-weighted validation cost

    .. math::

        t^\ast = \arg\min_t \sum_{i \in FN(t)} a_i
        + c_R \, \big(TP(t) + FP(t)\big),

    where a missed fraud costs its amount :math:`a_i` and every alert costs
    the review cost :math:`c_R`. Unlike ``cost``, this favours thresholds that
    catch the large frauds, at the price of missing more small ones. The
    transaction amounts must be passed alongside the scores.

``conformal_recall``
    Class-conditional split-conformal threshold (Vovk et al., 2005;
    Angelopoulos and Bates, 2023). With :math:`n` validation frauds, sorted
    scores :math:`s_{(1)} \le \dots \le s_{(n)}`, and
    :math:`\alpha = 1 - r^\ast`, the threshold is

    .. math::

        t^\ast = s_{(k)}, \qquad k = \lfloor \alpha (n + 1) \rfloor,

    and :math:`t^\ast = -\infty` (flag everything) when :math:`k = 0`. If the
    score of a test fraud is exchangeable with the validation fraud scores,
    its rank among the :math:`n + 1` scores is uniform, so

    .. math::

        P\big(s(X) \ge t^\ast \mid Y = 1\big) \ge 1 - \frac{k}{n + 1}
        \ge 1 - \alpha,

    with equality in the middle for continuous scores. The left side is the
    expected test recall. ``target_recall`` takes the order statistic
    :math:`s_{(j)}` with :math:`j = \lfloor \alpha n \rfloor + 1`, whose
    expected test recall :math:`1 - j / (n + 1)` can fall below the target
    (0.857 for :math:`n = 20`, :math:`\alpha = 0.1`); the conformal rank is
    the largest that meets it, so it raises the fewest alerts with the
    guarantee. The guarantee is marginal over the validation draw.
    Given the validation scores, the recall on a large test period is
    distributed as :math:`\mathrm{Beta}(n + 1 - k, k)`, which
    :func:`conformal_recall_guarantee` reports as a lower quantile.

Every strategy assumes that the score distribution and the prevalence on the
test period resemble those on the validation period. Drift between the two
periods shifts the realized recall and cost away from their validation values,
and it breaks the exchangeability on which the conformal guarantee rests.

References
----------
Angelopoulos, A. N., and Bates, S. (2023). Conformal prediction: a gentle
introduction. *Foundations and Trends in Machine Learning*, 16(4), 494-591.

Vovk, V., Gammerman, A., and Shafer, G. (2005). *Algorithmic Learning in a
Random World*. Springer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import beta

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.metrics import (
    amount_cost_curve,
    amount_cost_report,
    cost_curve,
    cost_report,
)


@dataclass(frozen=True)
class ThresholdChoice:
    """A decision threshold and its operating point on the fold it was fitted on.

    ``threshold`` is ``inf`` when flagging nothing is optimal. ``precision`` is
    NaN when no row is flagged.
    """

    strategy: str
    threshold: float
    precision: float
    recall: float
    cost: float
    normalized_cost: float
    flagged: int


def apply_threshold(y_score: ArrayLike, threshold: float) -> np.ndarray:
    """Binary decisions, 1 where the score is at or above ``threshold``."""
    return (np.asarray(y_score, dtype="float64") >= threshold).astype("int8")


def _choice_from_row(row: pd.Series, strategy: str) -> ThresholdChoice:
    flagged = int(row["tp"] + row["fp"])
    positives = row["tp"] + row["fn"]
    return ThresholdChoice(
        strategy=strategy,
        threshold=float(row["threshold"]),
        precision=row["tp"] / flagged if flagged else np.nan,
        recall=float(row["tp"] / positives),
        cost=float(row["cost"]),
        normalized_cost=float(row["normalized_cost"]),
        flagged=flagged,
    )


def cost_optimal_threshold(
    y_true: ArrayLike, y_score: ArrayLike, cost_fp: float, cost_fn: float
) -> ThresholdChoice:
    """Threshold with the lowest misclassification cost.

    Parameters
    ----------
    y_true
        Binary validation labels.
    y_score
        Validation scores, higher meaning more likely fraud.
    cost_fp, cost_fn
        Unit costs of a false positive and a false negative.

    Returns
    -------
    ThresholdChoice
        The cheapest threshold; the highest one among ties.
    """
    curve = cost_curve(y_true, y_score, cost_fp, cost_fn)
    # The curve is ordered by decreasing threshold, so argmin keeps the highest
    best = int(np.argmin(curve["cost"].to_numpy()))
    return _choice_from_row(curve.iloc[best], "cost")


def amount_cost_optimal_threshold(
    y_true: ArrayLike, y_score: ArrayLike, amounts: ArrayLike, review_cost: float
) -> ThresholdChoice:
    """Threshold with the lowest amount-weighted cost.

    Parameters
    ----------
    y_true
        Binary validation labels.
    y_score
        Validation scores, higher meaning more likely fraud.
    amounts
        Validation transaction amounts.
    review_cost
        Cost of reviewing one alert, in the currency of ``amounts``.

    Returns
    -------
    ThresholdChoice
        The cheapest threshold; the highest one among ties. ``cost`` and
        ``normalized_cost`` are amount-weighted.
    """
    curve = amount_cost_curve(y_true, y_score, amounts, review_cost)
    best = int(np.argmin(curve["cost"].to_numpy()))
    return _choice_from_row(curve.iloc[best], "amount_cost")


def target_recall_threshold(
    y_true: ArrayLike,
    y_score: ArrayLike,
    target_recall: float,
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
) -> ThresholdChoice:
    """Highest threshold whose recall reaches ``target_recall``.

    Parameters
    ----------
    y_true
        Binary validation labels.
    y_score
        Validation scores, higher meaning more likely fraud.
    target_recall
        Required recall in ``(0, 1]``.
    cost_fp, cost_fn
        Unit costs, used only to report the cost of the chosen threshold.

    Returns
    -------
    ThresholdChoice
        The feasible threshold with the fewest flagged rows.
    """
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1].")
    curve = cost_curve(y_true, y_score, cost_fp, cost_fn)
    recall = curve["tp"].to_numpy() / (curve["tp"].iloc[0] + curve["fn"].iloc[0])
    # Recall is non-decreasing down the curve and reaches 1 on the last row;
    # the tolerance absorbs rounding in tp / positives
    first = int(np.argmax(recall >= target_recall - 1e-12))
    return _choice_from_row(curve.iloc[first], "target_recall")


@dataclass(frozen=True)
class ConformalRecall:
    r"""Recall guarantee of the split-conformal threshold.

    Attributes
    ----------
    n_positives
        Number of validation frauds :math:`n`.
    rank
        Order statistic :math:`k` used as the threshold; zero flags all rows.
    expected_recall
        :math:`1 - k / (n + 1)`, the expected test recall under
        exchangeability with continuous scores.
    recall_quantile
        Lower ``level`` quantile of the recall on a large test period, given
        the validation draw.
    level
        Probability level of ``recall_quantile``.
    """

    n_positives: int
    rank: int
    expected_recall: float
    recall_quantile: float
    level: float


def conformal_rank(n_positives: int, target_recall: float) -> int:
    r"""Order statistic :math:`\lfloor (1 - r^\ast)(n + 1) \rfloor`."""
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1].")
    if n_positives < 0:
        raise ValueError("n_positives must be non-negative.")
    # The tolerance keeps e.g. 0.1 * 20 from flooring to 1
    return min(math.floor((1 - target_recall) * (n_positives + 1) + 1e-9), n_positives)


def conformal_recall_guarantee(
    n_positives: int, target_recall: float, level: float = 0.05
) -> ConformalRecall:
    r"""Expected recall and recall quantile of the split-conformal threshold.

    Parameters
    ----------
    n_positives
        Number of validation frauds.
    target_recall
        Target :math:`r^\ast = 1 - \alpha`.
    level
        Probability of the lower quantile, e.g. 0.05 for the recall reached
        with probability 0.95 over the validation draw.

    Returns
    -------
    ConformalRecall
        Rank, expected recall, and recall quantile.
    """
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1).")
    k = conformal_rank(n_positives, target_recall)
    if k == 0:
        return ConformalRecall(n_positives, 0, 1.0, 1.0, level)
    return ConformalRecall(
        n_positives=n_positives,
        rank=k,
        expected_recall=1 - k / (n_positives + 1),
        recall_quantile=float(beta.ppf(level, n_positives + 1 - k, k)),
        level=level,
    )


def conformal_recall_threshold(
    y_true: ArrayLike,
    y_score: ArrayLike,
    target_recall: float,
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
) -> ThresholdChoice:
    r"""Split-conformal threshold on the validation fraud scores.

    Parameters
    ----------
    y_true
        Binary validation labels with at least one fraud.
    y_score
        Validation scores, higher meaning more likely fraud.
    target_recall
        Target :math:`r^\ast`; the expected test recall is at least this
        value under exchangeability.
    cost_fp, cost_fn
        Unit costs, used only to report the cost of the chosen threshold.

    Returns
    -------
    ThresholdChoice
        The threshold :math:`s_{(k)}` and its validation operating point;
        ``-inf`` when :math:`k = 0`.
    """
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype="float64")
    fraud_scores = np.sort(s[y == 1])
    if fraud_scores.size == 0:
        raise ValueError("The conformal threshold needs at least one fraud.")
    k = conformal_rank(fraud_scores.size, target_recall)
    curve = cost_curve(y, s, cost_fp, cost_fn)
    if k == 0:
        choice = _choice_from_row(curve.iloc[-1], "conformal_recall")
        return replace(choice, threshold=-np.inf)
    row = int(np.flatnonzero(curve["threshold"].to_numpy() == fraud_scores[k - 1])[0])
    return _choice_from_row(curve.iloc[row], "conformal_recall")


def select_threshold(
    y_true: ArrayLike,
    y_score: ArrayLike,
    config: EvaluationConfig,
    amounts: ArrayLike | None = None,
) -> ThresholdChoice:
    """Choose the threshold on validation data with the configured strategy.

    Parameters
    ----------
    y_true
        Binary validation labels.
    y_score
        Validation scores.
    config
        Strategy, unit costs, review cost, and target recall.
    amounts
        Validation transaction amounts; required by ``amount_cost``.

    Returns
    -------
    ThresholdChoice
        Chosen threshold and its validation operating point.
    """
    c_fp, c_fn = config.cost_false_positive, config.cost_false_negative
    if config.threshold_strategy == "cost":
        return cost_optimal_threshold(y_true, y_score, c_fp, c_fn)
    if config.threshold_strategy == "amount_cost":
        if amounts is None:
            raise ValueError("The amount_cost strategy needs transaction amounts.")
        return amount_cost_optimal_threshold(
            y_true, y_score, amounts, config.review_cost
        )
    if config.threshold_strategy == "conformal_recall":
        return conformal_recall_threshold(
            y_true, y_score, config.target_recall, c_fp, c_fn
        )
    return target_recall_threshold(y_true, y_score, config.target_recall, c_fp, c_fn)


def evaluate_threshold(
    y_true: ArrayLike,
    y_score: ArrayLike,
    choice: ThresholdChoice,
    config: EvaluationConfig,
    amounts: ArrayLike | None = None,
) -> dict[str, float]:
    """Cost report of a fixed threshold on a held-out fold.

    Parameters
    ----------
    y_true
        Binary labels of the held-out fold.
    y_score
        Scores of the held-out fold.
    choice
        Threshold fitted on the validation fold.
    config
        Source of the unit and review costs.
    amounts
        Transaction amounts of the fold. When given, the amount-weighted cost
        is reported as well, whatever the strategy.

    Returns
    -------
    dict
        :func:`~fraud_detection.evaluation.metrics.cost_report` output plus
        the ``threshold`` used, and the
        :func:`~fraud_detection.evaluation.metrics.amount_cost_report` output
        when ``amounts`` is given.
    """
    decisions = apply_threshold(y_score, choice.threshold)
    report = {"threshold": choice.threshold, **cost_report(y_true, decisions, config)}
    if amounts is not None:
        report.update(
            amount_cost_report(y_true, decisions, amounts, config.review_cost)
        )
    return report

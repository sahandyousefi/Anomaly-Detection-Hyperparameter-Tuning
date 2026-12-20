r"""Decision threshold chosen with the review queue it creates.

The cost-optimal threshold ignores review capacity: every extra alert costs
:math:`c_{FP}` when it is wrong, but also delays the alerts behind it. With
:math:`E(t)` the exposure of the review queue at threshold :math:`t`, in
amount-steps (see :mod:`fraud_detection.evaluation.review_queue`), and
:math:`\lambda` the cost of one unit of fraud amount left unconfirmed for one
step, the threshold here minimises

.. math::

    J(t) = C(t) + \lambda \, E(t), \qquad
    C(t) = c_{FN} \, FN(t) + c_{FP} \, FP(t),

on the validation fold, with the queue simulated at each candidate.

Two properties keep the search exact without simulating every distinct score.
They hold for equal review times and for a queue order in which, at any time, the
alerts are ranked independently of which of them are waiting. This covers arrival
order, any fixed priority, and a fixed priority with a maximum wait.

1. *Only fraud scores (and flagging nothing) need to be tried.* Take the same
   queue with one more alert. The set of waiting alerts is then, at any time,
   either the original set or the original set plus one alert, so no original
   alert is reviewed earlier. Lowering :math:`t` between two fraud scores adds
   legitimate alerts only, which lowers neither :math:`C` nor :math:`E`.
2. *Candidates with* :math:`C(t)` *above the best* :math:`J` *so far can be
   skipped*, since :math:`E(t) \ge 0`. Candidates are visited by increasing
   :math:`C(t)`, and the search stops at the first one above the bound.

The unit costs and :math:`\lambda` share one scale. A fraud of amount
:math:`a` that waits :math:`d` steps costs as much as a missed fraud when
:math:`\lambda \, a \, d = c_{FN}`. Beyond that point the objective prefers to
miss the fraud, because a missed fraud has no delay in :math:`E`, so
:math:`\lambda` has to be set with the amounts and the delays to be expected in
mind. The choice also assumes that the alert volume of the validation period
carries over to the test period, in addition to the assumptions of the
cost-optimal threshold.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.metrics import cost_curve
from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue

UNCONSTRAINED = "unconstrained"
QUEUE_AWARE = "queue_aware"
QUEUE_COST_METRICS: tuple[str, ...] = (
    "threshold",
    "alerts",
    "recall",
    "precision",
    "misclassification_cost",
    "fraud_amount_steps",
    "delay_cost",
    "total_cost",
    "mean_delay",
    "max_backlog",
    "unreviewed",
)


@dataclass(frozen=True)
class ReviewCosts:
    """Unit costs of the joint objective, all on one scale.

    Attributes
    ----------
    false_positive, false_negative
        Cost of a false alert and of a missed fraud.
    amount_step
        Cost of one unit of fraud amount that waits one step for its review.
    """

    false_positive: float
    false_negative: float
    amount_step: float

    def __post_init__(self) -> None:
        if min(self.false_positive, self.false_negative, self.amount_step) < 0:
            raise ValueError("Costs must be non-negative.")


@dataclass(frozen=True)
class ReviewFold:
    """Rows of one fold as the review queue sees them.

    Attributes
    ----------
    y_true, y_score, steps, amount
        Labels, scores, integer steps, and amounts.
    priorities
        Review priority of each row by name of the order; ``None`` as a value
        stands for order of arrival.
    """

    y_true: np.ndarray
    y_score: np.ndarray
    steps: np.ndarray
    amount: np.ndarray
    priorities: Mapping[str, np.ndarray | None]


@dataclass(frozen=True)
class QueueThreshold:
    """Minimiser of the joint objective on one fold.

    ``threshold`` is ``inf`` when flagging nothing is optimal, and
    ``simulations`` counts the candidates whose queue was evaluated.
    """

    threshold: float
    total_cost: float
    simulations: int


def queue_cost_report(
    fold: ReviewFold,
    threshold: float,
    capacity: int | ArrayLike,
    costs: ReviewCosts,
    order: str,
    summaries: dict[float, dict[str, float]] | None = None,
    max_wait: int | None = None,
) -> dict[str, float]:
    """Misclassification and delay cost of a threshold on one fold.

    Parameters
    ----------
    fold
        Rows to evaluate.
    threshold
        Rows with a score at or above it raise an alert.
    capacity
        Reviews per step, constant or by hour of day.
    costs
        Unit costs.
    order
        Key of ``fold.priorities``.
    summaries
        Queue summaries by threshold, read and extended in place. The queue
        does not depend on the unit costs, so one dictionary can serve several
        ``costs`` for the same fold, capacity, order, and maximum wait.
    max_wait
        Steps after which a waiting alert goes before the priority (see
        :mod:`fraud_detection.evaluation.bounded_waiting`); ``None`` for no
        bound.

    Returns
    -------
    dict
        The entries of :data:`QUEUE_COST_METRICS`. ``precision`` is NaN
        without alerts and ``recall`` is NaN without frauds.
    """
    queue = None if summaries is None else summaries.get(threshold)
    if queue is None:
        queue = summarize_queue(
            simulate_queue(
                fold.y_true,
                fold.y_score,
                fold.steps,
                fold.amount,
                threshold,
                capacity,
                priority=fold.priorities[order],
                max_wait=max_wait,
            )
        )
        if summaries is not None:
            summaries[threshold] = queue
    alerts, caught = queue["alerts"], queue["frauds_alerted"]
    frauds = float(np.sum(fold.y_true))
    misclassification = costs.false_negative * (
        frauds - caught
    ) + costs.false_positive * (alerts - caught)
    delay = costs.amount_step * queue["fraud_amount_steps"]
    return {
        "threshold": float(threshold),
        "alerts": alerts,
        "recall": caught / frauds if frauds else float("nan"),
        "precision": caught / alerts if alerts else float("nan"),
        "misclassification_cost": misclassification,
        "fraud_amount_steps": queue["fraud_amount_steps"],
        "delay_cost": delay,
        "total_cost": misclassification + delay,
        "mean_delay": queue["mean_delay"],
        "max_backlog": queue["max_backlog"],
        "unreviewed": queue["unreviewed"],
    }


def select_queue_threshold(
    fold: ReviewFold,
    capacity: int | ArrayLike,
    costs: ReviewCosts,
    order: str,
    summaries: dict[float, dict[str, float]] | None = None,
    max_wait: int | None = None,
) -> QueueThreshold:
    """Threshold with the lowest misclassification plus delay cost.

    Parameters
    ----------
    fold
        Validation rows, with at least one fraud.
    capacity
        Reviews per step, constant or by hour of day.
    costs
        Unit costs.
    order
        Key of ``fold.priorities``.
    summaries, max_wait
        As in :func:`queue_cost_report`.

    Returns
    -------
    QueueThreshold
        The cheapest threshold over all distinct scores; the highest one
        among ties.
    """
    curve = cost_curve(
        fold.y_true, fold.y_score, costs.false_positive, costs.false_negative
    )
    fraud_scores = fold.y_score[fold.y_true == 1]
    threshold = curve["threshold"].to_numpy()
    candidate = np.isin(threshold, fraud_scores) | np.isinf(threshold)
    threshold, cost = threshold[candidate], curve["cost"].to_numpy()[candidate]
    best_total, best_threshold, simulations = np.inf, np.inf, 0
    for i in np.lexsort((-threshold, cost)):
        if cost[i] > best_total:
            break
        report = queue_cost_report(
            fold, threshold[i], capacity, costs, order, summaries, max_wait
        )
        simulations += 1
        total = report["total_cost"]
        if (total, -threshold[i]) < (best_total, -best_threshold):
            best_total, best_threshold = total, float(threshold[i])
    return QueueThreshold(best_threshold, best_total, simulations)


def cost_optimal_threshold(fold: ReviewFold, costs: ReviewCosts) -> float:
    """Threshold with the lowest misclassification cost, ignoring the queue.

    Returns the highest threshold among ties, and ``inf`` when flagging nothing
    is optimal.
    """
    curve = cost_curve(
        fold.y_true, fold.y_score, costs.false_positive, costs.false_negative
    )
    # Thresholds decrease down the curve, so argmin keeps the highest of ties
    return float(curve["threshold"].iloc[int(np.argmin(curve["cost"]))])


def compare_queue_thresholds(
    validation: ReviewFold,
    test: ReviewFold,
    capacity: int | ArrayLike,
    costs: ReviewCosts,
) -> pd.DataFrame:
    """Cost-optimal threshold with and without the queue, per review order.

    Parameters
    ----------
    validation
        Fold on which both thresholds are chosen.
    test
        Fold on which they are compared, with the same review orders.
    capacity
        Reviews per step, constant or by hour of day.
    costs
        Unit costs. The unconstrained threshold ignores ``amount_step``.

    Returns
    -------
    pandas.DataFrame
        Two rows per order and fold, with columns ``order``, ``rule``
        (``unconstrained`` or ``queue_aware``), ``fold``, and
        :data:`QUEUE_COST_METRICS`.
    """
    if set(validation.priorities) != set(test.priorities):
        raise ValueError("Both folds must define the same review orders.")
    unconstrained = cost_optimal_threshold(validation, costs)
    rows = []
    for order in validation.priorities:
        chosen = select_queue_threshold(validation, capacity, costs, order)
        rules = {UNCONSTRAINED: unconstrained, QUEUE_AWARE: chosen.threshold}
        for rule, threshold in rules.items():
            for name, fold in (("validation", validation), ("test", test)):
                report = queue_cost_report(fold, threshold, capacity, costs, order)
                rows.append({"order": order, "rule": rule, "fold": name, **report})
    return pd.DataFrame(rows, columns=["order", "rule", "fold", *QUEUE_COST_METRICS])


__all__ = [
    "QUEUE_AWARE",
    "QUEUE_COST_METRICS",
    "UNCONSTRAINED",
    "QueueThreshold",
    "ReviewCosts",
    "ReviewFold",
    "compare_queue_thresholds",
    "cost_optimal_threshold",
    "queue_cost_report",
    "select_queue_threshold",
]

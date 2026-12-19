r"""Order in which a review team works the waiting alerts.

The review queue of :mod:`fraud_detection.evaluation.review_queue` works
alerts in order of arrival. When alerts wait, the order decides which frauds
are confirmed early. The following rules are compared under the same alerts and the
same budget :math:`B_\tau`:

``arrival``
    First in, first out, by decreasing score within a step.
``score``
    Highest score among the waiting alerts first.
``expected_loss``
    Highest :math:`p_i \, \mathrm{amount}_i` first, with :math:`p_i` a
    calibrated probability of fraud.
``loss_rate``
    Highest :math:`p_i \, \mathrm{amount}_i / w_i` first, with :math:`w_i` the
    expected review time, when review times are unequal.

With :math:`y_i` the label and :math:`d_i` the delay of alert :math:`i`,
censored at the last step for unreviewed alerts, the exposure of the frauds is
:math:`E = \sum_i y_i \, \mathrm{amount}_i \, d_i`. An order that uses only the
scores and amounts fixes the :math:`d_i` before the labels are known, so with
:math:`p_i = P(y_i = 1 \mid s_i, \mathrm{amount}_i)`

.. math::

    \mathbb{E}[E] = \sum_i p_i \, \mathrm{amount}_i \, d_i .

The sum equals the total weight :math:`p_i \, \mathrm{amount}_i` waiting at the
end of each step, added over the steps before the last. When every review takes
one unit of time, working the highest weight first minimises the waiting weight
at the end of every step by an exchange argument, so ``expected_loss``
minimises :math:`\mathbb{E}[E]` among all orders, for any arrival pattern and
capacity profile. This is the unit-time case of weighted completion-time
scheduling (Smith, 1956).

With unequal review times ``expected_loss`` ignores that a long review holds
back the alerts behind it. ``loss_rate`` ranks by the weight removed from the
queue per unit of review work. The rule minimises the weighted completion time
when all alerts are present at the start (Smith, 1956), and the mean weighted
wait in a stationary queue with Poisson arrivals and alert classes (Cox and
Smith, 1961). For the arrivals of a given log it is a heuristic, since a long
review that has started can delay a heavier alert that arrives later. The two
rules are equal when every review takes the same time.

The property concerns the expectation under :math:`p_i`. The realised exposure
on a test fold can be lower under another order. Calibration of the score alone
gives :math:`P(y_i = 1 \mid s_i)`, which matches the required probability only
if the amount adds nothing to the score. A priority order also has no bound on the
waiting time of a low-priority alert, which the maximum delay and the number
of unreviewed frauds show. The order of
:mod:`fraud_detection.evaluation.bounded_waiting` adds one.

References
----------
Cox, D. R., and Smith, W. L. (1961). Queues. Methuen.

Smith, W. E. (1956). Various optimizers for single-stage production. Naval
Research Logistics Quarterly, 3(1-2), 59-66.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.review_queue import (
    QueueResult,
    simulate_queue,
    summarize_queue,
)

ARRIVAL = "arrival"
SCORE = "score"
EXPECTED_LOSS = "expected_loss"
LOSS_RATE = "loss_rate"
_QUEUE_METRICS: tuple[str, ...] = (
    "mean_delay",
    "p90_delay",
    "max_delay",
    "unreviewed",
    "unreviewed_fraud_amount",
    "max_exposed_fraud_amount",
    "fraud_amount_steps",
)
ORDER_METRICS: tuple[str, ...] = (
    "mean_fraud_delay",
    "unreviewed_frauds",
    *_QUEUE_METRICS,
    "exposure_vs_arrival",
    "expected_amount_steps",
)


def expected_loss(probability: ArrayLike, amount: ArrayLike) -> np.ndarray:
    """Probability of fraud times transaction amount.

    Parameters
    ----------
    probability
        Calibrated probabilities in ``[0, 1]``.
    amount
        Non-negative transaction amounts.

    Returns
    -------
    numpy.ndarray
        Expected loss of each row if it is left unreviewed.
    """
    p = np.asarray(probability, dtype=float)
    a = np.asarray(amount, dtype=float)
    if p.shape != a.shape:
        raise ValueError("probability and amount must have equal length.")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilities must lie in [0, 1].")
    return p * a


def compare_review_orders(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    amount: ArrayLike,
    threshold: float,
    capacity: int | ArrayLike,
    probability: ArrayLike | None = None,
    durations: ArrayLike | None = None,
) -> pd.DataFrame:
    """Review queue worked by arrival and under each priority rule.

    Parameters
    ----------
    y_true, y_score, steps, amount
        Labels, scores, integer steps, and amounts of the evaluated fold.
    threshold
        Rows with a score at or above it raise an alert.
    capacity
        Reviews per step, constant or by hour of day.
    probability
        Calibrated probability of fraud of each row, for the
        ``expected_loss`` and ``loss_rate`` orders; both are left out when
        ``None``.
    durations
        Review time of each row in standard reviews, used by every order.
        ``None`` gives equal review times and leaves ``loss_rate`` out,
        since it then equals ``expected_loss``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``order``, with the columns of :data:`ORDER_METRICS`.
        ``mean_fraud_delay`` covers every alerted fraud, with the delay of
        unreviewed ones censored at the last step, so that the orders are
        compared on the same frauds. ``exposure_vs_arrival`` is
        ``fraud_amount_steps`` divided by its value under ``arrival`` (NaN if
        that is zero), and ``expected_amount_steps`` is the sum of
        probability, amount, and delay (NaN without ``probability``).
    """
    scores = np.asarray(y_score, dtype=float)
    weight = None if probability is None else expected_loss(probability, amount)
    priorities = {ARRIVAL: None, SCORE: scores}
    if weight is not None:
        priorities[EXPECTED_LOSS] = weight
        if durations is not None:
            priorities[LOSS_RATE] = weight / np.asarray(durations, dtype=float)
    rows = {
        name: summarize_order(
            simulate_queue(
                y_true,
                scores,
                steps,
                amount,
                threshold,
                capacity,
                durations,
                priority=priority,
            ),
            weight,
        )
        for name, priority in priorities.items()
    }
    table = add_relative_exposure(pd.DataFrame.from_dict(rows, orient="index"))
    return table[list(ORDER_METRICS)]


def add_relative_exposure(table: pd.DataFrame) -> pd.DataFrame:
    """Append ``exposure_vs_arrival`` to a table with one row per review order."""
    reference = table.loc[ARRIVAL, "fraud_amount_steps"]
    ratio = table["fraud_amount_steps"] / reference if reference > 0 else np.nan
    return table.assign(exposure_vs_arrival=ratio).rename_axis("order")


def summarize_order(result: QueueResult, weight: np.ndarray | None) -> dict[str, float]:
    """Queue summary with delays and expected exposure over all alerted frauds.

    Parameters
    ----------
    result
        Output of :func:`~fraud_detection.evaluation.review_queue.simulate_queue`.
    weight
        Expected loss of each row of the fold, or ``None``.

    Returns
    -------
    dict
        The columns of :data:`ORDER_METRICS` except ``exposure_vs_arrival``.
    """
    alerts = result.alerts
    summary = summarize_queue(result)
    frauds = alerts[alerts["fraud"]]
    row = {name: summary[name] for name in _QUEUE_METRICS}
    row["mean_fraud_delay"] = float(frauds["delay"].mean())
    row["unreviewed_frauds"] = float(frauds["review_step"].isna().sum())
    row["expected_amount_steps"] = (
        float("nan")
        if weight is None
        else float((weight[alerts["row"]] * alerts["delay"]).sum())
    )
    return row


__all__ = [
    "ARRIVAL",
    "EXPECTED_LOSS",
    "LOSS_RATE",
    "ORDER_METRICS",
    "SCORE",
    "add_relative_exposure",
    "compare_review_orders",
    "expected_loss",
    "summarize_order",
]

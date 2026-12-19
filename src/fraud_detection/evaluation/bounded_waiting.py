r"""Expected-loss review order with a bound on the time an alert waits.

Working the alerts by expected loss lowers the exposure of the frauds, but an
alert of low expected loss can wait for as long as heavier ones keep arriving
(see :mod:`fraud_detection.evaluation.review_order`). With a maximum wait
:math:`g`, an alert whose review has not started by the end of step
:math:`a_i + g` is overdue, and overdue alerts are reviewed before all others in
order of arrival. The rule moves between two known orders:

- :math:`g = \infty` is the expected-loss order;
- :math:`g = 0` works the alerts left over from earlier steps first in, first
  out, and orders only the new alerts of a step by expected loss.

Equal review times and a constant capacity :math:`B` give a bound on the delay.
Let :math:`Q` be the backlog at the end of step :math:`a_i`, which does not
depend on the order. From step :math:`a_i + g + 1` on, only alerts that arrived
no later than :math:`i` go before it, and at most :math:`Q` of them are left,
so :math:`d_i \le g + \lceil Q / B \rceil`. The last term is the first-in,
first-out delay of the last alert of step :math:`a_i`, hence

.. math::

    \max_i d_i(g) \le g + \max_i d_i(\mathrm{FIFO}) .

With unequal review times or an hour-of-day capacity profile the bound is not
exact, and the maximum delay has to be read from the simulation. A finite
:math:`g` gives up part of the reduction in exposure in return, so the exposure
and the maximum delay are reported together for each :math:`g`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.review_order import (
    ARRIVAL,
    EXPECTED_LOSS,
    ORDER_METRICS,
    add_relative_exposure,
    expected_loss,
    summarize_order,
)
from fraud_detection.evaluation.review_queue import simulate_queue


def compare_waiting_bounds(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    amount: ArrayLike,
    threshold: float,
    capacity: int | ArrayLike,
    probability: ArrayLike,
    max_waits: Sequence[int],
    durations: ArrayLike | None = None,
) -> pd.DataFrame:
    """Review queue by expected loss under several maximum waits.

    Parameters
    ----------
    y_true, y_score, steps, amount
        Labels, scores, integer steps, and amounts of the evaluated fold.
    threshold
        Rows with a score at or above it raise an alert.
    capacity
        Reviews per step, constant or by hour of day.
    probability
        Calibrated probability of fraud of each row.
    max_waits
        Non-negative maximum waits in steps. Duplicates are dropped.
    durations
        Review time of each row in standard reviews; equal when ``None``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``order``: ``arrival``, ``max_wait_<g>`` by increasing
        ``g``, and ``expected_loss`` (no bound), with the columns of
        :data:`~fraud_detection.evaluation.review_order.ORDER_METRICS`.
    """
    if not len(max_waits):
        raise ValueError("At least one maximum wait is needed.")
    weight = expected_loss(probability, amount)
    rules: dict[str, tuple[np.ndarray | None, int | None]] = {ARRIVAL: (None, None)}
    rules.update({f"max_wait_{g}": (weight, g) for g in sorted(set(max_waits))})
    rules[EXPECTED_LOSS] = (weight, None)
    rows = {
        name: summarize_order(
            simulate_queue(
                y_true,
                y_score,
                steps,
                amount,
                threshold,
                capacity,
                durations,
                priority=priority,
                max_wait=max_wait,
            ),
            weight,
        )
        for name, (priority, max_wait) in rules.items()
    }
    table = add_relative_exposure(pd.DataFrame.from_dict(rows, orient="index"))
    return table[list(ORDER_METRICS)]


__all__ = ["compare_waiting_bounds"]

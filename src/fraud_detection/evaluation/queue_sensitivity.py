r"""Sensitivity of the queue-aware threshold to its two assumed inputs.

The threshold of :mod:`fraud_detection.evaluation.queue_threshold` depends on
the cost of delay :math:`\lambda` and on the review budget :math:`B`. Neither is
a property of the data, so the choice is repeated over a grid of both. With
:math:`t_{\lambda, B}` the minimiser of

.. math::

    J(t; \lambda, B) = C(t) + \lambda \, E(t; B)

on the validation fold, three properties hold there by construction.

1. *The threshold does not decrease with* :math:`\lambda`. For
   :math:`\lambda_1 < \lambda_2`, adding the two optimality conditions gives
   :math:`E(t_{\lambda_2}) \le E(t_{\lambda_1})` and then
   :math:`C(t_{\lambda_2}) \ge C(t_{\lambda_1})`. The exposure does not increase
   with the threshold, and ties go to the highest one, so
   :math:`t_{\lambda_2} \ge t_{\lambda_1}`. The validation recall can only fall.
2. *The minimum cost does not decrease with* :math:`\lambda`, since
   :math:`E \ge 0`.
3. *The minimum cost does not increase with* :math:`B`. A larger budget reviews no
   alert later, so :math:`E(t; B)` does not increase at any :math:`t`. The
   threshold itself can move either way.

None of the three carries over to the test fold, where the thresholds are
fixed. A test cost that is lower than that of the cost-optimal threshold over
the whole grid is evidence that the gain does not hinge on the assumed
:math:`\lambda` and :math:`B`; a change of sign shows where it does.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pandas as pd

from fraud_detection.evaluation.queue_threshold import (
    ReviewCosts,
    ReviewFold,
    cost_optimal_threshold,
    queue_cost_report,
    select_queue_threshold,
)

_FOLD_METRICS: tuple[str, ...] = (
    "recall",
    "misclassification_cost",
    "delay_cost",
    "total_cost",
    "change_vs_unconstrained",
)
SENSITIVITY_COLUMNS: tuple[str, ...] = (
    "order",
    "capacity",
    "amount_step_cost",
    "threshold",
    *(f"validation_{name}" for name in _FOLD_METRICS),
    *(f"test_{name}" for name in _FOLD_METRICS),
)


def queue_threshold_sensitivity(
    validation: ReviewFold,
    test: ReviewFold,
    capacities: Sequence[int],
    delay_costs: Sequence[float],
    costs: ReviewCosts,
) -> pd.DataFrame:
    """Queue-aware threshold for every budget and cost of delay.

    Parameters
    ----------
    validation
        Fold on which each threshold is chosen.
    test
        Fold on which it is evaluated, with the same review orders.
    capacities
        Reviews per step, each constant over the fold.
    delay_costs
        Values of the cost per amount-step. Duplicates are dropped from both
        grids.
    costs
        Misclassification costs; its ``amount_step`` is replaced by each value
        of ``delay_costs``.

    Returns
    -------
    pandas.DataFrame
        One row per order, capacity, and cost of delay, in increasing order of
        the last two, with the columns of :data:`SENSITIVITY_COLUMNS`.
        ``change_vs_unconstrained`` is the total cost minus that of the
        cost-optimal threshold at the same capacity and cost of delay.
    """
    if not len(capacities) or not len(delay_costs):
        raise ValueError("Both grids need at least one value.")
    if set(validation.priorities) != set(test.priorities):
        raise ValueError("Both folds must define the same review orders.")
    folds = {"validation": validation, "test": test}
    unconstrained = cost_optimal_threshold(validation, costs)
    rows = []
    for order in validation.priorities:
        for capacity in sorted(set(capacities)):
            # The queue does not depend on the cost of delay
            summaries: dict[str, dict] = {name: {} for name in folds}
            for delay_cost in sorted(set(delay_costs)):
                priced = replace(costs, amount_step=delay_cost)
                chosen = select_queue_threshold(
                    validation, capacity, priced, order, summaries["validation"]
                ).threshold
                row = {
                    "order": order,
                    "capacity": capacity,
                    "amount_step_cost": delay_cost,
                    "threshold": chosen,
                }
                for name, fold in folds.items():
                    report, reference = (
                        queue_cost_report(
                            fold, t, capacity, priced, order, summaries[name]
                        )
                        for t in (chosen, unconstrained)
                    )
                    change = report["total_cost"] - reference["total_cost"]
                    report["change_vs_unconstrained"] = change
                    row.update({f"{name}_{m}": report[m] for m in _FOLD_METRICS})
                rows.append(row)
    return pd.DataFrame(rows, columns=list(SENSITIVITY_COLUMNS))


__all__ = ["SENSITIVITY_COLUMNS", "queue_threshold_sensitivity"]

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

The joint policy :math:`\pi = (t, v, g)` of
:mod:`fraud_detection.evaluation.joint_policy` depends on the same two inputs,
and :func:`joint_policy_sensitivity` repeats its choice for every cell of the
grid. In each cell the validation cost of the chosen policy is at most that of
the reference (the threshold :math:`t^\ast` worked first in, first out), since
the arrival order without a bound is a candidate and its threshold search is
exact over the scores of the frauds, and the minimum validation
cost does not decrease with :math:`\lambda` and does not increase with
:math:`B`, as above. The cell reports the test cost difference

.. math::

    \Delta_{\lambda, B} = J_{\mathrm{test}}(\pi_{\lambda, B}; \lambda, B)
        - J_{\mathrm{test}}(t^\ast, \mathrm{arrival}, \infty; \lambda, B),

where :math:`t^\ast` is the same in every cell, because it ignores the queue.
No interval is computed per cell; the interval at the configured setting is
part of the joint policy comparison.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from fraud_detection.evaluation.joint_policy import policy_candidates
from fraud_detection.evaluation.queue_threshold import (
    ReviewCosts,
    ReviewFold,
    cost_optimal_threshold,
    queue_cost_report,
    select_queue_threshold,
)
from fraud_detection.evaluation.review_order import ARRIVAL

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
JOINT_SENSITIVITY_COLUMNS: tuple[str, ...] = (
    "capacity",
    "amount_step_cost",
    "order",
    "max_wait",
    "threshold",
    "validation_total_cost",
    "reference_validation_total_cost",
    "test_recall",
    "test_total_cost",
    "reference_test_total_cost",
    "test_difference",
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
    _validate_grids(validation, test, capacities, delay_costs)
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


def _validate_grids(
    validation: ReviewFold,
    test: ReviewFold,
    capacities: Sequence[int],
    delay_costs: Sequence[float],
) -> None:
    if not len(capacities) or not len(delay_costs):
        raise ValueError("Both grids need at least one value.")
    if set(validation.priorities) != set(test.priorities):
        raise ValueError("Both folds must define the same review orders.")


def _cell_report(
    fold: ReviewFold,
    queues: dict[tuple[str, int | None], dict],
    policy: tuple[float, str, int | None],
    capacity: int,
    costs: ReviewCosts,
) -> dict[str, float]:
    threshold, order, max_wait = policy
    summaries = queues.setdefault((order, max_wait), {})
    return queue_cost_report(
        fold, threshold, capacity, costs, order, summaries, max_wait
    )


def joint_policy_sensitivity(
    validation: ReviewFold,
    test: ReviewFold,
    capacities: Sequence[int],
    delay_costs: Sequence[float],
    costs: ReviewCosts,
    max_waits: Sequence[int] = (),
) -> pd.DataFrame:
    """Joint choice of threshold, order, and maximum wait over the grid.

    Parameters
    ----------
    validation
        Fold on which each policy is chosen, with the order ``arrival``.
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
    max_waits
        Maximum waits to try, see
        :func:`~fraud_detection.evaluation.joint_policy.policy_candidates`.

    Returns
    -------
    pandas.DataFrame
        One row per capacity and cost of delay, in increasing order of both,
        with the columns of :data:`JOINT_SENSITIVITY_COLUMNS`. ``max_wait`` is
        ``None`` for no bound, and ``test_difference`` is the test cost of the
        chosen policy minus that of the reference in the same cell.
    """
    _validate_grids(validation, test, capacities, delay_costs)
    if validation.priorities.get(ARRIVAL, 0) is not None:
        raise ValueError(f"The order {ARRIVAL!r} must be the order of arrival.")
    reference = cost_optimal_threshold(validation, costs)
    rows = []
    for capacity in sorted(set(capacities)):
        # Queues depend on the capacity but not on the cost of delay
        queues: dict[str, dict] = {"validation": {}, "test": {}}
        for delay_cost in sorted(set(delay_costs)):
            priced = replace(costs, amount_step=delay_cost)
            candidates = policy_candidates(
                validation, capacity, priced, max_waits, queues["validation"]
            )
            best = candidates.iloc[int(np.argmin(candidates["total_cost"]))]
            wait = best["max_wait"]
            policy = (best["threshold"], best["order"], wait)
            chosen = _cell_report(test, queues["test"], policy, capacity, priced)
            baseline = {
                name: _cell_report(
                    fold, queues[name], (reference, ARRIVAL, None), capacity, priced
                )["total_cost"]
                for name, fold in (("validation", validation), ("test", test))
            }
            rows.append(
                {
                    "capacity": capacity,
                    "amount_step_cost": delay_cost,
                    "order": best["order"],
                    "max_wait": wait,
                    "threshold": float(best["threshold"]),
                    "validation_total_cost": float(best["total_cost"]),
                    "reference_validation_total_cost": baseline["validation"],
                    "test_recall": chosen["recall"],
                    "test_total_cost": chosen["total_cost"],
                    "reference_test_total_cost": baseline["test"],
                    "test_difference": chosen["total_cost"] - baseline["test"],
                }
            )
    table = pd.DataFrame(rows, columns=list(JOINT_SENSITIVITY_COLUMNS))
    # An integer column would turn the absent bound into NaN
    table["max_wait"] = pd.Series([row["max_wait"] for row in rows], dtype="object")
    return table


__all__ = [
    "JOINT_SENSITIVITY_COLUMNS",
    "SENSITIVITY_COLUMNS",
    "joint_policy_sensitivity",
    "queue_threshold_sensitivity",
]

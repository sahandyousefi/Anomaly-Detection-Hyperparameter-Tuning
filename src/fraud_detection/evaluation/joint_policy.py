r"""Review policy chosen jointly: threshold, review order, and maximum wait.

The order of the review queue and the threshold are not separate choices. An
order that confirms large frauds early lowers the exposure at every threshold,
so it makes a lower threshold affordable. A policy here is a triple
:math:`\pi = (t, v, g)` of threshold, review order, and maximum wait in steps
(:math:`g = \infty` for no bound), and the chosen one minimises

.. math::

    J(\pi) = c_{FN} \, FN(t) + c_{FP} \, FP(t) + \lambda \, E(t, v, g)

on the validation fold. For each :math:`(v, g)` the threshold is found by the
exact search of :mod:`fraud_detection.evaluation.queue_threshold`, so the
minimum is exact over all thresholds and the listed orders and waits. Ties go
to the first pair in the order listed, which puts arrival order first and no
bound before a bound.

If the priority is the expected loss under correct probabilities and reviews
take equal time, the unbounded order has the lowest *expected* exposure at any
threshold (see :mod:`fraud_detection.evaluation.review_order`). A finite
:math:`g` can then only win through the realised labels of the validation fold
or through miscalibration. A maximum wait is usually set for reasons outside
:math:`J`, such as a service commitment, and the cost of the best policy under
each :math:`g` is reported so that its price can be read off.

The chosen policy is compared on the test fold with the reference that chooses
each part alone: the cost-optimal threshold :math:`t^\ast`, worked first in,
first out. With :math:`\kappa_\tau(\pi)` the cost of the transactions that
arrive in step :math:`\tau`,

.. math::

    \kappa_\tau(\pi) = \sum_{i:\ \tau_i = \tau} \big[
        c_{FN} \, \mathbb{1}[y_i = 1, s_i < t]
        + c_{FP} \, \mathbb{1}[y_i = 0, s_i \ge t]
        + \lambda \, y_i \, \mathrm{amount}_i \, d_i \, \mathbb{1}[s_i \ge t]
    \big],

the total is :math:`J = \sum_\tau \kappa_\tau`, and the difference of two policies
is the sum of :math:`D_\tau = \kappa_\tau(\pi) - \kappa_\tau(\pi_0)`. A backlog
carries over between steps and the alert volume follows the hour of the day, so
the :math:`D_\tau` are dependent. They are resampled in blocks of 24 consecutive
steps (:func:`fraud_detection.evaluation.uncertainty.circular_block_total`).
The delays are those of the observed queue, not of a queue simulated again on
each resample, and both policies stay fixed. The interval therefore leaves out
the variation of the choice on validation. The test period of PaySim has few
days, so the interval rests on few independent blocks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.queue_threshold import (
    QUEUE_COST_METRICS,
    ReviewCosts,
    ReviewFold,
    cost_optimal_threshold,
    queue_cost_report,
    select_queue_threshold,
)
from fraud_detection.evaluation.review_order import ARRIVAL
from fraud_detection.evaluation.review_queue import simulate_queue
from fraud_detection.evaluation.uncertainty import circular_block_total
from fraud_detection.features.build import HOURS_PER_DAY

REFERENCE = "reference"
JOINT = "joint"


@dataclass(frozen=True)
class ReviewPolicy:
    """Threshold, review order, and maximum wait of a review queue.

    Attributes
    ----------
    threshold
        Rows with a score at or above it raise an alert.
    order
        Key of ``ReviewFold.priorities``.
    max_wait
        Steps after which a waiting alert goes first; ``None`` for no bound.
    """

    threshold: float
    order: str
    max_wait: int | None = None


def candidate_pairs(
    fold: ReviewFold, max_waits: Sequence[int] = ()
) -> list[tuple[str, int | None]]:
    """Review orders and maximum waits in the order of the tie-break."""
    pairs: list[tuple[str, int | None]] = []
    for order, priority in fold.priorities.items():
        waits = [] if priority is None else sorted(set(max_waits), reverse=True)
        pairs += [(order, max_wait) for max_wait in (None, *waits)]
    return pairs


def policy_candidates(
    validation: ReviewFold,
    capacity: int | ArrayLike,
    costs: ReviewCosts,
    max_waits: Sequence[int] = (),
    summaries: dict[tuple[str, int | None], dict] | None = None,
) -> pd.DataFrame:
    """Best threshold for every review order and maximum wait.

    Parameters
    ----------
    validation
        Fold on which the thresholds are chosen, with at least one fraud.
    capacity
        Reviews per step, constant or by hour of day.
    costs
        Unit costs.
    max_waits
        Non-negative maximum waits in steps. The absence of a bound is always
        a candidate, and a bound is not applied to the arrival order, on which
        it has no effect.
    summaries
        Queue summaries of ``validation`` by order and maximum wait, read and
        extended in place, so that calls that differ only in the unit costs
        share their queue simulations.

    Returns
    -------
    pandas.DataFrame
        One row per pair, with columns ``order``, ``max_wait`` (``None`` for no
        bound), ``threshold``, and ``total_cost`` on validation.
    """
    rows = []
    for order, max_wait in candidate_pairs(validation, max_waits):
        queues = (
            None if summaries is None else summaries.setdefault((order, max_wait), {})
        )
        chosen = select_queue_threshold(
            validation, capacity, costs, order, queues, max_wait
        )
        rows.append((order, max_wait, chosen.threshold, chosen.total_cost))
    table = pd.DataFrame(rows, columns=["order", "max_wait", "threshold", "total_cost"])
    # An integer column would turn the absent bound into NaN
    table["max_wait"] = pd.Series([row[1] for row in rows], dtype="object")
    return table


def step_costs(
    fold: ReviewFold,
    policy: ReviewPolicy,
    capacity: int | ArrayLike,
    costs: ReviewCosts,
) -> np.ndarray:
    r"""Cost :math:`\kappa_\tau` of the transactions that arrive in each step.

    Parameters
    ----------
    fold
        Rows to evaluate.
    policy
        Policy applied to them.
    capacity
        Reviews per step, constant or by hour of day.
    costs
        Unit costs.

    Returns
    -------
    numpy.ndarray
        One value per step from the first to the last step of the fold. The sum
        is the total cost of the policy.
    """
    alerts = simulate_queue(
        fold.y_true,
        fold.y_score,
        fold.steps,
        fold.amount,
        policy.threshold,
        capacity,
        priority=fold.priorities[policy.order],
        max_wait=policy.max_wait,
    ).alerts
    fraud = np.asarray(fold.y_true) == 1
    flagged = np.asarray(fold.y_score) >= policy.threshold
    cost = np.where(
        fraud,
        np.where(flagged, 0.0, costs.false_negative),
        np.where(flagged, costs.false_positive, 0.0),
    )
    waiting = (alerts["fraud"] * alerts["amount"] * alerts["delay"]).to_numpy()
    cost[alerts["row"].to_numpy()] += costs.amount_step * waiting
    return np.bincount(np.asarray(fold.steps) - np.min(fold.steps), weights=cost)


def compare_joint_policy(
    validation: ReviewFold,
    test: ReviewFold,
    capacity: int | ArrayLike,
    costs: ReviewCosts,
    max_waits: Sequence[int] = (),
    n_resamples: int = 1000,
    block_length: int = HOURS_PER_DAY,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, pd.DataFrame | dict[str, float]]:
    """Choose a policy on validation and compare it with the reference on test.

    Parameters
    ----------
    validation, test
        Folds with the same review orders, including ``arrival``.
    capacity
        Reviews per step, constant or by hour of day.
    costs
        Unit costs.
    max_waits
        Maximum waits to try, see :func:`policy_candidates`.
    n_resamples
        Bootstrap replicates of the test difference; zero gives no interval.
    block_length
        Consecutive steps per bootstrap block. There is also no interval when
        the test fold spans fewer than two blocks.
    confidence
        Coverage of the interval, in (0, 1).
    seed
        Seed of the resampling generator.

    Returns
    -------
    dict
        ``candidates``, the output of :func:`policy_candidates` with the test
        cost of each pair; ``policies``, one row per policy (``reference`` and
        ``joint``) and fold with
        :data:`~fraud_detection.evaluation.queue_threshold.QUEUE_COST_METRICS`;
        and ``test_difference``, the total test cost of the joint policy minus
        that of the reference as a
        :class:`~fraud_detection.evaluation.uncertainty.BootstrapInterval`.
    """
    if set(validation.priorities) != set(test.priorities):
        raise ValueError("Both folds must define the same review orders.")
    if validation.priorities.get(ARRIVAL, 0) is not None:
        raise ValueError(f"The order {ARRIVAL!r} must be the order of arrival.")
    candidates = policy_candidates(validation, capacity, costs, max_waits)
    all_policies = [
        ReviewPolicy(row.threshold, row.order, row.max_wait)
        for row in candidates.itertuples()
    ]
    candidates = candidates.rename(columns={"total_cost": "validation_total_cost"})
    candidates["test_total_cost"] = [
        float(step_costs(test, policy, capacity, costs).sum())
        for policy in all_policies
    ]
    policies = {
        REFERENCE: ReviewPolicy(cost_optimal_threshold(validation, costs), ARRIVAL),
        JOINT: all_policies[int(np.argmin(candidates["validation_total_cost"]))],
    }
    rows = [
        {
            "policy": name,
            "fold": fold_name,
            "order": policy.order,
            "max_wait": policy.max_wait,
            **queue_cost_report(
                fold,
                policy.threshold,
                capacity,
                costs,
                policy.order,
                max_wait=policy.max_wait,
            ),
        }
        for name, policy in policies.items()
        for fold_name, fold in (("validation", validation), ("test", test))
    ]
    table = pd.DataFrame(rows)
    table["max_wait"] = pd.Series([row["max_wait"] for row in rows], dtype="object")
    difference = step_costs(test, policies[JOINT], capacity, costs) - step_costs(
        test, policies[REFERENCE], capacity, costs
    )
    interval = circular_block_total(
        difference, block_length, n_resamples, confidence, seed
    )
    columns = ["policy", "fold", "order", "max_wait", *QUEUE_COST_METRICS]
    return {
        "candidates": candidates,
        "policies": table[columns],
        "test_difference": asdict(interval),
    }


__all__ = [
    "JOINT",
    "REFERENCE",
    "ReviewPolicy",
    "candidate_pairs",
    "compare_joint_policy",
    "policy_candidates",
    "step_costs",
]

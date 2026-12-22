r"""Sampling variation of the joint review policy, including its choice.

The interval of :func:`fraud_detection.evaluation.joint_policy.compare_joint_policy`
holds both policies fixed and resamples the test steps only. The joint policy
:math:`\pi = (t, v, g)` and the reference threshold :math:`t^\ast` are
themselves estimates from a validation fold with few frauds, and a choice over
orders and waits can move between resamples more than a threshold alone.

Here both choices are repeated on block bootstrap resamples of the validation
fold. The queue carries a backlog from one step to the next, so the rows cannot
be reweighted as in :mod:`fraud_detection.evaluation.threshold_uncertainty`;
each replicate is a new timeline. The validation steps are cut into
consecutive blocks of :math:`L` steps from the first step of the fold, the
blocks are drawn with replacement, and the :math:`k`-th drawn block takes the
place of the :math:`k`-th block of the fold. A row keeps its offset within its
block, so with :math:`L` a multiple of 24 it keeps its hour of the day, which
an hour-of-day capacity needs. The queue of a replicate runs across the joins
of the blocks, where the backlog at the end of one block meets the arrivals of
another; this is a source of error that grows as :math:`L` shrinks relative to
the time a backlog takes to clear.

On replicate :math:`r` the policy :math:`\pi_r` and the threshold
:math:`t^\ast_r` are chosen as on the full fold, and the test difference is

.. math::

    \Delta_r = \sum_\tau \big[\kappa_\tau(\pi_r) - \kappa_\tau(t^\ast_r)\big],

with :math:`\kappa_\tau` the step costs of
:func:`~fraud_detection.evaluation.joint_policy.step_costs`. Two sources of
variation are reported, as in the threshold uncertainty:

``validation``
    :math:`\Delta_r` on the observed test fold, the variation of the choice
    alone;
``both``
    the step differences of :math:`\pi_r` and :math:`t^\ast_r` summed over an
    independent resample of blocks of the test fold, which adds the sampling
    of the test period. As for the fixed policies, there is no such interval
    when the test fold spans fewer than two blocks.

The estimate of both intervals is the observed difference of the comparison on
the full folds. The model is held fixed. The bootstrap of an argmin over a
step function is not consistent in general (see
:mod:`fraud_detection.evaluation.threshold_uncertainty`), so the intervals
describe how far the choice and its test cost move between resamples and are
not confidence intervals of known coverage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.joint_policy import (
    ReviewPolicy,
    policy_candidates,
    step_costs,
)
from fraud_detection.evaluation.queue_threshold import (
    ReviewCosts,
    ReviewFold,
    cost_optimal_threshold,
)
from fraud_detection.evaluation.review_order import ARRIVAL
from fraud_detection.evaluation.uncertainty import _interval, resample_multiplicities
from fraud_detection.features.build import HOURS_PER_DAY

CHOICE_SOURCES: tuple[str, ...] = ("validation", "both")


def _step_blocks(steps: np.ndarray, block_length: int) -> np.ndarray:
    return (steps - steps.min()) // block_length


def resample_review_fold(
    fold: ReviewFold,
    blocks: ArrayLike,
    block_length: int = HOURS_PER_DAY,
) -> ReviewFold:
    """Fold with its blocks of steps replaced by the drawn blocks.

    Parameters
    ----------
    fold
        Rows to resample.
    blocks
        Index of the source block for each block position, one entry per
        block of ``fold``; block :math:`k` covers the steps
        ``[first + k L, first + (k + 1) L)``.
    block_length
        Steps per block, :math:`L`.

    Returns
    -------
    ReviewFold
        The rows of each drawn block, in order of position, with their steps
        moved to that position and their offset within the block kept.
    """
    steps = np.asarray(fold.steps)
    source = _step_blocks(steps, block_length)
    drawn = np.asarray(blocks, dtype="int64")
    if len(drawn) != source.max() + 1:
        raise ValueError("Provide one source block per block of the fold.")
    if drawn.min() < 0 or drawn.max() > source.max():
        raise ValueError("Source blocks must be blocks of the fold.")
    order = np.argsort(source, kind="stable")
    bounds = np.searchsorted(source[order], np.arange(len(drawn) + 1))
    rows = np.concatenate([order[bounds[b] : bounds[b + 1]] for b in drawn])
    position = np.repeat(np.arange(len(drawn)), np.diff(bounds)[drawn])
    shift = (position - source[rows]) * block_length
    return ReviewFold(
        y_true=np.asarray(fold.y_true)[rows],
        y_score=np.asarray(fold.y_score)[rows],
        steps=steps[rows] + shift,
        amount=np.asarray(fold.amount)[rows],
        priorities={
            name: None if priority is None else np.asarray(priority)[rows]
            for name, priority in fold.priorities.items()
        },
    )


def choose_policies(
    validation: ReviewFold,
    capacity: int | ArrayLike,
    costs: ReviewCosts,
    max_waits: Sequence[int] = (),
) -> tuple[ReviewPolicy, ReviewPolicy] | None:
    """Joint policy and reference chosen on one fold.

    Returns ``None`` when the fold holds no fraud, where no threshold is
    defined.
    """
    if not (np.asarray(validation.y_true) == 1).any():
        return None
    candidates = policy_candidates(validation, capacity, costs, max_waits)
    best = candidates.iloc[int(np.argmin(candidates["total_cost"]))]
    joint = ReviewPolicy(float(best["threshold"]), best["order"], best["max_wait"])
    reference = ReviewPolicy(cost_optimal_threshold(validation, costs), ARRIVAL)
    return joint, reference


def _block_sums(values: np.ndarray, block_length: int) -> np.ndarray:
    blocks = np.arange(len(values)) // block_length
    return np.bincount(blocks, weights=values)


def joint_choice_uncertainty(
    validation: ReviewFold,
    test: ReviewFold,
    capacity: int | ArrayLike,
    costs: ReviewCosts,
    max_waits: Sequence[int] = (),
    n_resamples: int = 200,
    block_length: int = HOURS_PER_DAY,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, pd.DataFrame | dict]:
    """Repeat the joint policy choice on resamples of the validation fold.

    Parameters
    ----------
    validation, test
        Folds with the same review orders, including ``arrival``.
    capacity
        Reviews per step, constant or by hour of day.
    costs
        Unit costs.
    max_waits
        Maximum waits to try, see
        :func:`~fraud_detection.evaluation.joint_policy.policy_candidates`.
    n_resamples
        Bootstrap replicates, at least 1.
    block_length
        Steps per block, :math:`L`, for both folds.
    confidence
        Coverage of the percentile intervals, in (0, 1).
    seed
        Seed of the resampling generator.

    Returns
    -------
    dict
        ``replicates``, one row per replicate with a fraud in the resampled
        validation fold: ``order``, ``max_wait``, ``threshold``,
        ``reference_threshold``, ``test_total_cost``,
        ``reference_test_total_cost``, and the differences ``validation`` and
        ``both``; ``choices``, the share of replicates that choose each order
        and maximum wait, with ``observed`` marking the choice on the full
        fold; and ``test_difference``, the interval of each source in
        :data:`CHOICE_SOURCES`.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1.")
    if block_length < 1:
        raise ValueError("block_length must be positive.")
    if set(validation.priorities) != set(test.priorities):
        raise ValueError("Both folds must define the same review orders.")
    observed = choose_policies(validation, capacity, costs, max_waits)
    if observed is None:
        raise ValueError("The validation fold needs at least one fraud.")
    rng = np.random.default_rng(seed)
    n_blocks = int(_step_blocks(np.asarray(validation.steps), block_length).max()) + 1
    test_span = len(step_costs(test, observed[1], capacity, costs))
    test_blocks = -(-test_span // block_length)
    # Same rule as the fixed-policy interval: at least two full blocks
    resample_test = test_span >= 2 * block_length
    test_weights = (
        resample_multiplicities(test_blocks, n_resamples, rng)
        if resample_test
        else np.ones((n_resamples, test_blocks))
    )
    cache: dict[ReviewPolicy, np.ndarray] = {}

    def test_steps(policy: ReviewPolicy) -> np.ndarray:
        if policy not in cache:
            cache[policy] = step_costs(test, policy, capacity, costs)
        return cache[policy]

    rows = []
    for r in range(n_resamples):
        drawn = rng.integers(n_blocks, size=n_blocks)
        resampled = resample_review_fold(validation, drawn, block_length)
        chosen = choose_policies(resampled, capacity, costs, max_waits)
        if chosen is None:
            continue
        joint, reference = (test_steps(policy) for policy in chosen)
        difference = _block_sums(joint - reference, block_length)
        rows.append(
            {
                "order": chosen[0].order,
                "max_wait": chosen[0].max_wait,
                "threshold": chosen[0].threshold,
                "reference_threshold": chosen[1].threshold,
                "test_total_cost": float(joint.sum()),
                "reference_test_total_cost": float(reference.sum()),
                "validation": float(difference.sum()),
                "both": float(test_weights[r] @ difference),
            }
        )
    replicates = pd.DataFrame(rows)
    estimate = float((test_steps(observed[0]) - test_steps(observed[1])).sum())
    intervals = {}
    for source in CHOICE_SOURCES:
        values = replicates[source].to_numpy() if len(replicates) else np.empty(0)
        if source == "both" and not resample_test:
            values = np.empty(0)
        intervals[source] = asdict(_interval(estimate, values, confidence))
    return {
        "replicates": replicates,
        "choices": _choice_shares(replicates, observed[0]),
        "test_difference": intervals,
    }


def _choice_shares(replicates: pd.DataFrame, observed: ReviewPolicy) -> pd.DataFrame:
    if not len(replicates):
        return pd.DataFrame(columns=["order", "max_wait", "share", "observed"])
    labels = list(zip(replicates["order"], replicates["max_wait"], strict=True))
    counts = pd.Series(labels).value_counts(sort=False)
    table = pd.DataFrame(
        {
            "order": [label[0] for label in counts.index],
            "max_wait": pd.Series([label[1] for label in counts.index], dtype="object"),
            "share": counts.to_numpy() / len(replicates),
        }
    )
    table["observed"] = [
        (order, wait) == (observed.order, observed.max_wait)
        for order, wait in zip(table["order"], table["max_wait"], strict=True)
    ]
    return table.sort_values("share", ascending=False, kind="stable").reset_index(
        drop=True
    )


__all__ = [
    "CHOICE_SOURCES",
    "choose_policies",
    "joint_choice_uncertainty",
    "resample_review_fold",
]

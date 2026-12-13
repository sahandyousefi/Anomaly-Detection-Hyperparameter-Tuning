r"""Review capacity that varies with the hour of the day.

The capacity policy and the review queue assume the same budget :math:`B` in
every hourly step. Review teams work in shifts, and PaySim traffic, like real
payment traffic, has a daily cycle, so a flat budget leaves reviewers idle at
night and the queue long during the day. A capacity profile assigns
:math:`B_h` reviews to hour :math:`h \in \{0, \dots, 23\}`, with
:math:`h(\tau) = (\tau - 1) \bmod 24` for step :math:`\tau` as in the
``hour_of_day`` feature, under the same daily budget,

.. math::

    \sum_{h=0}^{23} B_h = 24 B .

The :math:`B_h` are proportional to non-negative weights :math:`w_h` and
rounded by the largest remainder, so the daily total is exact. Two sources of
weights are provided: the share of validation alerts raised in each hour
(``alert_matched``), which staffs the team where the threshold rule produced
alerts in the validation period, and fixed shift weights supplied by the
operator.

A profile is evaluated in the two settings of the flat budget. In the capped
rule, the alerts of step :math:`\tau` are the :math:`B_{h(\tau)}` highest
scores at or above the validation threshold, and the others are dropped. In
the review queue, every alert at or above the threshold is kept and reviewed
first in, first out with :math:`B_{h(\tau)}` reviews in step :math:`\tau`.
The comparison with the flat profile keeps the threshold and the daily budget
fixed, so differences come from the timing of capacity only.

Matching capacity to validation alerts assumes that the daily cycle of alerts
is stable between validation and test. Reviews are assumed to take equal time.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.capacity import step_ranks
from fraud_detection.evaluation.metrics import cost_report
from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue
from fraud_detection.features.build import HOURS_PER_DAY

PROFILE_COLUMNS: tuple[str, ...] = (
    "profile",
    "daily_budget",
    "min_hourly_capacity",
    "max_hourly_capacity",
    "flagged",
    "precision",
    "recall",
    "normalized_cost",
    "queue_alerts",
    "mean_backlog",
    "max_backlog",
    "mean_delay",
    "p90_delay",
    "unreviewed",
    "fraud_amount_steps",
)


def step_hours(steps: ArrayLike) -> np.ndarray:
    """Hour of day of each step, ``(step - 1) mod 24``.

    Parameters
    ----------
    steps
        Integer time steps.

    Returns
    -------
    numpy.ndarray
        Hours in ``0..23``.
    """
    return (np.asarray(steps, dtype=np.int64) - 1) % HOURS_PER_DAY


def allocate_profile(daily_budget: int, weights: ArrayLike) -> np.ndarray:
    """Split a daily review budget over the hours in proportion to weights.

    Parameters
    ----------
    daily_budget
        Reviews per day, a positive integer.
    weights
        24 non-negative weights, not all zero.

    Returns
    -------
    numpy.ndarray
        24 integer capacities summing to ``daily_budget``, rounded by the
        largest remainder with ties broken by hour.
    """
    if (
        isinstance(daily_budget, bool)
        or int(daily_budget) != daily_budget
        or daily_budget < 1
    ):
        raise ValueError("daily_budget must be a positive integer.")
    w = np.asarray(weights, dtype="float64")
    if w.shape != (HOURS_PER_DAY,) or (w < 0).any() or not w.sum() > 0:
        raise ValueError("weights must be 24 non-negative values, not all zero.")
    target = daily_budget * w / w.sum()
    profile = np.floor(target).astype(np.int64)
    remainder = target - profile
    shortfall = int(daily_budget - profile.sum())
    # Stable sort keeps the earlier hour first among equal remainders
    profile[np.argsort(-remainder, kind="stable")[:shortfall]] += 1
    return profile


def alert_matched_weights(steps: ArrayLike, flagged: ArrayLike) -> np.ndarray:
    """Number of alerts raised in each hour of day.

    Parameters
    ----------
    steps
        Time step of each row, typically of the validation fold.
    flagged
        Alert decisions of the threshold rule.

    Returns
    -------
    numpy.ndarray
        24 alert counts, usable as weights in :func:`allocate_profile`.
    """
    alerts = np.asarray(flagged).astype(bool)
    hours = step_hours(steps)
    if hours.shape != alerts.shape:
        raise ValueError("steps and flagged must have equal length.")
    if not alerts.any():
        raise ValueError("No alerts to match the capacity to.")
    return np.bincount(hours[alerts], minlength=HOURS_PER_DAY).astype("float64")


def profile_flags(
    y_score: ArrayLike,
    steps: ArrayLike,
    capacity: ArrayLike,
    min_score: float = -np.inf,
) -> np.ndarray:
    """Flag the highest scores of each step up to that hour's capacity.

    Parameters
    ----------
    y_score
        Scores, higher meaning more likely fraud.
    steps
        Integer time step of each row.
    capacity
        24 integer capacities indexed by hour of day.
    min_score
        Score floor; rows below it are never flagged.

    Returns
    -------
    numpy.ndarray
        Boolean decisions, ``True`` meaning flagged.
    """
    cap = np.asarray(capacity)
    if cap.shape != (HOURS_PER_DAY,) or (cap < 0).any():
        raise ValueError("capacity must hold 24 non-negative values.")
    s = np.asarray(y_score, dtype="float64")
    return (step_ranks(s, steps) < cap[step_hours(steps)]) & (s >= min_score)


def compare_profiles(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    amount: ArrayLike,
    threshold: float,
    budget: int,
    weights: Mapping[str, ArrayLike],
    config: EvaluationConfig,
) -> pd.DataFrame:
    """Capped rule and review queue under a flat budget and under profiles.

    Parameters
    ----------
    y_true, y_score, steps, amount
        Labels, scores, integer steps, and amounts of the evaluated fold.
    threshold
        Validation threshold; rows below it raise no alert.
    budget
        Reviews per step of the flat profile; every profile gets
        ``24 * budget`` reviews per day.
    weights
        Hourly weights of each profile to compare, by name. The flat profile
        is always included first, under the name ``flat``.
    config
        Source of the misclassification costs.

    Returns
    -------
    pandas.DataFrame
        One row per profile with the columns in :data:`PROFILE_COLUMNS`:
        decision metrics of the capped rule, and backlog, delay, unreviewed
        alerts, and fraud exposure of the review queue.
    """
    if "flat" in weights:
        raise ValueError("The name 'flat' is reserved for the constant budget.")
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype="float64")
    daily = HOURS_PER_DAY * int(budget)
    profiles = {"flat": np.full(HOURS_PER_DAY, int(budget), dtype=np.int64)}
    profiles |= {name: allocate_profile(daily, w) for name, w in weights.items()}
    rows = []
    for name, capacity in profiles.items():
        flags = profile_flags(s, steps, capacity, min_score=threshold)
        decisions = cost_report(y, flags, config)
        queue = summarize_queue(
            simulate_queue(y, s, steps, amount, threshold, capacity)
        )
        rows.append(
            {
                "profile": name,
                "daily_budget": float(daily),
                "min_hourly_capacity": float(capacity.min()),
                "max_hourly_capacity": float(capacity.max()),
                "flagged": float(flags.sum()),
                "precision": decisions["precision"],
                "recall": decisions["recall"],
                "normalized_cost": decisions["normalized_cost"],
                "queue_alerts": queue["alerts"],
                "mean_backlog": queue["mean_backlog"],
                "max_backlog": queue["max_backlog"],
                "mean_delay": queue["mean_delay"],
                "p90_delay": queue["p90_delay"],
                "unreviewed": queue["unreviewed"],
                "fraud_amount_steps": queue["fraud_amount_steps"],
            }
        )
    return pd.DataFrame(rows, columns=list(PROFILE_COLUMNS))


__all__ = [
    "PROFILE_COLUMNS",
    "alert_matched_weights",
    "allocate_profile",
    "compare_profiles",
    "profile_flags",
    "step_hours",
]

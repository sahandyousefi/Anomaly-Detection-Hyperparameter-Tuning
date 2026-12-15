r"""Test metrics on transactions to accounts that training never saw.

The folds are split by time, so an account can appear on both sides of a
boundary. A detector that recognises a receiving account it was fitted on
gets credit for a theft that a new mule would not give it. The aggregate test
metrics mix both cases, and the training-overlap segments
(:mod:`fraud_detection.evaluation.segments`) show the mix without testing
whether the gap exceeds sampling variation.

A test row is *new* when its destination appears nowhere in the training
fold, as originator or destination, and *seen* otherwise. Rows of the two
groups are evaluated separately at the validation threshold. A fraud event is
new when the receiving account of its first transfer is new; the destination
of the cash-out, which is a third account, does not matter. An event without
a transfer in the fold is classified by its first row.

With :math:`\mathrm{recall}_{new}` and :math:`\mathrm{recall}_{seen}` the
recall in the two groups, the difference

.. math::

    \Delta = \mathrm{recall}_{new} - \mathrm{recall}_{seen}

is given a percentile interval from a block bootstrap over the steps of the
test fold (:mod:`fraud_detection.evaluation.uncertainty`). Each replicate
applies the same block multiplicities to both groups, which keeps the
dependence between new and seen rows of the same hour. Replicates in which a
group holds no fraud are dropped and the number of valid ones is reported.

The groups differ in more than exposure to training: seen destinations tend
to be busier accounts with a longer history, so :math:`\Delta` describes the
performance to expect on new accounts and is not the causal effect of having
been in the training fold. The validation fold, which sets the threshold and
feeds the point-in-time features of the test rows, may contain accounts that
count as new here.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.events import NO_EVENT, TRANSFER, fraud_events
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.segments import training_overlap
from fraud_detection.evaluation.uncertainty import (
    BootstrapInterval,
    _interval,
    resample_multiplicities,
)

GROUPS: tuple[str, ...] = ("new", "seen")


def new_destinations(table: pd.DataFrame, training: pd.DataFrame) -> np.ndarray:
    """Whether the destination of each row is absent from the training fold.

    Parameters
    ----------
    table
        Rows with ``nameOrig`` and ``nameDest``, such as the test fold.
    training
        Training fold with the same columns.

    Returns
    -------
    numpy.ndarray
        Boolean, True when the destination appears in no training row, as
        originator or destination.
    """
    overlap = training_overlap(table, training)
    return overlap.isin(["none", "orig_only"]).to_numpy()


def group_recall_difference(
    detected: ArrayLike,
    in_group: ArrayLike,
    steps: ArrayLike,
    fold_steps: ArrayLike,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapInterval:
    r"""Block bootstrap of the recall difference between two groups of positives.

    Parameters
    ----------
    detected
        Detection indicator of each positive (fraudulent row or event).
    in_group
        True for the positives of the first group, False for the second.
    steps
        Step of each positive.
    fold_steps
        Steps of the whole fold, whose distinct values are the blocks.
        Steps without positives count in the resampling.
    n_resamples
        Number of bootstrap replicates.
    confidence
        Coverage of the percentile interval, in (0, 1).
    seed
        Seed of the resampling generator.

    Returns
    -------
    BootstrapInterval
        Recall of the first group minus recall of the second. The estimate
        is NaN when a group is empty.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    hit = np.asarray(detected).astype("float64")
    first = np.asarray(in_group).astype(bool)
    step = np.asarray(steps)
    if not (hit.shape == first.shape == step.shape) or hit.ndim != 1:
        raise ValueError("Provide one detection, group, and step per positive.")
    blocks = np.unique(np.asarray(fold_steps))
    if not np.isin(step, blocks).all():
        raise ValueError("Every positive must fall in a step of the fold.")
    codes = np.searchsorted(blocks, step)

    def per_block(weights: np.ndarray) -> np.ndarray:
        return np.bincount(codes, weights=weights, minlength=len(blocks))

    # Columns: hits and positives of the first group, then of the second
    counts = np.column_stack(
        [
            per_block(hit * first),
            per_block(first.astype("float64")),
            per_block(hit * ~first),
            per_block((~first).astype("float64")),
        ]
    )
    multiplicities = resample_multiplicities(
        len(blocks), n_resamples, np.random.default_rng(seed)
    ).astype("float64")

    def difference(totals: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return totals[:, 0] / totals[:, 1] - totals[:, 2] / totals[:, 3]

    observed = float(difference(counts.sum(axis=0, keepdims=True))[0])
    return _interval(observed, difference(multiplicities @ counts), confidence)


def _event_table(
    test: pd.DataFrame,
    is_new: np.ndarray,
    flagged: np.ndarray,
    target: str,
    time_column: str,
) -> pd.DataFrame:
    """Detection, group, and step of every fraud event of the fold."""
    rows = pd.DataFrame(
        {
            "event": fraud_events(test, target, time_column).to_numpy(),
            "detected": flagged,
            "new": is_new,
            "step": test[time_column].to_numpy(),
            "not_transfer": test["type"].astype(str).to_numpy() != TRANSFER,
        }
    )
    rows = rows[rows["event"] != NO_EVENT]
    # The transfer names the receiving account, so it decides the group
    ordered = rows.sort_values(["event", "not_transfer"], kind="stable")
    grouped = ordered.groupby("event")
    return pd.DataFrame(
        {
            "detected": grouped["detected"].any(),
            "new": grouped["new"].first(),
            "step": grouped["step"].first(),
        }
    )


def _group_metrics(
    y: np.ndarray, scores: np.ndarray, flagged: np.ndarray, events: pd.DataFrame
) -> dict[str, float]:
    positives = int(y.sum())
    alerts = int(flagged.sum())
    hits = int((flagged & y).sum())
    both_classes = 0 < positives < len(y)
    return {
        "rows": len(y),
        "frauds": positives,
        "prevalence": positives / len(y) if len(y) else math.nan,
        "alerts": alerts,
        "recall": hits / positives if positives else math.nan,
        "precision": hits / alerts if alerts else math.nan,
        "pr_auc": pr_auc(y.astype("int8"), scores) if both_classes else math.nan,
        "events": len(events),
        "event_recall": float(events["detected"].mean()) if len(events) else math.nan,
    }


def _interval_dict(interval: BootstrapInterval) -> dict[str, float]:
    return {
        "estimate": interval.estimate,
        "lower": interval.lower,
        "upper": interval.upper,
        "n_valid": interval.n_valid,
    }


def new_account_report(
    test: pd.DataFrame,
    training: pd.DataFrame,
    scores: ArrayLike,
    decisions: ArrayLike,
    target: str = "isFraud",
    time_column: str = "step",
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Metrics on new and seen destinations, with recall-difference intervals.

    Parameters
    ----------
    test
        Test fold in PaySim layout.
    training
        Training fold with ``nameOrig`` and ``nameDest``.
    scores
        Score of each test row.
    decisions
        Binary decision of each test row at the validation threshold.
    target
        Binary label column.
    time_column
        Step column.
    n_resamples
        Number of bootstrap replicates; 0 omits the differences.
    confidence
        Coverage of the percentile intervals, in (0, 1).
    seed
        Seed of the resampling generator.

    Returns
    -------
    dict or None
        For each group of :data:`GROUPS`, ``rows``, ``frauds``,
        ``prevalence``, ``alerts``, ``recall``, ``precision``, ``pr_auc``,
        ``events``, and ``event_recall``. With ``n_resamples`` positive,
        also ``recall_difference`` and ``event_recall_difference`` (new
        minus seen), each with ``estimate``, ``lower``, ``upper``, and
        ``n_valid``. ``None`` when the fold holds no fraud.
    """
    y = test[target].to_numpy() == 1
    if not y.any():
        return None
    s = np.asarray(scores, dtype="float64")
    flagged = np.asarray(decisions).astype(bool)
    if not (len(s) == len(flagged) == len(test)):
        raise ValueError("Provide one score and one decision per test row.")
    is_new = new_destinations(test, training)
    events = _event_table(test, is_new, flagged, target, time_column)
    report: dict[str, Any] = {}
    for group, mask, in_group in (
        ("new", is_new, events["new"]),
        ("seen", ~is_new, ~events["new"]),
    ):
        report[group] = _group_metrics(
            y[mask], s[mask], flagged[mask], events[in_group]
        )
    if n_resamples == 0:
        return report
    steps = test[time_column].to_numpy()
    settings = (n_resamples, confidence, seed)
    rows = group_recall_difference(flagged[y], is_new[y], steps[y], steps, *settings)
    by_event = group_recall_difference(
        events["detected"], events["new"], events["step"], steps, *settings
    )
    report["recall_difference"] = _interval_dict(rows)
    report["event_recall_difference"] = _interval_dict(by_event)
    return report


__all__ = [
    "GROUPS",
    "group_recall_difference",
    "new_account_report",
    "new_destinations",
]

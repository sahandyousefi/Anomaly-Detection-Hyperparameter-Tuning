r"""Stress tests of a fitted detector against simple evasion strategies.

A fraudster who observes which transactions are blocked can change the
transactions while keeping the theft. The stress tests below edit the
fraudulent rows of the raw test log, rebuild every point-in-time feature on
the edited log, and score the test fold with the model and threshold fitted
on the unedited training and validation folds. The model is not refitted, so
the result measures how far the current detector degrades before any label of
the new behaviour is available.

Amount splitting
    Each fraudulent ``TRANSFER`` of amount :math:`a` is replaced by
    :math:`k = \max(m, \lceil a / c \rceil)` transfers in the same step, from
    the same victim to the same receiving account, of amount :math:`a / k`
    each (rounded down to cents, the last part taking the remainder). With
    a cap :math:`c` every part is at most :math:`c`; without one,
    :math:`k = m`. The balance columns of the parts are interpolated linearly
    in the cumulative amount, so a consistent ledger stays consistent and the
    zero destination balances that PaySim records for fraudulent transfers
    stay zero. The cash-out of the receiving account is left unchanged.

Delayed cash-out
    The cash-out paired with each fraudulent test transfer is moved from step
    :math:`t` to :math:`\min(t + d, T)`, where :math:`T` is the last step of
    the log, so no event leaves the test fold. In PaySim both hops happen in
    the same step, and the point-in-time features of a cash-out cannot see a
    transfer of the same step. A delay of :math:`d \ge 1` makes the inflow
    visible to the cash-out (``orig_prior_transfer_inflows`` and the
    originator aggregates), so the strategy can raise as well as lower the
    cash-out recall; the test measures which effect dominates for a given
    model. Amounts and balances are unchanged.

Both strategies are evaluated per fraud event, defined as a fraudulent
transfer together with the cash-out of its receiving account in the same step
of the unedited log (:func:`fraud_events`): an event is detected when at least
one of its rows in the test fold is flagged. Splitting changes the number of
fraudulent rows, so row-level recall is not comparable across its settings.
The stress tests assume that the rest of the traffic does not react to the
evasion and that the victim's balance and the stolen amount are unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.data.split import StepBoundaries
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import apply_threshold
from fraud_detection.models.base import FraudModel

TRANSFER = "TRANSFER"
CASH_OUT = "CASH_OUT"
NO_EVENT = -1

_ORIG_BALANCES = ("oldbalanceOrg", "newbalanceOrig")
_DEST_BALANCES = ("oldbalanceDest", "newbalanceDest")


@dataclass(frozen=True)
class PerturbedLog:
    """Transaction log after an evasion edit.

    Attributes
    ----------
    log
        Edited transactions with a fresh ``RangeIndex``, in the order of the
        source log.
    source
        Index label in the source log of every row of ``log``; parts of a
        split transfer share the label of the transfer they replace.
    """

    log: pd.DataFrame
    source: pd.Index


def unchanged(df: pd.DataFrame) -> PerturbedLog:
    """Wrap an unedited log, used as the reference setting."""
    return PerturbedLog(df.reset_index(drop=True), df.index.copy())


def fraud_events(
    df: pd.DataFrame, target: str = "isFraud", time_column: str = "step"
) -> pd.Series:
    """Fraud event of every row.

    A fraudulent transfer and a fraudulent cash-out form one event when the
    receiving account of the transfer is the originator of the cash-out and
    both happen in the same step. When several transfers and cash-outs share
    an account and a step, they are paired in row order. Every other
    fraudulent row is an event of its own.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    target
        Binary label column.
    time_column
        Step column.

    Returns
    -------
    pandas.Series
        Integer event id aligned with ``df.index``, :data:`NO_EVENT` for
        legitimate rows. Ids are assigned in row order of the events' first
        rows.
    """
    fraud = df[target].to_numpy() == 1
    types = df["type"].astype(str).to_numpy()
    positions = np.arange(len(df))
    transfers = pd.DataFrame(
        {
            "transfer": positions[fraud & (types == TRANSFER)],
            "step": df[time_column].to_numpy()[fraud & (types == TRANSFER)],
            "account": df["nameDest"].to_numpy()[fraud & (types == TRANSFER)],
        }
    )
    cash_outs = pd.DataFrame(
        {
            "cash_out": positions[fraud & (types == CASH_OUT)],
            "step": df[time_column].to_numpy()[fraud & (types == CASH_OUT)],
            "account": df["nameOrig"].to_numpy()[fraud & (types == CASH_OUT)],
        }
    )
    keys = ["step", "account"]
    transfers["k"] = transfers.groupby(keys).cumcount()
    cash_outs["k"] = cash_outs.groupby(keys).cumcount()
    pairs = transfers.merge(cash_outs, on=[*keys, "k"])

    # Each event takes the position of its first row; a cash-out joins its transfer
    anchor = positions.copy()
    anchor[pairs["cash_out"].to_numpy()] = pairs["transfer"].to_numpy()
    anchors = anchor[fraud]
    _, event = np.unique(anchors, return_inverse=True)
    events = np.full(len(df), NO_EVENT, dtype="int64")
    events[fraud] = event
    return pd.Series(events, index=df.index, name="event")


def _part_counts(amounts: np.ndarray, n_parts: int, cap: float | None) -> np.ndarray:
    counts = np.full(len(amounts), n_parts, dtype="int64")
    if cap is not None:
        needed = np.ceil(amounts / cap).astype("int64")
        counts = np.maximum(counts, needed)
    return counts


def split_transfers(
    df: pd.DataFrame,
    rows: pd.Index | Sequence[Any],
    n_parts: int,
    cap: float | None = None,
) -> PerturbedLog:
    """Replace each selected transfer by several smaller transfers.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    rows
        Index labels of the transfers to split.
    n_parts
        Minimum number of parts per transfer, at least 1.
    cap
        Largest amount of a part. When given, a transfer is split into as
        many parts as needed to respect it, and at least ``n_parts``.

    Returns
    -------
    PerturbedLog
        Log with the parts in place of each selected transfer. Unselected
        rows are unchanged.
    """
    if n_parts < 1:
        raise ValueError("n_parts must be at least 1.")
    if cap is not None and not cap > 0:
        raise ValueError("cap must be positive.")
    selected = df.index.isin(pd.Index(rows))
    if (df.loc[selected, "type"].astype(str) != TRANSFER).any():
        raise ValueError("Only TRANSFER rows can be split.")

    amounts = df["amount"].to_numpy(dtype="float64")
    counts = np.ones(len(df), dtype="int64")
    counts[selected] = _part_counts(amounts[selected], n_parts, cap)
    take = np.repeat(np.arange(len(df)), counts)
    log = df.iloc[take].reset_index(drop=True)
    source = df.index[take]

    # Position of each output row within the parts of its source row
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    part = np.arange(len(take)) - starts
    k = counts[take]
    total = amounts[take]
    base = np.floor(total / k * 100) / 100
    piece = np.where(part == k - 1, np.round(total - base * (k - 1), 2), base)
    before = base * part
    with np.errstate(divide="ignore", invalid="ignore"):
        share_before = np.where(total > 0, before / total, part / k)
        share_after = np.where(total > 0, (before + piece) / total, (part + 1) / k)

    edited = k > 1
    log.loc[edited, "amount"] = piece[edited]
    for old, new in (_ORIG_BALANCES, _DEST_BALANCES):
        start = log[old].to_numpy(dtype="float64", copy=True)
        change = log[new].to_numpy(dtype="float64", copy=True) - start
        log.loc[edited, old] = np.round(start + change * share_before, 2)[edited]
        log.loc[edited, new] = np.round(start + change * share_after, 2)[edited]
    return PerturbedLog(log, source)


def paired_cash_outs(
    df: pd.DataFrame,
    transfers: pd.Index | Sequence[Any],
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.Index:
    """Index labels of the cash-outs paired with the given fraudulent transfers.

    Pairs are formed by :func:`fraud_events`; transfers without a cash-out in
    the same step contribute nothing.
    """
    events = fraud_events(df, target, time_column)
    selected = events.loc[pd.Index(transfers)].unique()
    is_cash_out = df["type"].astype(str).to_numpy() == CASH_OUT
    return df.index[is_cash_out & events.isin(selected).to_numpy()]


def delay_cash_outs(
    df: pd.DataFrame,
    rows: pd.Index | Sequence[Any],
    delay: int,
    last_step: int | None = None,
    time_column: str = "step",
) -> PerturbedLog:
    """Move the selected cash-outs to a later step.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    rows
        Index labels of the cash-outs to move, typically from
        :func:`paired_cash_outs`.
    delay
        Number of steps added, at least 0.
    last_step
        Latest step a moved row may take; defaults to the last step of
        ``df``. Rows that would pass it are placed on it.
    time_column
        Step column.

    Returns
    -------
    PerturbedLog
        Log re-sorted by step (stable), with only the step of the selected
        rows changed.
    """
    if delay < 0:
        raise ValueError("delay must be non-negative.")
    selected = df.index.isin(pd.Index(rows))
    if (df.loc[selected, "type"].astype(str) != CASH_OUT).any():
        raise ValueError("Only CASH_OUT rows can be delayed.")
    steps = df[time_column].to_numpy().copy()
    limit = int(steps.max()) if last_step is None else last_step
    moved = steps[selected]
    # A row already past the limit is left where it is rather than moved back
    steps[selected] = np.maximum(moved, np.minimum(moved + delay, limit))
    order = np.argsort(steps, kind="stable")
    log = df.iloc[order].reset_index(drop=True)
    log[time_column] = steps[order].astype(df[time_column].dtype)
    return PerturbedLog(log, df.index[order])


def fraud_transfers_in(
    df: pd.DataFrame,
    bounds: StepBoundaries,
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.Index:
    """Index labels of the fraudulent transfers in the test fold of ``bounds``."""
    steps = df[time_column].to_numpy()
    mask = (
        (df[target].to_numpy() == 1)
        & (df["type"].astype(str).to_numpy() == TRANSFER)
        & (steps >= bounds.test_start)
        & (steps <= bounds.test_end)
    )
    return df.index[mask]


def event_detection(
    events: np.ndarray, decisions: np.ndarray, types: np.ndarray
) -> dict[str, float]:
    """Share of fraud events detected, overall and by hop.

    Parameters
    ----------
    events
        Event id of each row, :data:`NO_EVENT` for legitimate rows.
    decisions
        Binary decisions, 1 meaning flagged.
    types
        Transaction type of each row.

    Returns
    -------
    dict
        ``events``; ``event_recall``, the share of events with at least one
        flagged row; ``transfer_recall`` and ``cash_out_recall``, the same
        share among events with a transfer and with a cash-out in the rows
        given. Shares are NaN when their denominator is zero.
    """
    frame = pd.DataFrame(
        {
            "event": events,
            "flagged": np.asarray(decisions).astype(bool),
            "transfer": types == TRANSFER,
            "cash_out": types == CASH_OUT,
        }
    )
    frame = frame[frame["event"] != NO_EVENT]
    any_flag = frame.groupby("event")["flagged"].any()

    def hop_recall(hop: str) -> float:
        flags = frame[frame[hop]].groupby("event")["flagged"].any()
        return float(flags.mean()) if len(flags) else math.nan

    return {
        "events": len(any_flag),
        "event_recall": float(any_flag.mean()) if len(any_flag) else math.nan,
        "transfer_recall": hop_recall("transfer"),
        "cash_out_recall": hop_recall("cash_out"),
    }


def evaluate_perturbations(
    model: FraudModel,
    threshold: float,
    logs: Mapping[Any, PerturbedLog],
    events: pd.Series,
    bounds: StepBoundaries,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    features: Sequence[str],
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.DataFrame:
    """Score the test fold of every edited log with a fixed model and threshold.

    Parameters
    ----------
    model
        Detector fitted on the unedited training fold.
    threshold
        Decision threshold chosen on the unedited validation fold.
    logs
        Edited logs keyed by setting.
    events
        Output of :func:`fraud_events` on the unedited log.
    bounds
        Step boundaries; only rows of the test fold are scored.
    build
        Feature construction applied to each edited log.
    features
        Model input columns.
    target
        Binary label column.
    time_column
        Step column.

    Returns
    -------
    pandas.DataFrame
        One row per setting with the test rows, fraudulent rows, alerts,
        row-level precision and recall, PR-AUC, the largest fraudulent
        transfer amount, and the event-level shares of
        :func:`event_detection`.
    """
    rows: dict[Any, dict[str, float]] = {}
    for key, perturbed in logs.items():
        table = build(perturbed.log)
        steps = table[time_column].to_numpy()
        test = (steps >= bounds.test_start) & (steps <= bounds.test_end)
        fold = table.loc[test]
        y = fold[target].to_numpy()
        scores = np.asarray(model.predict_scores(fold[list(features)]))
        decisions = apply_threshold(scores, threshold)
        types = fold["type"].astype(str).to_numpy()
        fraud_transfer = (y == 1) & (types == TRANSFER)
        flagged = decisions.astype(bool)
        tp = int((flagged & (y == 1)).sum())
        alerts = int(flagged.sum())
        rows[key] = {
            "test_rows": int(test.sum()),
            "fraud_rows": int(y.sum()),
            "alerts": alerts,
            "precision": tp / alerts if alerts else math.nan,
            "recall": tp / y.sum() if y.sum() else math.nan,
            "pr_auc": pr_auc(y, scores) if 0 < y.sum() < len(y) else math.nan,
            "max_fraud_transfer": (
                float(fold["amount"].to_numpy()[fraud_transfer].max())
                if fraud_transfer.any()
                else math.nan
            ),
            **event_detection(
                events.reindex(perturbed.source[test]).to_numpy(), decisions, types
            ),
        }
    return pd.DataFrame.from_dict(rows, orient="index")

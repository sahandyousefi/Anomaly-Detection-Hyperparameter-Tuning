r"""Evaluation per fraud event rather than per transaction.

In PaySim a theft is one event in two hops: a ``TRANSFER`` from the victim to
a receiving account, and a ``CASH_OUT`` by that account in the same step. Row
metrics count the two hops separately, so a model that flags only the
transfer of every event has a row recall of one half, although every theft
was caught. A review team works events: only the first alert on an event
changes whether the theft is caught, and further alerts on the same event add
review work.

With :math:`E` the events that have at least one row in a fold,
:math:`R_e` the rows of event :math:`e` in the fold, :math:`a_e` its stolen
amount, and :math:`\hat{y}_i` the alert decision of row :math:`i`, an event
is detected when :math:`D_e = \max_{i \in R_e} \hat{y}_i = 1`, and

.. math::

    \mathrm{recall}_{event} = \frac{1}{|E|} \sum_{e \in E} D_e, \qquad
    \mathrm{recall}_{amount} = \frac{\sum_{e \in E} a_e D_e}
        {\sum_{e \in E} a_e}.

The stolen amount of an event is the total of its transfer rows, or of its
cash-out rows when it has no transfer in the fold. Pairing relies on the
simulator's two-hop pattern; on a log without that pattern every fraudulent
row is an event of its own and the event metrics reduce to row metrics.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

TRANSFER = "TRANSFER"
CASH_OUT = "CASH_OUT"
NO_EVENT = -1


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


def detected_events(events: ArrayLike, decisions: ArrayLike) -> pd.Series:
    """Detection indicator of every fraud event.

    Parameters
    ----------
    events
        Event id of each row, :data:`NO_EVENT` for legitimate rows.
    decisions
        Binary decisions, 1 meaning flagged.

    Returns
    -------
    pandas.Series
        Boolean indexed by event id, sorted, True when at least one row of
        the event is flagged.
    """
    ids = np.asarray(events)
    flagged = np.asarray(decisions).astype(bool)
    if ids.shape != flagged.shape:
        raise ValueError("events and decisions must have the same length.")
    fraud = ids != NO_EVENT
    detected = pd.Series(flagged[fraud]).groupby(ids[fraud]).any()
    detected.index.name = "event"
    return detected.rename("detected")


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


def event_report(
    events: ArrayLike,
    decisions: ArrayLike,
    types: ArrayLike,
    amounts: ArrayLike,
) -> dict[str, float]:
    """Detection, stolen amount, and alert load per fraud event.

    Parameters
    ----------
    events
        Event id of each row of the fold, :data:`NO_EVENT` for legitimate
        rows.
    decisions
        Binary decisions, 1 meaning flagged.
    types
        Transaction type of each row.
    amounts
        Transaction amount of each row.

    Returns
    -------
    dict
        The output of :func:`event_detection`, plus ``detected_events``,
        ``fraud_amount`` (total stolen amount), ``amount_recall`` (share of
        it in detected events), and ``alerts_per_detected_event`` (alerts on
        fraudulent rows per detected event, 1 when each detected event is
        flagged once). Shares are NaN when their denominator is zero.
    """
    types = np.asarray(types).astype(str)
    frame = pd.DataFrame(
        {
            "event": np.asarray(events),
            "flagged": np.asarray(decisions).astype(bool),
            "transfer": types == TRANSFER,
            "cash_out": types == CASH_OUT,
            "amount": np.asarray(amounts, dtype="float64"),
        }
    )
    frame = frame[frame["event"] != NO_EVENT]
    grouped = frame.groupby("event")
    detected = grouped["flagged"].any()
    transfer_amount = frame["amount"].where(frame["transfer"], 0.0)
    cash_out_amount = frame["amount"].where(frame["cash_out"], 0.0)
    by_transfer = transfer_amount.groupby(frame["event"]).sum()
    has_transfer = frame["transfer"].groupby(frame["event"]).any()
    stolen = by_transfer.where(
        has_transfer, cash_out_amount.groupby(frame["event"]).sum()
    )
    total = float(stolen.sum())
    n_detected = int(detected.sum())
    return {
        **event_detection(
            frame["event"].to_numpy(),
            frame["flagged"].to_numpy(),
            types[frame.index.to_numpy()],
        ),
        "detected_events": n_detected,
        "fraud_amount": total,
        "amount_recall": float(stolen[detected].sum()) / total if total else math.nan,
        "alerts_per_detected_event": (
            float(frame["flagged"].sum()) / n_detected if n_detected else math.nan
        ),
    }

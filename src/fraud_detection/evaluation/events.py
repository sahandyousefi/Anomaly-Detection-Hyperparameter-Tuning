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

Mule networks route stolen funds through several intermediate accounts before
the cash-out. With ``chains=True``, :func:`fraud_events` also links a
fraudulent transfer to a fraudulent transfer sent by its receiving account in
the same step, so a chain victim, :math:`I_1, \dots, I_k`, mule, cash-out
forms one event. The stolen amount of :func:`event_report` then counts every
hop of the chain, so ``amount_recall`` is only meaningful without chains.

Funds may also wait in an account before they move on. With a maximum gap
:math:`g`, an inflow at step :math:`t` is linked to an outflow of the
receiving account at a step in :math:`[t, t + g]`. Each inflow takes at most
one outflow and the reverse, and the pairs are formed by increasing gap: rows
of the same step first, then the rows left over that are one step apart, and
so on up to :math:`g`, in row order within a step. The pairs at gap
:math:`g` are therefore kept at every larger gap, so raising :math:`g` can
merge events but never splits one. A larger gap also links unrelated thefts
that reuse an account within :math:`g` steps, and :math:`g` should not exceed
the holding time it is meant to cover.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TRANSFER = "TRANSFER"
CASH_OUT = "CASH_OUT"
NO_EVENT = -1


def _pairs_at_gap(
    incoming: pd.DataFrame, outgoing: pd.DataFrame, gap: int
) -> pd.DataFrame:
    """Pair inflows with outflows exactly ``gap`` steps later, in row order."""
    keys = ["step", "account"]
    left = incoming.assign(step=incoming["step"] + gap)
    left["k"] = left.groupby(keys).cumcount()
    right = outgoing.assign(k=outgoing.groupby(keys).cumcount())
    return left.merge(right, on=[*keys, "k"])[["inflow", "outflow"]]


def _hop_pairs(
    df: pd.DataFrame,
    inflows: np.ndarray,
    outflows: np.ndarray,
    time_column: str,
    max_gap: int,
) -> pd.DataFrame:
    """One-to-one pairs of an account's inflows and outflows, smallest gap first."""
    positions = np.arange(len(df))
    steps = df[time_column].to_numpy()
    incoming = pd.DataFrame(
        {
            "inflow": positions[inflows],
            "step": steps[inflows],
            "account": df["nameDest"].to_numpy()[inflows],
        }
    )
    outgoing = pd.DataFrame(
        {
            "outflow": positions[outflows],
            "step": steps[outflows],
            "account": df["nameOrig"].to_numpy()[outflows],
        }
    )
    pairs = []
    for gap in range(max_gap + 1):
        found = _pairs_at_gap(incoming, outgoing, gap)
        pairs.append(found)
        incoming = incoming[~incoming["inflow"].isin(found["inflow"])]
        outgoing = outgoing[~outgoing["outflow"].isin(found["outflow"])]
        if incoming.empty or outgoing.empty:
            break
    return pd.concat(pairs, ignore_index=True)


def fraud_events(
    df: pd.DataFrame,
    target: str = "isFraud",
    time_column: str = "step",
    chains: bool = False,
    max_gap: int = 0,
) -> pd.Series:
    """Fraud event of every row.

    A fraudulent transfer and a fraudulent cash-out form one event when the
    receiving account of the transfer is the originator of the cash-out and
    the cash-out happens in the same step, or at most ``max_gap`` steps
    later. When several transfers and cash-outs share an account and a step,
    they are paired in row order. Every other fraudulent row is an event of
    its own.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    target
        Binary label column.
    time_column
        Step column.
    chains
        Also pair a fraudulent transfer with a fraudulent transfer sent by
        its receiving account, so that the hops of a mule chain and its
        final cash-out form one event. A receiving account's
        outgoing transfers and cash-outs are then paired with its incoming
        transfers together, in row order; a transfer to the sender's own
        account is never an outgoing hop.
    max_gap
        Largest number of steps between an inflow of an account and the
        outflow it is paired with, at least 0. Pairs are formed by
        increasing gap, so the same-step pairs do not depend on it. The
        hops placed by :func:`fraud_detection.evaluation.evasion.spread_parts`
        are at most one step apart.

    Returns
    -------
    pandas.Series
        Integer event id aligned with ``df.index``, :data:`NO_EVENT` for
        legitimate rows. Ids are assigned in row order of the events' first
        rows.
    """
    if max_gap < 0:
        raise ValueError("max_gap must be at least 0.")
    fraud = df[target].to_numpy() == 1
    types = df["type"].astype(str).to_numpy()
    outflows = types == CASH_OUT
    if chains:
        # A transfer to the sender's own account moves nothing along a chain
        onward = df["nameOrig"].to_numpy() != df["nameDest"].to_numpy()
        outflows |= (types == TRANSFER) & onward
    inflows = fraud & (types == TRANSFER)
    pairs = _hop_pairs(df, inflows, fraud & outflows, time_column, max_gap)
    n = len(df)
    links = coo_matrix(
        (np.ones(len(pairs)), (pairs["inflow"], pairs["outflow"])), shape=(n, n)
    )
    _, component = connected_components(links, directed=False)

    # Each event takes the position of its first row
    first = pd.Series(np.arange(n)).groupby(component).transform("min").to_numpy()
    _, event = np.unique(first[fraud], return_inverse=True)
    events = np.full(n, NO_EVENT, dtype="int64")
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

r"""Point-in-time features from the graph of payments between accounts.

The PaySim fraud pattern moves money in two hops: a ``TRANSFER`` from the
victim to an intermediate account and a ``CASH_OUT`` from that account. Single
account aggregates see each hop in isolation. The features below describe the
relations between accounts, using only transactions in strictly earlier steps
and no labels:

``dest_prior_distinct_senders``
    Number of distinct originators that paid the destination before.
``dest_prior_transfer_share``
    Share of the destination's earlier inflows that were transfers; missing
    when it has received nothing before.
``orig_prior_inflow_count``
    Number of earlier transactions in which the originator was the
    destination, i.e. money received by the account now paying out.
``orig_prior_transfer_inflows``
    The same count restricted to transfers, which is non-zero for an account
    that received a transfer and later pays or cashes out.

Same-step transactions are excluded for the reason given in
:func:`fraud_detection.features.build.prior_aggregates`: PaySim records no
order within an hour.

These features see one hop. When thefts are collected by one account and then
passed through a chain, every account after the first receives from a single
sender, so the fan-in is lost. A second group looks one transfer further back.
Account :math:`w` is two hops upstream of :math:`u` at step :math:`\tau` when
there is an account :math:`v` with transfers

.. math::

    w \to v \text{ at } \tau_1, \quad v \to u \text{ at } \tau_2, \qquad
    \tau_1 \le \tau_2 < \tau, \quad w, v, u \text{ distinct}.

The order of the two steps means that money sent by :math:`w` can have reached
:math:`u`. A tie is allowed because hops are often made within one step.

``orig_prior_second_order_senders``
    Number of distinct accounts two hops upstream of the originator.
``dest_prior_second_order_senders``
    The same number for the destination.

Only transfers count as hops, since PaySim moves money between customer
accounts through no other transaction type.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NETWORK_FEATURES: tuple[str, ...] = (
    "dest_prior_distinct_senders",
    "dest_prior_transfer_share",
    "orig_prior_inflow_count",
    "orig_prior_transfer_inflows",
)

SECOND_ORDER_FEATURES: tuple[str, ...] = (
    "orig_prior_second_order_senders",
    "dest_prior_second_order_senders",
)


def count_before(
    event_keys: np.ndarray,
    event_steps: np.ndarray,
    weights: np.ndarray,
    query_keys: np.ndarray,
    query_steps: np.ndarray,
) -> np.ndarray:
    """Sum of event weights with the same key in strictly earlier steps.

    Parameters
    ----------
    event_keys, event_steps, weights
        Key, time step, and weight of each event.
    query_keys, query_steps
        Key and time step of each query.

    Returns
    -------
    numpy.ndarray
        For query ``q``, the sum of ``weights[e]`` over events with
        ``event_keys[e] == query_keys[q]`` and ``event_steps[e] < query_steps[q]``.
    """
    n_queries = len(query_keys)
    codes, _ = pd.factorize(np.concatenate([query_keys, event_keys]))
    steps = np.concatenate([query_steps, event_steps])
    is_event = np.r_[np.zeros(n_queries, bool), np.ones(len(event_keys), bool)]
    w = np.r_[np.zeros(n_queries), np.asarray(weights, dtype="float64")]
    # Queries sort before events of the same step, so those events are not counted
    order = np.lexsort((is_event, steps, codes))
    w_sorted = w[order]
    total = np.cumsum(w_sorted)
    sorted_codes = codes[order]
    starts = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(order)])
    before_group = np.repeat(total[starts] - w_sorted[starts], sizes)
    within = np.empty(len(order))
    within[order] = total - before_group
    return within[:n_queries]


def network_features(df: pd.DataFrame, time_column: str = "step") -> pd.DataFrame:
    """Compute :data:`NETWORK_FEATURES` for every transaction.

    Parameters
    ----------
    df
        Transactions with ``nameOrig``, ``nameDest``, ``type``, and the time
        column. Row order does not matter.
    time_column
        Integer time index.

    Returns
    -------
    pandas.DataFrame
        Aligned with ``df.index``. Counts are ``int32``; the transfer share is
        ``float64``.
    """
    orig = df["nameOrig"].astype(str).to_numpy()
    dest = df["nameDest"].astype(str).to_numpy()
    steps = df[time_column].to_numpy(dtype="int64")
    is_transfer = (df["type"].astype(str) == "TRANSFER").to_numpy(dtype="float64")
    ones = np.ones(len(df))

    # Each sender counts once, from the first step in which it paid the account
    first_paid = (
        pd.DataFrame({"dest": dest, "orig": orig, "step": steps})
        .groupby(["dest", "orig"], sort=False)["step"]
        .min()
    )
    pair_dest = first_paid.index.get_level_values("dest").to_numpy()
    senders = count_before(
        pair_dest, first_paid.to_numpy(), np.ones(len(pair_dest)), dest, steps
    )
    inflows = count_before(dest, steps, ones, dest, steps)
    transfers = count_before(dest, steps, is_transfer, dest, steps)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(inflows > 0, transfers / inflows, np.nan)
    return pd.DataFrame(
        {
            "dest_prior_distinct_senders": senders.astype("int32"),
            "dest_prior_transfer_share": share,
            "orig_prior_inflow_count": count_before(
                dest, steps, ones, orig, steps
            ).astype("int32"),
            "orig_prior_transfer_inflows": count_before(
                dest, steps, is_transfer, orig, steps
            ).astype("int32"),
        },
        index=df.index,
    )


def add_network_features(df: pd.DataFrame, time_column: str = "step") -> pd.DataFrame:
    """Append the columns in :data:`NETWORK_FEATURES` to a copy of ``df``."""
    return pd.concat([df, network_features(df, time_column)], axis=1)


def second_order_pairs(df: pd.DataFrame, time_column: str = "step") -> pd.DataFrame:
    """Pairs of accounts joined by two transfers, with the step they first were.

    Parameters
    ----------
    df
        Transactions with ``nameOrig``, ``nameDest``, ``type``, and the time
        column.
    time_column
        Integer time index.

    Returns
    -------
    pandas.DataFrame
        One row per pair, with columns ``account``, ``upstream``, and
        ``step``, the earliest step of a second hop that completes a path
        from ``upstream`` to ``account``.
    """
    is_transfer = (df["type"].astype(str) == "TRANSFER").to_numpy()
    edges = pd.DataFrame(
        {
            "sender": df["nameOrig"].astype(str).to_numpy()[is_transfer],
            "receiver": df["nameDest"].astype(str).to_numpy()[is_transfer],
            "step": df[time_column].to_numpy(dtype="int64")[is_transfer],
        }
    )
    edges = edges[edges["sender"] != edges["receiver"]].drop_duplicates()
    first_hop = edges.groupby(["sender", "receiver"], as_index=False)["step"].min()
    paths = first_hop.merge(
        edges, left_on="receiver", right_on="sender", suffixes=("_first", "_second")
    )
    paths = paths[
        (paths["step_first"] <= paths["step_second"])
        & (paths["sender_first"] != paths["receiver_second"])
    ]
    pairs = paths.groupby(["receiver_second", "sender_first"], as_index=False)
    return (
        pairs["step_second"]
        .min()
        .set_axis(["account", "upstream", "step"], axis="columns")
    )


def second_order_features(df: pd.DataFrame, time_column: str = "step") -> pd.DataFrame:
    """Compute :data:`SECOND_ORDER_FEATURES` for every transaction.

    Parameters
    ----------
    df
        Transactions with ``nameOrig``, ``nameDest``, ``type``, and the time
        column. Row order does not matter.
    time_column
        Integer time index.

    Returns
    -------
    pandas.DataFrame
        ``int32`` counts aligned with ``df.index``.
    """
    pairs = second_order_pairs(df, time_column)
    steps = df[time_column].to_numpy(dtype="int64")
    accounts = {"orig": df["nameOrig"], "dest": df["nameDest"]}
    columns = {
        f"{role}_prior_second_order_senders": count_before(
            pairs["account"].to_numpy(),
            pairs["step"].to_numpy(dtype="int64"),
            np.ones(len(pairs)),
            names.astype(str).to_numpy(),
            steps,
        ).astype("int32")
        for role, names in accounts.items()
    }
    return pd.DataFrame(columns, index=df.index)[list(SECOND_ORDER_FEATURES)]


def add_second_order_features(
    df: pd.DataFrame, time_column: str = "step"
) -> pd.DataFrame:
    """Append the columns in :data:`SECOND_ORDER_FEATURES` to a copy of ``df``."""
    return pd.concat([df, second_order_features(df, time_column)], axis=1)

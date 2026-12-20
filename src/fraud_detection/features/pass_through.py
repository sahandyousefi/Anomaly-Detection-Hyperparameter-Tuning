r"""Point-in-time features of money passing through an account.

An account that forwards stolen money receives a transfer and sends the amount
on soon after. The network features count what an account received before, and
the window aggregates count transfers on each side alone; neither relates the
two flows. For account :math:`u` and a row at step :math:`t`, let
:math:`a_\tau` be the amount that :math:`u` received by transfer in step
:math:`\tau` and :math:`b_\tau` the amount it sent by transfer or cash-out, for
the :math:`h` steps :math:`\tau \in [t - h, t - 1]`. Money can only be sent on
after it has arrived, so the outflow is matched to earlier inflow. With
:math:`P_\tau` the inflow not yet sent on,

.. math::

    P_\tau = \max(P_{\tau - 1} + a_\tau - b_\tau, 0), \qquad P_{t-h-1} = 0,

the pass-through share is

.. math::

    q_u(t) = 1 - \frac{P_{t-1}}{\sum_{\tau} a_\tau} \in [0, 1].

It is zero when nothing was sent after the inflow, one when all of it was, and
missing without transfer inflow in the window. Inflow of a step counts before
its outflow, because hops are often made within one step. The recursion has the
closed form :math:`P_{t-1} = X_{t-1} - \min(0, \min_\tau X_\tau)` with
:math:`X_\tau = \sum_{\tau' \le \tau} (a_{\tau'} - b_{\tau'})`, which is what the
batch code evaluates.

``orig_pass_through_share``, ``dest_pass_through_share``
    :math:`q_u(t)` for the originator and the destination of the row.
``orig_steps_since_transfer_inflow``, ``dest_steps_since_transfer_inflow``
    Steps since the account last received a transfer, without a limit on the
    age; missing when it never did.

Rows of step :math:`t` are excluded for the reason given in
:func:`fraud_detection.features.build.prior_aggregates`, so an account that
receives and sends within one step shows no pass-through at that step, only
afterwards. Money sent from a balance held before the window also counts as
passed on, because amounts are fungible. Transfers of an account to itself are
left out, and no labels are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PASS_THROUGH_FEATURES: tuple[str, ...] = (
    "orig_pass_through_share",
    "orig_steps_since_transfer_inflow",
    "dest_pass_through_share",
    "dest_steps_since_transfer_inflow",
)
# Types in which money leaves the originator towards another customer account
OUTFLOW_TYPES: tuple[str, ...] = ("TRANSFER", "CASH_OUT")

_ROLE_COLUMNS: dict[str, str] = {"orig": "nameOrig", "dest": "nameDest"}


def account_flows(df: pd.DataFrame, time_column: str = "step") -> pd.DataFrame:
    """Transfer inflow and outflow per account and step.

    Parameters
    ----------
    df
        Transactions with ``nameOrig``, ``nameDest``, ``type``, ``amount``,
        and the time column.
    time_column
        Integer time index.

    Returns
    -------
    pandas.DataFrame
        Columns ``account``, ``step``, ``inflow``, ``outflow``, and
        ``received`` (number of transfers received), sorted by account and
        step. Only accounts that receive a transfer at some point are kept.
    """
    sender = df["nameOrig"].astype(str).to_numpy()
    receiver = df["nameDest"].astype(str).to_numpy()
    types = df["type"].astype(str)
    steps = df[time_column].to_numpy(dtype="int64")
    amount = df["amount"].to_numpy(dtype="float64")
    other = sender != receiver
    into = (types == "TRANSFER").to_numpy() & other
    out = types.isin(OUTFLOW_TYPES).to_numpy() & other
    # An account that never receives a transfer has nothing to pass on. Series.isin
    # hashes the names, whereas np.isin compares object arrays pairwise.
    out &= pd.Series(sender).isin(receiver[into]).to_numpy()
    n_in, n_out = int(into.sum()), int(out.sum())
    events = pd.DataFrame(
        {
            "account": np.concatenate([receiver[into], sender[out]]),
            "step": np.concatenate([steps[into], steps[out]]),
            "inflow": np.concatenate([amount[into], np.zeros(n_out)]),
            "outflow": np.concatenate([np.zeros(n_in), amount[out]]),
            "received": np.r_[np.ones(n_in, "int64"), np.zeros(n_out, "int64")],
        }
    )
    return events.groupby(["account", "step"], as_index=False, sort=True).sum()


def _pass_through_share(
    inflow: np.ndarray, outflow: np.ndarray, query: np.ndarray, n_queries: int
) -> np.ndarray:
    """Share per query for flows sorted by query and step."""
    groups = pd.Series(inflow - outflow).groupby(query)
    net = groups.cumsum().groupby(query)
    share = np.full(n_queries, np.nan)
    received = pd.Series(inflow).groupby(query).sum()
    unsent = net.last() - np.minimum(net.min(), 0.0)
    with_inflow = received.to_numpy() > 0
    share[received.index[with_inflow]] = np.clip(
        1.0 - (unsent / received).to_numpy()[with_inflow], 0.0, 1.0
    )
    return share


def pass_through_features(
    df: pd.DataFrame, window: int, time_column: str = "step"
) -> pd.DataFrame:
    """Compute :data:`PASS_THROUGH_FEATURES` for every transaction.

    Parameters
    ----------
    df
        Transactions with ``nameOrig``, ``nameDest``, ``type``, ``amount``,
        and the time column. Row order does not matter.
    window
        Number of earlier steps :math:`h` of the pass-through share, at
        least 1.
    time_column
        Integer time index.

    Returns
    -------
    pandas.DataFrame
        ``float64`` columns aligned with ``df.index``.
    """
    if window < 1:
        raise ValueError("window must be at least 1.")
    flows = account_flows(df, time_column)
    codes, accounts = pd.factorize(flows["account"])
    steps = df[time_column].to_numpy(dtype="int64")
    first = int(steps.min()) if len(steps) else 0
    span = int(steps.max()) - first + 1 if len(steps) else 1
    # One sorted integer key per account and step, so ranges are binary searches
    keys = codes * span + (flows["step"].to_numpy() - first)
    receipts = flows["received"].to_numpy() > 0
    receipt_keys = keys[receipts]
    inflow, outflow = flows["inflow"].to_numpy(), flows["outflow"].to_numpy()

    columns: dict[str, np.ndarray] = {}
    for role, column in _ROLE_COLUMNS.items():
        code = pd.Index(accounts).get_indexer(df[column].astype(str))
        known = np.flatnonzero(code >= 0)
        base = code[known] * span
        offset = steps[known] - first
        start = np.searchsorted(keys, base + np.maximum(offset - window, 0))
        sizes = np.searchsorted(keys, base + offset) - start
        query = np.repeat(np.arange(len(known)), sizes)
        position = np.arange(len(query)) + np.repeat(
            start - np.r_[0, np.cumsum(sizes)[:-1]].astype("int64"), sizes
        )
        share = np.full(len(df), np.nan)
        share[known] = _pass_through_share(
            inflow[position], outflow[position], query, len(known)
        )
        last = np.searchsorted(receipt_keys, base + offset) - 1
        since = np.full(len(df), np.nan)
        # The latest earlier key belongs to another account if there is no receipt
        found = last >= 0
        found[found] = receipt_keys[last[found]] >= base[found]
        since[known[found]] = (base + offset)[found] - receipt_keys[last[found]]
        columns[f"{role}_pass_through_share"] = share
        columns[f"{role}_steps_since_transfer_inflow"] = since
    return pd.DataFrame(columns, index=df.index)[list(PASS_THROUGH_FEATURES)]


def add_pass_through_features(
    df: pd.DataFrame, window: int, time_column: str = "step"
) -> pd.DataFrame:
    """Append the columns in :data:`PASS_THROUGH_FEATURES` to a copy of ``df``."""
    return pd.concat([df, pass_through_features(df, window, time_column)], axis=1)


__all__ = [
    "OUTFLOW_TYPES",
    "PASS_THROUGH_FEATURES",
    "account_flows",
    "add_pass_through_features",
    "pass_through_features",
]

r"""Point-in-time transfer aggregates over a sliding window of steps.

The account aggregates of :mod:`fraud_detection.features.build` summarise the
whole history of an account, and the network features count earlier inflows
without a time limit. A transfer split into parts spread over consecutive
steps leaves a short burst of transfers from one originator to one receiving
account, which a whole-history mean dilutes. For a row at step :math:`t`, an
account :math:`u`, and a window of :math:`h` steps, the features below sum
over the transfers :math:`i` with step :math:`t_i \in [t - h, t - 1]`:

.. math::

    n_u(t) = \sum_i \mathbb{1}[u_i = u], \qquad
    s_u(t) = \sum_i a_i \, \mathbb{1}[u_i = u],

where :math:`u_i` is the originator of transfer :math:`i` for the ``orig``
features and its destination for the ``dest`` features, and :math:`a_i` its
amount.

``orig_window_transfer_count``, ``orig_window_transfer_sum``
    Transfers sent by the originator of the row in the window.
``dest_window_transfer_count``, ``dest_window_transfer_sum``
    Transfers received by the destination of the row in the window.

Same-step rows are excluded for the reason given in
:func:`fraud_detection.features.build.prior_aggregates`, and no labels are
used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW_FEATURES: tuple[str, ...] = (
    "orig_window_transfer_count",
    "orig_window_transfer_sum",
    "dest_window_transfer_count",
    "dest_window_transfer_sum",
)

_ROLE_COLUMNS: dict[str, str] = {"orig": "nameOrig", "dest": "nameDest"}


def _sum_before(
    event_keys: np.ndarray,
    event_steps: np.ndarray,
    weights: np.ndarray,
    query_keys: np.ndarray,
    query_steps: np.ndarray,
) -> np.ndarray:
    n_queries = len(query_keys)
    codes, _ = pd.factorize(np.concatenate([query_keys, event_keys]))
    steps = np.concatenate([query_steps, event_steps])
    is_event = np.r_[np.zeros(n_queries, bool), np.ones(len(event_keys), bool)]
    w = np.r_[np.zeros(n_queries), np.asarray(weights, dtype="float64")]
    # Queries sort before events of the same step, so those events are not counted
    order = np.lexsort((is_event, steps, codes))
    # Cumulative sums restart per key, so the rounding of a key's sums depends
    # only on its own earlier events
    running = pd.Series(w[order]).groupby(codes[order]).cumsum().to_numpy()
    result = np.empty(len(order))
    result[order] = running
    return result[:n_queries]


def window_sum(
    event_keys: np.ndarray,
    event_steps: np.ndarray,
    weights: np.ndarray,
    query_keys: np.ndarray,
    query_steps: np.ndarray,
    window: int,
) -> np.ndarray:
    """Sum of event weights with the same key in the ``window`` earlier steps.

    For query ``q`` this is the sum of ``weights[e]`` over events with
    ``event_keys[e] == query_keys[q]`` and
    ``query_steps[q] - window <= event_steps[e] < query_steps[q]``.
    """
    if window < 1:
        raise ValueError("window must be at least 1.")
    events = (event_keys, event_steps, weights, query_keys)
    return _sum_before(*events, query_steps) - _sum_before(
        *events, query_steps - window
    )


def window_features(
    df: pd.DataFrame, window: int, time_column: str = "step"
) -> pd.DataFrame:
    """Compute :data:`WINDOW_FEATURES` for every transaction.

    Parameters
    ----------
    df
        Transactions with ``nameOrig``, ``nameDest``, ``type``, ``amount``,
        and the time column. Row order does not matter.
    window
        Number of earlier steps :math:`h` in the window, at least 1.
    time_column
        Integer time index.

    Returns
    -------
    pandas.DataFrame
        Aligned with ``df.index``. Counts are ``int32`` and sums ``float64``.
    """
    steps = df[time_column].to_numpy(dtype="int64")
    transfer = (df["type"].astype(str) == "TRANSFER").to_numpy()
    amounts = df["amount"].to_numpy(dtype="float64")[transfer]
    ones = np.ones(int(transfer.sum()))
    columns: dict[str, np.ndarray] = {}
    for role, column in _ROLE_COLUMNS.items():
        keys = df[column].astype(str).to_numpy()
        events = (keys[transfer], steps[transfer])
        count = window_sum(*events, ones, keys, steps, window)
        total = window_sum(*events, amounts, keys, steps, window)
        columns[f"{role}_window_transfer_count"] = np.rint(count).astype("int32")
        columns[f"{role}_window_transfer_sum"] = total
    return pd.DataFrame(columns, index=df.index)[list(WINDOW_FEATURES)]


def add_window_features(
    df: pd.DataFrame, window: int, time_column: str = "step"
) -> pd.DataFrame:
    """Append the columns in :data:`WINDOW_FEATURES` to a copy of ``df``."""
    return pd.concat([df, window_features(df, window, time_column)], axis=1)

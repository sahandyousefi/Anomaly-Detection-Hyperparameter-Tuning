r"""Ranking of receiving accounts by aggregated transaction scores.

A transaction score answers whether one payment is fraudulent. An
investigation team that can freeze accounts asks a different question: which
receiving accounts are mules, i.e. accounts that collect stolen funds and
cash them out. Freezing a mule stops every later theft routed through it, so
the account is the natural unit for that decision.

The candidates are the accounts that receive at least one ``TRANSFER`` in
the fold, and an account is a mule when at least one of the transfers it
receives in the fold is fraudulent. The score of account :math:`a` aggregates
the scores :math:`s_i` of the set :math:`R_a` of fold rows it receives (of
any type):

.. math::

    S^{\max}_a = \max_{i \in R_a} s_i, \qquad
    S^{\mathrm{mean}}_a = \frac{1}{|R_a|} \sum_{i \in R_a} s_i, \qquad
    S^{\mathrm{or}}_a = 1 - \prod_{i \in R_a} (1 - s_i).

The noisy-or score treats the transaction scores as independent fraud
probabilities and gives the probability that at least one row is
fraudulent; it grows with activity, so busy legitimate accounts rise in the
ranking. The mean dilutes a single fraudulent receipt among many legitimate
ones. The maximum ignores everything but the most suspicious row.

Rows the account originates can be pooled as well. They add the cash-out of
a mule, which the model usually scores high, but also the fraudulent
transfer of every victim that receives a transfer in the fold, so victims
rise in the ranking next to mules. Receiving rows only is the default. Rows
received from a mule (the destination of its cash-out) are pooled for the
receiving account, so an account paid by a mule can rank high without
being one.

Each ranking is evaluated with account-level average precision (PR-AUC) and
with R-precision, the precision among the :math:`M` highest-ranked accounts
when the fold holds :math:`M` mules (equal to the recall at that cut-off).
Both depend on the share of mules among the candidates, which is reported.
Mule labels are derived from the fold labels, so the evaluation is offline
only; a deployed ranking would see only confirmed frauds.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.events import TRANSFER
from fraud_detection.evaluation.metrics import pr_auc

AGGREGATIONS: tuple[str, ...] = ("max", "mean", "noisy_or")


def mule_labels(fold: pd.DataFrame, target: str = "isFraud") -> pd.Series:
    """Mule indicator of every account that receives a transfer in the fold.

    Parameters
    ----------
    fold
        Transactions in PaySim layout.
    target
        Binary label column.

    Returns
    -------
    pandas.Series
        Integer 0/1 indexed by account name, sorted, 1 when at least one
        transfer received by the account is fraudulent.
    """
    transfers = fold[fold["type"].astype(str) == TRANSFER]
    labels = transfers[target].astype("int64").groupby(transfers["nameDest"]).max()
    labels.index.name = "account"
    return labels.rename("mule")


def _participation(
    fold: pd.DataFrame, scores: np.ndarray, include_outgoing: bool
) -> pd.DataFrame:
    receiving = pd.DataFrame({"account": fold["nameDest"].to_numpy(), "s": scores})
    if not include_outgoing:
        return receiving
    sending = pd.DataFrame({"account": fold["nameOrig"].to_numpy(), "s": scores})
    return pd.concat([receiving, sending], ignore_index=True)


def account_scores(
    fold: pd.DataFrame,
    scores: ArrayLike,
    accounts: pd.Index,
    aggregation: str = "max",
    include_outgoing: bool = False,
) -> pd.Series:
    """Aggregate transaction scores into one score per account.

    Parameters
    ----------
    fold
        Transactions in PaySim layout.
    scores
        Score of each row of ``fold``, in ``[0, 1]`` for ``noisy_or``.
    accounts
        Accounts to score, typically the index of :func:`mule_labels`.
    aggregation
        One of :data:`AGGREGATIONS`.
    include_outgoing
        Also pool the rows the account originates.

    Returns
    -------
    pandas.Series
        Score indexed by ``accounts``. Every account of
        :func:`mule_labels` takes part in at least one row; an account in no
        row receives NaN.
    """
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"Unknown aggregation: {aggregation!r}.")
    s = np.asarray(scores, dtype="float64")
    if s.shape != (len(fold),):
        raise ValueError("Provide one score per row of the fold.")
    if aggregation == "noisy_or" and ((s < 0) | (s > 1)).any():
        raise ValueError("noisy_or needs scores in [0, 1].")
    rows = _participation(fold, s, include_outgoing)
    rows = rows[rows["account"].isin(accounts)]
    grouped = rows.groupby("account")["s"]
    if aggregation == "max":
        result = grouped.max()
    elif aggregation == "mean":
        result = grouped.mean()
    else:
        # Sum of log survival terms avoids underflow on busy accounts
        log_clean = np.log1p(-np.minimum(rows["s"], 1 - 1e-15))
        result = 1.0 - np.exp(log_clean.groupby(rows["account"]).sum())
    return result.reindex(accounts).rename(aggregation)


def r_precision(labels: ArrayLike, scores: ArrayLike) -> float:
    """Precision among the top :math:`M` scores, with :math:`M` positives.

    Ties at the cut-off are broken by the order of the inputs (stable sort),
    so tied scores give a precision that depends on that order.
    """
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype="float64")
    m = int(y.sum())
    if m == 0:
        return math.nan
    top = np.argsort(-s, kind="stable")[:m]
    return float(y[top].mean())


def account_ranking_report(
    fold: pd.DataFrame,
    scores: ArrayLike,
    target: str = "isFraud",
    include_outgoing: bool = False,
) -> dict[str, object] | None:
    """Account-level PR-AUC and R-precision of each aggregation.

    Parameters
    ----------
    fold
        Transactions in PaySim layout, typically the test fold.
    scores
        Transaction scores aligned with ``fold``.
    target
        Binary label column.
    include_outgoing
        Also pool the rows each account originates.

    Returns
    -------
    dict or None
        ``accounts``, ``mule_accounts``, ``mule_share``, and per aggregation
        a dict with ``pr_auc`` and ``r_precision``. ``None`` when the
        candidates hold no mule or no legitimate account.
    """
    labels = mule_labels(fold, target)
    n_mules = int(labels.sum())
    if n_mules == 0 or n_mules == len(labels):
        return None
    report: dict[str, object] = {
        "accounts": len(labels),
        "mule_accounts": n_mules,
        "mule_share": n_mules / len(labels),
    }
    for aggregation in AGGREGATIONS:
        ranked = account_scores(
            fold, scores, labels.index, aggregation, include_outgoing
        )
        report[aggregation] = {
            "pr_auc": pr_auc(labels.to_numpy(), ranked.to_numpy()),
            "r_precision": r_precision(labels.to_numpy(), ranked.to_numpy()),
        }
    return report


__all__ = [
    "AGGREGATIONS",
    "account_ranking_report",
    "account_scores",
    "mule_labels",
    "r_precision",
]

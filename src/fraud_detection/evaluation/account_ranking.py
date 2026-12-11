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

Sampling uncertainty of the account-level PR-AUC is estimated with a block
bootstrap over accounts (:func:`account_ranking_intervals`). Each account is
assigned to the step :math:`\tau_a` of the first transfer it receives in the
fold, and the steps are resampled with replacement as in
:mod:`fraud_detection.evaluation.uncertainty`, every account of step
:math:`b` taking the multiplicity :math:`m_b`. Accounts first funded in the
same hour stay together, which keeps the dependence of a burst of mule
activity within one block. The aggregations are compared with the maximum by
the paired difference

.. math::

    \Delta_g = \mathrm{AP}(S^{g}) - \mathrm{AP}(S^{\max}),

whose replicates use the same multiplicities for both rankings. The account
scores are held fixed, so the intervals describe the sampling of accounts in
the test period and not the variation of the fitted model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.events import TRANSFER
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.uncertainty import (
    _interval,
    _SortedScores,
    _weighted_ap,
    block_codes,
    resample_multiplicities,
)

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


def _ranking_inputs(
    fold: pd.DataFrame,
    scores: ArrayLike,
    target: str,
    include_outgoing: bool,
) -> tuple[pd.Series, dict[str, np.ndarray]] | None:
    labels = mule_labels(fold, target)
    n_mules = int(labels.sum())
    if n_mules == 0 or n_mules == len(labels):
        return None
    ranked = {
        aggregation: account_scores(
            fold, scores, labels.index, aggregation, include_outgoing
        ).to_numpy()
        for aggregation in AGGREGATIONS
    }
    return labels, ranked


def account_ranking_report(
    fold: pd.DataFrame,
    scores: ArrayLike,
    target: str = "isFraud",
    include_outgoing: bool = False,
) -> dict[str, Any] | None:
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
    inputs = _ranking_inputs(fold, scores, target, include_outgoing)
    if inputs is None:
        return None
    labels, ranked = inputs
    y = labels.to_numpy()
    n_mules = int(y.sum())
    report: dict[str, Any] = {
        "accounts": len(labels),
        "mule_accounts": n_mules,
        "mule_share": n_mules / len(labels),
    }
    for aggregation, account_score in ranked.items():
        report[aggregation] = {
            "pr_auc": pr_auc(y, account_score),
            "r_precision": r_precision(y, account_score),
        }
    return report


def first_transfer_steps(
    fold: pd.DataFrame, accounts: pd.Index, time_column: str = "step"
) -> pd.Series:
    """Step of the first transfer each account receives in the fold.

    Accounts that receive no transfer get NaN.
    """
    transfers = fold[fold["type"].astype(str) == TRANSFER]
    steps = transfers[time_column].groupby(transfers["nameDest"]).min()
    return steps.reindex(accounts).rename("first_transfer_step")


def account_ranking_intervals(
    fold: pd.DataFrame,
    scores: ArrayLike,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    target: str = "isFraud",
    include_outgoing: bool = False,
    time_column: str = "step",
) -> pd.DataFrame | None:
    """Block bootstrap of the account-level PR-AUC of each aggregation.

    Parameters
    ----------
    fold
        Transactions in PaySim layout, typically the test fold.
    scores
        Transaction scores aligned with ``fold``.
    n_resamples
        Number of bootstrap replicates.
    confidence
        Coverage of the percentile intervals, in (0, 1).
    seed
        Seed of the resampling generator.
    target
        Binary label column.
    include_outgoing
        Also pool the rows each account originates.
    time_column
        Step column; accounts are resampled by the step of their first
        received transfer.

    Returns
    -------
    pandas.DataFrame or None
        One row per aggregation with ``pr_auc``, its ``lower`` and ``upper``
        bounds, ``std_error``, and ``n_valid``, and for every aggregation but
        ``max`` the paired ``difference`` from ``max`` with its bounds
        (``difference_lower``, ``difference_upper``) and the share of
        replicates in which it is not positive (``share_not_positive``).
        ``None`` when the candidates hold no mule or no legitimate account.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    inputs = _ranking_inputs(fold, scores, target, include_outgoing)
    if inputs is None:
        return None
    labels, ranked = inputs
    y = labels.to_numpy()
    blocks = first_transfer_steps(fold, labels.index, time_column)
    codes, n_blocks = block_codes(blocks.to_numpy())
    multiplicities = resample_multiplicities(
        n_blocks, n_resamples, np.random.default_rng(seed)
    ).astype("float64")
    ones = np.ones(len(y))
    observed: dict[str, float] = {}
    replicates: dict[str, np.ndarray] = {}
    for aggregation, account_score in ranked.items():
        sorted_scores = _SortedScores.build(y, account_score)
        sorted_codes = codes[sorted_scores.order]
        observed[aggregation] = _weighted_ap(sorted_scores, ones)
        replicates[aggregation] = np.array(
            [_weighted_ap(sorted_scores, m[sorted_codes]) for m in multiplicities]
        )
    rows: dict[str, dict[str, float]] = {}
    for aggregation in AGGREGATIONS:
        interval = _interval(observed[aggregation], replicates[aggregation], confidence)
        row = {
            "pr_auc": interval.estimate,
            "lower": interval.lower,
            "upper": interval.upper,
            "std_error": interval.std_error,
            "n_valid": interval.n_valid,
        }
        if aggregation != "max":
            delta = replicates[aggregation] - replicates["max"]
            difference = _interval(
                observed[aggregation] - observed["max"], delta, confidence
            )
            valid = delta[np.isfinite(delta)]
            row |= {
                "difference": difference.estimate,
                "difference_lower": difference.lower,
                "difference_upper": difference.upper,
                "share_not_positive": (
                    float(np.mean(valid <= 0)) if len(valid) else math.nan
                ),
            }
        rows[aggregation] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "aggregation"
    return table


__all__ = [
    "AGGREGATIONS",
    "account_ranking_intervals",
    "account_ranking_report",
    "account_scores",
    "first_transfer_steps",
    "mule_labels",
    "r_precision",
]

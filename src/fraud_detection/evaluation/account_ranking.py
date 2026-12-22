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

None of these scores can follow funds along a chain of accounts. When a theft
is routed :math:`V \to I_1 \to \dots \to I_k \to M`, the first hop carries
the victim's balance pattern, which the model scores high, while the later
hops leave accounts without history and may score low. The propagated score
passes suspicion along the transfers in the direction of the funds. Every
account :math:`a` holds a suspicion :math:`u_a`, zero before the fold, and a
transfer :math:`i` from :math:`o` to :math:`d` at step :math:`t_i` carries

.. math::

    v_i = \max\bigl(s_i, \gamma \, u_o(t_i)\bigr), \qquad
    u_d \leftarrow \max(u_d, v_i),

with a decay :math:`\gamma \in [0, 1)`. Here :math:`u_o(t_i)` uses only the
transfers received by :math:`o` up to step :math:`t_i`, so suspicion moves
forward in time and a payment sent before the account was funded by a
flagged account takes nothing from it. The order of rows within a step is
not known, so transfers of the same step propagate among themselves over at
most :math:`H` hops, and across steps without a limit on the depth. An
account :math:`h` hops downstream of a transfer with score :math:`s` holds at
least :math:`\gamma^h s`. The account score is

.. math::

    S^{\mathrm{prop}}_a = \max\bigl(S^{\max}_a, u_a\bigr),

computed at the end of the fold, which equals :math:`S^{\max}_a` for
:math:`\gamma = 0`. The price of the propagation is that a legitimate account
paid by a falsely flagged one inherits part of its suspicion, so the
comparison with :math:`S^{\max}` on unedited logs measures this cost and the
comparison on routed logs measures the gain. Only transfers propagate, since
the funds of a cash-out leave the accounts of the log. With a cold start only
rows of the fold are used, so an account funded before the fold starts holds
no suspicion from that funding.

A warm start carries the suspicion left by the preceding fold, scored by the
same model, across the boundary. With :math:`u^{\mathrm{prev}}_a` the
suspicion of account :math:`a` at the end of the preceding fold, the
propagation on the evaluated fold starts from

.. math::

    u_a \leftarrow \gamma \, u^{\mathrm{prev}}_a,

so the boundary counts as one hop. With this discount :math:`\gamma = 0`
still gives :math:`S^{\max}`, and the suspicion an account received before
the fold enters its score at the weight of a downstream account rather than
at the weight of its own rows (:func:`carried_suspicion`,
:func:`warm_start_grid`). Mule labels remain those of the evaluated fold, so
an account that received a fraudulent transfer only before the fold is a
legitimate candidate, and the warm start pays for its carried suspicion.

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
from collections.abc import Sequence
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

AGGREGATIONS: tuple[str, ...] = ("max", "mean", "noisy_or", "propagated")
DEFAULT_DECAY = 0.8
# Column of the account-level PR-AUC of the propagated score at one decay
DECAY_COLUMN_PREFIX = "account_pr_auc_propagated_decay_"
DEFAULT_STEP_HOPS = 8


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


def _initial_suspicion(initial: pd.Series | None, names: pd.Index) -> np.ndarray:
    if initial is None:
        return np.zeros(len(names))
    values = initial.to_numpy(dtype="float64")
    if np.isnan(values).any() or ((values < 0) | (values > 1)).any():
        raise ValueError("Initial suspicion must be in [0, 1].")
    if not initial.index.is_unique:
        raise ValueError("Initial suspicion needs one value per account.")
    return initial.reindex(names).fillna(0.0).to_numpy(dtype="float64")


def transfer_suspicion(
    fold: pd.DataFrame,
    scores: ArrayLike,
    decay: float = DEFAULT_DECAY,
    step_hops: int = DEFAULT_STEP_HOPS,
    time_column: str = "step",
    initial: pd.Series | None = None,
) -> pd.Series:
    r"""Suspicion :math:`u_a` that each account receives along the transfers.

    Parameters
    ----------
    fold
        Transactions in PaySim layout.
    scores
        Score of each row of ``fold``, in ``[0, 1]``.
    decay
        Factor :math:`\gamma \in [0, 1)` applied at every hop.
    step_hops
        Hops :math:`H` that suspicion can travel among the transfers of one
        step, at least 1.
    time_column
        Step column. Without it, all rows are taken as one step.
    initial
        Suspicion held by accounts before the first step, in ``[0, 1]`` and
        indexed by account name, typically from :func:`carried_suspicion`.
        Accounts absent from it start at zero.

    Returns
    -------
    pandas.Series
        Suspicion indexed by every account that receives a transfer, sorted.
    """
    if not 0 <= decay < 1:
        raise ValueError("decay must be in [0, 1).")
    if step_hops < 1:
        raise ValueError("step_hops must be at least 1.")
    s = np.asarray(scores, dtype="float64")
    if s.shape != (len(fold),):
        raise ValueError("Provide one score per row of the fold.")
    if ((s < 0) | (s > 1)).any():
        raise ValueError("Propagation needs scores in [0, 1].")
    transfer = (fold["type"].astype(str) == TRANSFER).to_numpy()
    rows = fold.loc[transfer]
    steps = (
        rows[time_column].to_numpy()
        if time_column in rows.columns
        else np.zeros(len(rows), dtype="int64")
    )
    codes, names = pd.factorize(
        np.concatenate(
            [
                rows["nameOrig"].to_numpy(dtype=object),
                rows["nameDest"].to_numpy(dtype=object),
            ]
        )
    )
    orig, dest = codes[: len(rows)], codes[len(rows) :]
    own = s[transfer]
    held = _initial_suspicion(initial, names)
    order = np.argsort(steps, kind="stable")
    bounds = np.flatnonzero(np.diff(steps[order])) + 1
    for block in np.split(order, bounds):
        o, d, base = orig[block], dest[block], own[block]
        for _ in range(step_hops):
            carried = np.maximum(base, decay * held[o])
            before = held[d].copy()
            np.maximum.at(held, d, carried)
            if np.array_equal(before, held[d]):
                break
    received = np.unique(dest)
    result = pd.Series(held[received], index=pd.Index(names[received], name="account"))
    return result.sort_index().rename("suspicion")


def account_scores(
    fold: pd.DataFrame,
    scores: ArrayLike,
    accounts: pd.Index,
    aggregation: str = "max",
    include_outgoing: bool = False,
    time_column: str = "step",
    decay: float = DEFAULT_DECAY,
    initial: pd.Series | None = None,
) -> pd.Series:
    r"""Aggregate transaction scores into one score per account.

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
    time_column
        Step column, used by the ``propagated`` aggregation, which takes the
        maximum with the suspicion of :func:`transfer_suspicion` at its
        default hops.
    decay
        Decay :math:`\gamma` of the ``propagated`` aggregation.
    initial
        Starting suspicion of the ``propagated`` aggregation (warm start);
        ``None`` starts every account at zero.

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
    if aggregation == "propagated":
        held = transfer_suspicion(
            fold, s, decay, time_column=time_column, initial=initial
        )
        top = grouped.max()
        result = np.fmax(top, held.reindex(top.index))
    elif aggregation == "max":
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
    time_column: str = "step",
) -> tuple[pd.Series, dict[str, np.ndarray]] | None:
    labels = mule_labels(fold, target)
    n_mules = int(labels.sum())
    if n_mules == 0 or n_mules == len(labels):
        return None
    ranked = {
        aggregation: account_scores(
            fold, scores, labels.index, aggregation, include_outgoing, time_column
        ).to_numpy()
        for aggregation in AGGREGATIONS
    }
    return labels, ranked


def account_ranking_report(
    fold: pd.DataFrame,
    scores: ArrayLike,
    target: str = "isFraud",
    include_outgoing: bool = False,
    time_column: str = "step",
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
    time_column
        Step column of the propagated score.

    Returns
    -------
    dict or None
        ``accounts``, ``mule_accounts``, ``mule_share``, and per aggregation
        a dict with ``pr_auc`` and ``r_precision``. ``None`` when the
        candidates hold no mule or no legitimate account.
    """
    inputs = _ranking_inputs(fold, scores, target, include_outgoing, time_column)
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


def decay_values(decays: Sequence[float] = ()) -> tuple[float, ...]:
    """Sorted decays with 0 (the maximum) and :data:`DEFAULT_DECAY` added."""
    values = {0.0, DEFAULT_DECAY, *map(float, decays)}
    if any(not 0 <= value < 1 for value in values):
        raise ValueError("Decays must be in [0, 1).")
    return tuple(sorted(values))


def decay_grid(
    fold: pd.DataFrame,
    scores: ArrayLike,
    decays: Sequence[float] = (),
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.DataFrame | None:
    r"""Account-level PR-AUC and R-precision of the propagated score per decay.

    Parameters
    ----------
    fold
        Transactions in PaySim layout, typically the test fold.
    scores
        Transaction scores aligned with ``fold``, in ``[0, 1]``.
    decays
        Decays :math:`\gamma` to evaluate, completed by :func:`decay_values`,
        so the maximum (:math:`\gamma = 0`) and the default are always rows.
    target
        Binary label column.
    time_column
        Step column.

    Returns
    -------
    pandas.DataFrame or None
        ``pr_auc`` and ``r_precision`` indexed by ``decay``. ``None`` when the
        candidates hold no mule or no legitimate account.
    """
    grid = decay_values(decays)
    labels = mule_labels(fold, target)
    y = labels.to_numpy()
    if y.sum() in (0, len(y)):
        return None
    rows = {}
    for decay in grid:
        ranked = account_scores(
            fold, scores, labels.index, "propagated", False, time_column, decay
        ).to_numpy()
        rows[decay] = {
            "pr_auc": pr_auc(y, ranked),
            "r_precision": r_precision(y, ranked),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "decay"
    return table


def carried_suspicion(
    previous: pd.DataFrame,
    previous_scores: ArrayLike,
    decay: float = DEFAULT_DECAY,
    step_hops: int = DEFAULT_STEP_HOPS,
    time_column: str = "step",
) -> pd.Series:
    r"""Suspicion carried from the preceding fold into the evaluated fold.

    Parameters
    ----------
    previous
        Transactions of the preceding fold in PaySim layout.
    previous_scores
        Scores of ``previous`` from the model that scores the evaluated fold,
        in ``[0, 1]``.
    decay
        Decay :math:`\gamma`, applied within ``previous`` and once more at
        the boundary.
    step_hops
        Hops within one step, as in :func:`transfer_suspicion`.
    time_column
        Step column.

    Returns
    -------
    pandas.Series
        :math:`\gamma \, u^{\mathrm{prev}}_a` indexed by every account that
        receives a transfer in ``previous``, sorted.
    """
    held = transfer_suspicion(previous, previous_scores, decay, step_hops, time_column)
    return (decay * held).rename("carried_suspicion")


def warm_start_grid(
    previous: pd.DataFrame,
    previous_scores: ArrayLike,
    fold: pd.DataFrame,
    scores: ArrayLike,
    decays: Sequence[float] = (),
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.DataFrame | None:
    r"""Propagated account score with a cold and a warm start, per decay.

    Parameters
    ----------
    previous
        Transactions of the fold that precedes ``fold``.
    previous_scores
        Scores of ``previous`` from the same model, in ``[0, 1]``.
    fold
        Transactions of the evaluated fold, typically the test fold.
    scores
        Scores of ``fold``, in ``[0, 1]``.
    decays
        Decays :math:`\gamma`, completed by :func:`decay_values`.
    target
        Binary label column.
    time_column
        Step column.

    Returns
    -------
    pandas.DataFrame or None
        Indexed by ``decay``: ``cold_pr_auc``, ``warm_pr_auc``, their
        ``pr_auc_difference`` (warm minus cold), ``cold_r_precision``,
        ``warm_r_precision``, and the candidates (``carried_accounts``) and
        mules (``carried_mules``) of ``fold`` that enter it with positive
        suspicion. ``None`` when the candidates hold no mule or no legitimate
        account.
    """
    labels = mule_labels(fold, target)
    y = labels.to_numpy()
    if y.sum() in (0, len(y)):
        return None
    rows = {}
    for decay in decay_values(decays):
        carried = carried_suspicion(
            previous, previous_scores, decay, time_column=time_column
        )
        start = carried.reindex(labels.index).fillna(0.0).to_numpy() > 0
        ranked = {
            name: account_scores(
                fold,
                scores,
                labels.index,
                "propagated",
                False,
                time_column,
                decay,
                initial,
            ).to_numpy()
            for name, initial in (("cold", None), ("warm", carried))
        }
        cold, warm = pr_auc(y, ranked["cold"]), pr_auc(y, ranked["warm"])
        rows[decay] = {
            "cold_pr_auc": cold,
            "warm_pr_auc": warm,
            "pr_auc_difference": warm - cold,
            "cold_r_precision": r_precision(y, ranked["cold"]),
            "warm_r_precision": r_precision(y, ranked["warm"]),
            "carried_accounts": int(start.sum()),
            "carried_mules": int((start & (y == 1)).sum()),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "decay"
    return table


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
    inputs = _ranking_inputs(fold, scores, target, include_outgoing, time_column)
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
    "DECAY_COLUMN_PREFIX",
    "account_ranking_intervals",
    "account_ranking_report",
    "account_scores",
    "carried_suspicion",
    "decay_grid",
    "decay_values",
    "first_transfer_steps",
    "mule_labels",
    "r_precision",
    "transfer_suspicion",
    "warm_start_grid",
]

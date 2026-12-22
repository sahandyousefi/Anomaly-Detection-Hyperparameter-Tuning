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

Spread splitting
    The :math:`k` parts of a transfer split as above are placed on
    :math:`s' = \min(s, k)` consecutive steps ending at the step :math:`t` of
    the transfer, part :math:`j \in \{0, \dots, k - 1\}` on step
    :math:`t - s' + 1 + \lfloor j s' / k \rfloor`, so every step carries at
    least one part and the paired cash-out still follows the full inflow.
    Steps before the first step of the test fold are replaced by that step, so
    no part leaves the fold. Parts on earlier steps are visible to the
    point-in-time features of the later parts and of the cash-out, which a
    split within one step is not; with :math:`s = 1` the edit equals amount
    splitting.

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

Spread splitting with a delayed cash-out
    The cash-outs paired with the fraudulent transfers are first delayed by
    :math:`d` steps as above, then the transfers are split into :math:`k`
    parts on :math:`s` steps as for spread splitting, so the inflow is spread
    out and the outflow follows later. The two edits act on different rows,
    and the strategies above are the special cases :math:`d = 0` and
    :math:`m = 1` (without a cap). The combination tests whether the
    features that recognise one edit still do so when the other is applied
    at the same time.

Mule chain
    Each fraudulent ``TRANSFER`` from victim :math:`V` to receiving account
    :math:`M` is replaced by :math:`k + 1` transfers of the same amount in
    the same step, :math:`V \to I_1 \to \dots \to I_k \to M`, through
    :math:`k` intermediate accounts that appear nowhere else in the log. The
    first hop keeps the victim's balance columns and the last hop keeps the
    receiving account's, so the ledger seen at both ends is unchanged; each
    intermediate account receives the amount from a zero balance and sends
    all of it on. Every hop is fraudulent and belongs to the event of the
    transfer it replaces, and the cash-out of :math:`M` is left unchanged.
    The intermediate accounts have no history, and a hop is invisible to the
    point-in-time features of the other hops of its step, so the test
    measures how far detection rests on the direct link between the victim
    and the account that cashes out. :math:`k = 0` leaves the log unchanged.

    Laundering through intermediate accounts usually takes several hours.
    The :math:`k + 1` hops can instead be placed on :math:`s` consecutive
    steps ending at the step :math:`t` of the transfer, with the placement
    of spread splitting (hop :math:`j` on step
    :math:`t - s' + 1 + \lfloor j s' / (k + 1) \rfloor`,
    :math:`s' = \min(s, k + 1)`), so the last hop and the cash-out stay at
    :math:`t`. Each intermediate account then receives the funds before it
    sends them on, and the point-in-time features of its outgoing hop see
    the inflow, which a chain within one step hides.

Shared mule
    Thefts are often collected by one account. The fraudulent transfers of
    the test fold are ordered by step and cut into groups of :math:`q`
    consecutive thefts, the last group possibly smaller. Every transfer of a
    group is sent to the receiving account of its first theft, and the
    paired cash-outs are made by that account. Steps, amounts, and balance
    columns are unchanged, so only the account names move, and :math:`q = 1`
    leaves the log unchanged. A shared account builds up a history that the
    point-in-time features of the later thefts see, so the test asks
    whether the detector and the account ranking
    (:mod:`fraud_detection.evaluation.account_ranking`) gain from it. A
    theft whose victim is the shared account keeps its own receiving
    account, which avoids a transfer from an account to itself. Every theft
    remains an event of its own.

Mule network
    Laundering networks combine the two patterns above. The fraudulent
    transfers are grouped as for the shared mule, and all :math:`q` thefts of
    a group are routed through the same :math:`k` intermediate accounts to
    the shared receiving account, :math:`V_j \to I_1 \to \dots \to I_k \to M`
    for :math:`j = 1, \dots, q`, with the hops of each theft on :math:`s`
    consecutive steps as for the mule chain. :math:`q = 1` gives the mule
    chain and :math:`k = 0` the shared mule. The fan-in moves to the first
    intermediate account: :math:`I_1` receives from :math:`q` victims,
    whereas every later account, :math:`M` included, receives all its funds
    from one sender. A theft that keeps its own receiving account keeps a
    chain of its own as well. The balance columns of the intermediate
    accounts are those of the mule chain, which assumes that each theft is
    passed on in full before the next one arrives, also when the hops of two
    thefts overlap in time.

    A network can also split and merge. With :math:`r` parallel chains, every
    theft is first split into :math:`r` equal parts as for amount splitting,
    and part :math:`j` goes through the chain
    :math:`I_{1,j} \to \dots \to I_{k,j}`, all of which end at :math:`M`. The
    chains are shared by the thefts of a group, and the hops of every part are
    placed on :math:`s` consecutive steps. Amounts are lower by a factor of
    :math:`r` on every hop, the victim pays :math:`r` accounts instead of one,
    and :math:`M` receives from up to :math:`r` senders, so part of the fan-in
    is visible again where the funds leave the network. The cost to the
    fraudster is :math:`r k` intermediate accounts per group. :math:`r = 1` is
    the network above, and :math:`k = 0` splits the transfers within their step.

    Equal parts are themselves a pattern: the first hops of a theft carry the
    same amount. The parts can instead follow shares :math:`(p_1, \dots, p_r)`
    drawn per theft from a symmetric Dirichlet distribution with concentration
    :math:`\alpha`. Each share has mean :math:`1 / r` and coefficient of
    variation :math:`\sqrt{(r - 1) / (r \alpha + 1)}`, so equal parts are the
    limit :math:`\alpha \to \infty`, :math:`\alpha = 1` is uniform over all
    splits, and for small :math:`\alpha` one chain carries almost the whole
    amount and the others serve as decoys. Every part is at least 0.01.

    Chains of equal length are a pattern as well: every part of a theft
    arrives at :math:`M` after the same number of hops. With a spread
    :math:`d`, the number of intermediate accounts of each chain of a network
    is drawn uniformly from :math:`\{k, k + 1, \dots, k + d\}`, once per
    chain, so all thefts of a group still share the accounts of a chain. The
    expected cost is :math:`r (k + d / 2)` intermediate accounts per group,
    and :math:`d = 0` gives chains of equal length. Parts that reach :math:`M`
    over chains of different lengths are placed on different numbers of
    steps when :math:`s` exceeds the shorter chain, since the steps of a chain
    are capped at its number of hops.

Best response
    The strategies above give every fraud event the same edit, which
    describes a fraudster with a fixed strategy. A fraudster who can probe
    the detector picks, for each theft, the cheapest edit that avoids an
    alert. Given a budget :math:`B` of edits :math:`(m, s, d)` of spread
    splitting with a delayed cash-out, ordered lexicographically by the
    number of parts :math:`m`, then the delay :math:`d`, then the number of
    steps :math:`s`, and the detection indicator :math:`D_e(b)` of event
    :math:`e` in the log where every event takes edit :math:`b`, the best
    response of event :math:`e` is the first :math:`b \in B` with
    :math:`D_e(b) = 0`, and

    .. math::

        \mathrm{recall}_{BR} = \frac{1}{|E|} \sum_{e \in E}
            \min_{b \in B} D_e(b)

    is the share of events that no edit in the budget hides. Reading
    :math:`D_e(b)` from a log in which all events take the same edit assumes
    that the detection of one event does not depend on the edits of the
    others, which holds when events share no account and the window
    aggregates do not cross events. The order of costs is a modelling
    choice: more parts mean more transactions to arrange, and a delay leaves
    the stolen funds exposed for longer.

Best response over routings
    The routing of the mule-network strategy is chosen by the organiser of a
    group of :math:`q` thefts, since the thefts of a group share their
    intermediate and receiving accounts. Given a budget :math:`B` of routings
    :math:`b = (k, s, r)`, ordered by the number of intermediate accounts
    :math:`r k`, then the number of chains :math:`r`, then the number of steps
    :math:`s`, and the number :math:`N_g(b)` of detected events of group
    :math:`g` in the log where every group takes routing :math:`b`, the
    organiser picks

    .. math::

        b_g^\ast = \operatorname*{arg\,min}_{b \in B} N_g(b),

    the first minimiser in the cost order. When some routing hides the whole
    group, :math:`b_g^\ast` is the cheapest such routing; otherwise it is the
    routing that exposes the fewest thefts. The group recall is the share of
    groups with :math:`N_g(b_g^\ast) > 0`, and the event recall under the best
    response is :math:`\sum_g N_g(b_g^\ast) / |E|` over the events :math:`E` of
    the routed transfers. Reading :math:`N_g(b)` from a log in which all groups
    take the same routing assumes that groups do not affect each other's
    detection, which holds for the network accounts, since each group has its
    own, but not exactly for the victims' histories and the window aggregates.

All strategies are evaluated per fraud event, defined as a fraudulent
transfer together with the cash-out of its receiving account in the same step
of the unedited log (:mod:`fraud_detection.evaluation.events`): an event is
detected when at least one of its rows in the test fold is flagged. Splitting
changes the number of fraudulent rows, so row-level recall is not comparable
across its settings. The stress tests assume that the rest of the traffic
does not react to the evasion and that the victim's balance and the stolen
amount are unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.data.split import StepBoundaries
from fraud_detection.evaluation.events import (
    CASH_OUT,
    TRANSFER,
    detected_events,
    event_detection,
    fraud_events,
)
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import apply_threshold
from fraud_detection.models.base import FraudModel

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
    chain
        Number of the parallel chain of every row, when a transfer was split
        over several chains. Rows with the same source label and chain are
        consecutive hops. ``None`` when every transfer has one chain.
    """

    log: pd.DataFrame
    source: pd.Index
    chain: np.ndarray | None = None


def unchanged(df: pd.DataFrame) -> PerturbedLog:
    """Wrap an unedited log, used as the reference setting."""
    return PerturbedLog(df.reset_index(drop=True), df.index.copy())


def _per_label(
    value: int | pd.Series, labels: pd.Index, name: str, minimum: int = 1
) -> np.ndarray:
    """Value of a per-row setting for each label, from a scalar or a Series."""
    bound = f"{name} must be at least {minimum}."
    if not isinstance(value, pd.Series):
        if value < minimum:
            raise ValueError(bound)
        return np.full(len(labels), value, dtype="int64")
    if not value.index.is_unique:
        raise ValueError(f"The index of {name} must be unique.")
    if len(value) and value.min() < minimum:
        raise ValueError(bound)
    missing = labels.difference(value.index)
    if len(missing):
        raise ValueError(f"{name} has no value for {len(missing)} selected rows.")
    return value.reindex(labels).to_numpy(dtype="int64")


def _part_counts(
    amounts: np.ndarray, n_parts: np.ndarray, cap: float | None
) -> np.ndarray:
    counts = n_parts.astype("int64", copy=True)
    if cap is not None:
        needed = np.ceil(amounts / cap).astype("int64")
        counts = np.maximum(counts, needed)
    return counts


def split_transfers(
    df: pd.DataFrame,
    rows: pd.Index | Sequence[Any],
    n_parts: int | pd.Series,
    cap: float | None = None,
    shares: np.ndarray | None = None,
) -> PerturbedLog:
    """Replace each selected transfer by several smaller transfers.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    rows
        Index labels of the transfers to split.
    n_parts
        Minimum number of parts per transfer, at least 1: one value for all
        transfers, or a Series indexed by the labels of ``rows``.
    cap
        Largest amount of a part. When given, a transfer is split into as
        many parts as needed to respect it, and at least ``n_parts``.
    shares
        Share of the amount in each part, with one row per selected transfer
        in log order, ``n_parts`` columns, and rows that sum to one. The parts
        are equal when ``None``. Cannot be combined with ``cap``.

    Returns
    -------
    PerturbedLog
        Log with the parts in place of each selected transfer. Unselected
        rows are unchanged.
    """
    if cap is not None and not cap > 0:
        raise ValueError("cap must be positive.")
    selected = df.index.isin(pd.Index(rows))
    if (df.loc[selected, "type"].astype(str) != TRANSFER).any():
        raise ValueError("Only TRANSFER rows can be split.")
    minimum = _per_label(n_parts, df.index[selected], "n_parts")

    amounts = df["amount"].to_numpy(dtype="float64")
    counts = np.ones(len(df), dtype="int64")
    counts[selected] = _part_counts(amounts[selected], minimum, cap)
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
    if shares is not None:
        if cap is not None or (minimum != np.shape(shares)[-1]).any():
            raise ValueError("shares need one column per part and no cap.")
        cuts = _cut_points(amounts[selected], np.asarray(shares, dtype="float64"))
        before[selected[take]] = cuts[:, :-1].ravel()
        piece[selected[take]] = np.round(np.diff(cuts, axis=1), 2).ravel()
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


def _cut_points(amounts: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Cumulative amounts, from zero to the total, of parts with given shares."""
    if len(shares) != len(amounts):
        raise ValueError("shares need one row per selected transfer.")
    if (shares < 0).any() or not np.allclose(shares.sum(axis=1), 1.0):
        raise ValueError("shares must be non-negative and sum to one per transfer.")
    n_parts = shares.shape[1]
    # One cent per part is set aside, so that no part is empty
    floor = np.minimum(0.01, amounts / n_parts)[:, None] * np.arange(n_parts + 1)
    free = (amounts - floor[:, -1])[:, None]
    inner = np.cumsum(shares, axis=1)[:, :-1] * free
    cuts = np.round(np.c_[np.zeros(len(amounts)), inner, free] + floor, 2)
    cuts[:, -1] = amounts
    return cuts


def dirichlet_shares(
    n_transfers: int, n_parts: int, concentration: float, seed: int = 0
) -> np.ndarray | None:
    """Random shares of the parts of each transfer, for :func:`split_transfers`.

    Parameters
    ----------
    n_transfers, n_parts
        Shape of the result.
    concentration
        Parameter of the symmetric Dirichlet distribution, positive. Infinity
        stands for equal parts.
    seed
        Seed of the generator.

    Returns
    -------
    numpy.ndarray or None
        One row of shares per transfer, or ``None`` for equal parts.
    """
    if not concentration > 0:
        raise ValueError("concentration must be positive.")
    if np.isinf(concentration):
        return None
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(n_parts, concentration), size=n_transfers)


MULE_PREFIX = "CMULE"


def mule_account(label: Any, hop: int) -> str:
    """Name of the ``hop``-th intermediate account of the transfer ``label``.

    Names start with ``C`` like PaySim customer accounts, and the underscore
    keeps them distinct from every name in the simulator's log.
    """
    return f"{MULE_PREFIX}{label}_{hop}"


def route_through_mules(
    df: pd.DataFrame,
    rows: pd.Index | Sequence[Any],
    n_hops: int | pd.Series,
    chains: pd.Series | None = None,
) -> PerturbedLog:
    """Route each selected transfer through a chain of intermediate accounts.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    rows
        Index labels of the transfers to route.
    n_hops
        Number of intermediate accounts :math:`k`, at least 0: one value for
        all transfers, or a Series indexed by the labels of ``rows``.
    chains
        Label that names the intermediate accounts of each transfer, indexed
        by the labels of ``rows``; transfers with the same value share their
        accounts. Each transfer has a chain of its own when ``None``.

    Returns
    -------
    PerturbedLog
        Log with :math:`k + 1` hops in place of each selected transfer, in
        chain order and sharing its source label. Unselected rows are
        unchanged. :func:`spread_parts` places the hops of each chain on
        consecutive steps, as :func:`route_and_spread` does.
    """
    selected = df.index.isin(pd.Index(rows))
    if (df.loc[selected, "type"].astype(str) != TRANSFER).any():
        raise ValueError("Only TRANSFER rows can be routed through mules.")
    hops = np.zeros(len(df), dtype="int64")
    hops[selected] = _per_label(n_hops, df.index[selected], "n_hops", minimum=0)
    counts = hops + 1
    take = np.repeat(np.arange(len(df)), counts)
    log = df.iloc[take].reset_index(drop=True)
    source = df.index[take]

    starts = np.repeat(np.cumsum(counts) - counts, counts)
    hop = np.arange(len(take)) - starts
    k = hops[take]
    amount = log["amount"].to_numpy(dtype="float64")
    sends = (k > 0) & (hop > 0)
    receives = (k > 0) & (hop < k)
    labels = source.to_numpy()
    if chains is not None:
        routed = k > 0
        if not np.isin(labels[routed], chains.index).all():
            raise ValueError("chains must have a value for every selected row.")
        # Mapping only the routed rows keeps integer labels free of NaN
        labels = labels.astype(object)
        labels[routed] = chains.loc[labels[routed]].to_numpy()
    if sends.any():
        log.loc[sends, "nameOrig"] = [
            mule_account(label, j)
            for label, j in zip(labels[sends], hop[sends], strict=True)
        ]
        log.loc[sends, "oldbalanceOrg"] = amount[sends]
        log.loc[sends, "newbalanceOrig"] = 0.0
    if receives.any():
        log.loc[receives, "nameDest"] = [
            mule_account(label, j + 1)
            for label, j in zip(labels[receives], hop[receives], strict=True)
        ]
        log.loc[receives, "oldbalanceDest"] = 0.0
        log.loc[receives, "newbalanceDest"] = amount[receives]
    return PerturbedLog(log, source)


def _sequences(perturbed: PerturbedLog) -> pd.api.typing.SeriesGroupBy:
    """Rows grouped into the parts or hops that replace one transfer in order."""
    chain = perturbed.chain
    chain = np.zeros(len(perturbed.log), dtype="int64") if chain is None else chain
    rows = pd.Series(np.arange(len(perturbed.log)))
    return rows.groupby([perturbed.source.to_numpy(), chain], sort=False)


def sequence_lengths(perturbed: PerturbedLog) -> pd.Series:
    """Parts of each split transfer, or hops of each of its chains, by label."""
    return _sequences(perturbed).size().groupby(level=0, sort=False).max()


def spread_parts(
    perturbed: PerturbedLog,
    n_steps: int | pd.Series,
    first_step: int | None = None,
    time_column: str = "step",
) -> PerturbedLog:
    """Place the parts of each split transfer on consecutive earlier steps.

    Parameters
    ----------
    perturbed
        Output of :func:`split_transfers` or of a routing function; rows
        that share a source label and a chain are the parts or hops of one
        transfer, in order.
    n_steps
        Number of consecutive steps the parts occupy, at least 1; capped at
        the number of parts of each transfer. One value for all transfers,
        or a Series indexed by source label with a value for every split
        transfer.
    first_step
        Earliest step a part may take; defaults to the first step of the
        log. Parts that would precede it are placed on it.
    time_column
        Step column.

    Returns
    -------
    PerturbedLog
        Log re-sorted by step (stable), with only the step of the parts
        changed. The last part of every transfer keeps the original step.
    """
    log = perturbed.log
    groups = _sequences(perturbed)
    part = groups.cumcount().to_numpy()
    k = groups.transform("size").to_numpy()
    per_row = np.ones(len(log), dtype="int64")
    split = k > 1
    per_row[split] = _per_label(n_steps, perturbed.source[split], "n_steps")
    spread = np.minimum(per_row, k)
    steps = log[time_column].to_numpy().copy()
    limit = int(steps.min()) if first_step is None else first_step
    offset = spread - 1 - (part * spread) // k
    steps = np.where(k > 1, np.maximum(steps - offset, np.minimum(steps, limit)), steps)
    order = np.argsort(steps, kind="stable")
    edited = log.iloc[order].reset_index(drop=True)
    edited[time_column] = steps[order].astype(log[time_column].dtype)
    chain = None if perturbed.chain is None else perturbed.chain[order]
    return PerturbedLog(edited, perturbed.source[order], chain)


def route_and_spread(
    df: pd.DataFrame,
    rows: pd.Index | Sequence[Any],
    n_hops: int | pd.Series,
    n_steps: int | pd.Series = 1,
    first_step: int | None = None,
    time_column: str = "step",
) -> PerturbedLog:
    """Route transfers through mule chains whose hops span consecutive steps.

    Parameters
    ----------
    df, rows, n_hops
        As for :func:`route_through_mules`.
    n_steps
        Number of consecutive steps the :math:`k + 1` hops occupy, at least
        1, capped at the number of hops; one value for all transfers, or a
        Series indexed by the labels of ``rows``.
    first_step, time_column
        As for :func:`spread_parts`.

    Returns
    -------
    PerturbedLog
        Log sorted by step (stable), with the last hop of every chain on the
        step of its transfer and the earlier hops on earlier steps.
    """
    routed = route_through_mules(df, rows, n_hops)
    return spread_parts(routed, n_steps, first_step, time_column)


def share_receiving_accounts(
    df: pd.DataFrame,
    transfers: pd.Index | Sequence[Any],
    n_thefts: int,
    target: str = "isFraud",
    time_column: str = "step",
) -> PerturbedLog:
    """Collect groups of consecutive thefts in one receiving account each.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    transfers
        Index labels of the fraudulent transfers to regroup.
    n_thefts
        Number of thefts :math:`q` per receiving account, at least 1. Groups
        are formed in order of step, then row.
    target
        Binary label column.
    time_column
        Step column.

    Returns
    -------
    PerturbedLog
        Log in the original row order, with the destination of the transfers
        and the originator of their paired cash-outs replaced by the
        receiving account of the first theft of the group.
    """
    if n_thefts < 1:
        raise ValueError("n_thefts must be at least 1.")
    selected = np.flatnonzero(df.index.isin(pd.Index(transfers)))
    if (df["type"].iloc[selected].astype(str) != TRANSFER).any():
        raise ValueError("Only TRANSFER rows have a receiving account to share.")
    steps = df[time_column].to_numpy()[selected]
    ordered = selected[np.argsort(steps, kind="stable")]
    orig = df["nameOrig"].to_numpy(dtype=object, copy=True)
    dest = df["nameDest"].to_numpy(dtype=object, copy=True)
    leader = ordered[np.arange(len(ordered)) // n_thefts * n_thefts]
    shared = dest[leader]
    moved = (orig[ordered] != shared) & (dest[ordered] != shared)
    rows, accounts = ordered[moved], shared[moved]

    events = fraud_events(df, target, time_column).to_numpy()
    account_of = pd.Series(accounts, index=events[rows], dtype=object)
    types = df["type"].astype(str).to_numpy()
    paired = np.flatnonzero((types == CASH_OUT) & np.isin(events, events[rows]))
    dest[rows] = accounts
    orig[paired] = account_of.loc[events[paired]].to_numpy()
    log = df.reset_index(drop=True)
    log["nameOrig"] = pd.Series(orig).astype(df["nameOrig"].dtype)
    log["nameDest"] = pd.Series(dest).astype(df["nameDest"].dtype)
    return PerturbedLog(log, df.index.copy())


def route_through_network(
    df: pd.DataFrame,
    transfers: pd.Index | Sequence[Any],
    n_thefts: int,
    n_hops: int,
    target: str = "isFraud",
    time_column: str = "step",
    n_chains: int = 1,
    concentration: float = np.inf,
    seed: int = 0,
    hop_spread: int = 0,
) -> PerturbedLog:
    r"""Route groups of thefts through shared chains to one receiving account.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    transfers
        Index labels of the fraudulent transfers to route.
    n_thefts
        Number of thefts :math:`q` per network, at least 1, grouped as in
        :func:`share_receiving_accounts`.
    n_hops
        Number of intermediate accounts :math:`k` per chain, shared by the
        thefts of a network, at least 0.
    target
        Binary label column.
    time_column
        Step column.
    n_chains
        Number of parallel chains :math:`r` of a network, at least 1. Every
        transfer is split into as many parts, one per chain.
    concentration
        Dirichlet concentration of the shares of the parts (see
        :func:`dirichlet_shares`); infinity gives equal parts.
    seed
        Seed of the shares. With the same seed, a theft keeps its shares under
        every number of thefts and hops.
    hop_spread
        Spread :math:`d \ge 0` of the number of intermediate accounts: each
        chain draws its length uniformly from :math:`\{k, \dots, k + d\}`
        (see :func:`chain_lengths`).

    Returns
    -------
    PerturbedLog
        Log with :math:`r (k + 1)` rows (more under a spread) in place of each
        transfer, all in the step of the transfer and ordered by chain, then
        hop. The intermediate accounts are named after the first theft that
        uses the receiving account. Pass the result to :func:`spread_parts` to
        place the hops of every chain on consecutive steps.
    """
    if n_chains < 1:
        raise ValueError("n_chains must be at least 1.")
    if n_hops < 0 or hop_spread < 0:
        raise ValueError("n_hops and hop_spread must be non-negative.")
    shared = share_receiving_accounts(df, transfers, n_thefts, target, time_column)
    log = shared.log.set_axis(shared.source)
    selected = log.loc[log.index.isin(pd.Index(transfers))]
    ordered = selected.sort_values(time_column, kind="stable")
    # Within a group, thefts that reach the same account use the same chain
    group = np.arange(len(ordered)) // n_thefts
    labels = pd.Series(ordered.index, index=ordered.index)
    chains = labels.groupby([group, ordered["nameDest"].astype(str)]).transform("first")
    shares = dirichlet_shares(len(ordered), n_chains, concentration, seed)
    split = split_transfers(log, ordered.index, n_chains, shares=shares)
    parts = np.flatnonzero(split.source.isin(ordered.index))
    chain = np.zeros(len(split.log), dtype="int64")
    chain[parts] = pd.Series(parts).groupby(split.source[parts]).cumcount()
    names = [
        f"{label}P{j}" if j else label
        for label, j in zip(chains.loc[split.source[parts]], chain[parts], strict=True)
    ]
    names = pd.Series(names, index=parts, dtype=object)
    lengths = chain_lengths(names, n_hops, hop_spread, seed)
    routed = route_through_mules(split.log, parts, lengths, names)
    return PerturbedLog(routed.log, split.source[routed.source], chain[routed.source])


def chain_lengths(
    chains: pd.Series, n_hops: int, hop_spread: int = 0, seed: int = 0
) -> pd.Series:
    r"""Number of intermediate accounts of the chain of every routed part.

    Parameters
    ----------
    chains
        Name of the chain of every part; parts with the same name share their
        accounts and therefore their length.
    n_hops
        Shortest length :math:`k`.
    hop_spread
        Spread :math:`d`; every chain draws its length uniformly from
        :math:`\{k, \dots, k + d\}`.
    seed
        Seed of the draws, made per chain in order of first appearance.

    Returns
    -------
    pandas.Series
        Integer length indexed like ``chains``.
    """
    if hop_spread == 0:
        return pd.Series(n_hops, index=chains.index, dtype="int64")
    codes, unique = pd.factorize(chains)
    # A generator of its own keeps the Dirichlet shares of the seed unchanged
    rng = np.random.default_rng([seed, 1])
    drawn = n_hops + rng.integers(0, hop_spread + 1, size=len(unique))
    return pd.Series(drawn[codes], index=chains.index, dtype="int64")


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


def cash_out_delays(
    df: pd.DataFrame,
    delays: pd.Series,
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.Series:
    """Carry a delay given per fraudulent transfer over to its paired cash-out.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    delays
        Delay in steps indexed by the labels of fraudulent transfers.
    target
        Binary label column.
    time_column
        Step column.

    Returns
    -------
    pandas.Series
        Delay indexed by the labels of the cash-outs paired with the given
        transfers (:func:`paired_cash_outs`); transfers without a cash-out
        in the same step contribute nothing.
    """
    events = fraud_events(df, target, time_column)
    by_event = pd.Series(delays.to_numpy(), index=events.loc[delays.index].to_numpy())
    cash_outs = paired_cash_outs(df, delays.index, target, time_column)
    return pd.Series(
        by_event.loc[events.loc[cash_outs].to_numpy()].to_numpy(),
        index=cash_outs,
        dtype="int64",
    )


def delay_cash_outs(
    df: pd.DataFrame,
    rows: pd.Index | Sequence[Any],
    delay: int | pd.Series,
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
        Number of steps added, at least 0: one value for all rows, or a
        Series indexed by the labels of ``rows``, such as the output of
        :func:`cash_out_delays`.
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
    selected = df.index.isin(pd.Index(rows))
    if (df.loc[selected, "type"].astype(str) != CASH_OUT).any():
        raise ValueError("Only CASH_OUT rows can be delayed.")
    added = _per_label(delay, df.index[selected], "delay", minimum=0)
    steps = df[time_column].to_numpy().copy()
    limit = int(steps.max()) if last_step is None else last_step
    moved = steps[selected]
    # A row already past the limit is left where it is rather than moved back
    steps[selected] = np.maximum(moved, np.minimum(moved + added, limit))
    order = np.argsort(steps, kind="stable")
    log = df.iloc[order].reset_index(drop=True)
    log[time_column] = steps[order].astype(df[time_column].dtype)
    return PerturbedLog(log, df.index[order])


def spread_and_delay(
    df: pd.DataFrame,
    transfers: pd.Index | Sequence[Any],
    n_parts: int | pd.Series,
    n_steps: int | pd.Series,
    delay: int | pd.Series,
    cap: float | None = None,
    first_step: int | None = None,
    last_step: int | None = None,
    target: str = "isFraud",
    time_column: str = "step",
) -> PerturbedLog:
    """Delay the paired cash-outs, then split and spread the transfers.

    Parameters
    ----------
    df
        Transactions in PaySim layout.
    transfers
        Index labels of the fraudulent transfers to edit; their paired
        cash-outs (:func:`paired_cash_outs`) are delayed.
    n_parts, cap
        As for :func:`split_transfers`.
    n_steps, first_step
        As for :func:`spread_parts`.
    delay, last_step
        As for :func:`delay_cash_outs`; a Series is indexed by the labels of
        the paired cash-outs.
    target
        Binary label column.
    time_column
        Step column.

    Returns
    -------
    PerturbedLog
        Edited log sorted by step, with source labels of ``df``.
    """
    transfers = pd.Index(transfers)
    cash_outs = paired_cash_outs(df, transfers, target, time_column)
    delayed = delay_cash_outs(df, cash_outs, delay, last_step, time_column)
    relabelled = delayed.log.set_axis(delayed.source)
    split = split_transfers(relabelled, transfers, n_parts, cap)
    return spread_parts(split, n_steps, first_step, time_column)


def fraud_transfers_between(
    df: pd.DataFrame,
    first_step: int,
    last_step: int,
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.Index:
    """Index labels of the fraudulent transfers in an inclusive step range."""
    steps = df[time_column].to_numpy()
    mask = (
        (df[target].to_numpy() == 1)
        & (df["type"].astype(str).to_numpy() == TRANSFER)
        & (steps >= first_step)
        & (steps <= last_step)
    )
    return df.index[mask]


def fraud_transfers_in(
    df: pd.DataFrame,
    bounds: StepBoundaries,
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.Index:
    """Index labels of the fraudulent transfers in the test fold of ``bounds``."""
    return fraud_transfers_between(
        df, bounds.test_start, bounds.test_end, target, time_column
    )


def _score_test_fold(
    model: FraudModel,
    threshold: float,
    perturbed: PerturbedLog,
    bounds: StepBoundaries,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    features: Sequence[str],
    time_column: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    table = build(perturbed.log)
    steps = table[time_column].to_numpy()
    test = (steps >= bounds.test_start) & (steps <= bounds.test_end)
    fold = table.loc[test]
    scores = np.asarray(model.predict_scores(fold[list(features)]))
    return fold, test, scores, apply_threshold(scores, threshold)


def _setting_summary(
    fold: pd.DataFrame,
    scores: np.ndarray,
    decisions: np.ndarray,
    event_ids: np.ndarray,
    target: str,
) -> dict[str, float]:
    y = fold[target].to_numpy()
    types = fold["type"].astype(str).to_numpy()
    fraud_transfer = (y == 1) & (types == TRANSFER)
    flagged = decisions.astype(bool)
    tp = int((flagged & (y == 1)).sum())
    alerts = int(flagged.sum())
    return {
        "test_rows": len(fold),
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
        **event_detection(event_ids, decisions, types),
    }


def evaluate_with_detections(
    model: FraudModel,
    threshold: float,
    logs: Mapping[Any, PerturbedLog],
    events: pd.Series,
    bounds: StepBoundaries,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    features: Sequence[str],
    target: str = "isFraud",
    time_column: str = "step",
    extra: Callable[[pd.DataFrame, np.ndarray], Mapping[str, float]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every edited log and keep the detection of each event.

    Parameters are those of :func:`evaluate_perturbations`, and ``extra``, an
    optional function of the edited test fold and its scores whose results
    are added to the row of the setting.

    Returns
    -------
    tuple
        The table of :func:`evaluate_perturbations`, and a boolean frame
        indexed by event id with one column per setting, True when the event
        has a flagged row in the test fold of that setting's log. Events
        without a row in the test fold of a log count as not detected there.
    """
    rows: dict[Any, dict[str, float]] = {}
    detected: dict[Any, pd.Series] = {}
    for key, perturbed in logs.items():
        fold, test, scores, decisions = _score_test_fold(
            model, threshold, perturbed, bounds, build, features, time_column
        )
        event_ids = events.reindex(perturbed.source[test]).to_numpy()
        rows[key] = _setting_summary(fold, scores, decisions, event_ids, target)
        if extra is not None:
            rows[key].update(extra(fold, scores))
        detected[key] = detected_events(event_ids, decisions)
    table = pd.DataFrame.from_dict(rows, orient="index")
    ids = pd.Index([], dtype="int64")
    for series in detected.values():
        ids = ids.union(series.index)
    matrix = pd.DataFrame(
        np.column_stack(
            [s.reindex(ids, fill_value=False).to_numpy(bool) for s in detected.values()]
        )
        if detected
        else np.empty((0, 0), dtype=bool),
        index=pd.Index(ids, name="event"),
        columns=pd.Index(list(detected), tupleize_cols=False),
    )
    return table, matrix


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
    table, _ = evaluate_with_detections(
        model, threshold, logs, events, bounds, build, features, target, time_column
    )
    return table


Edit = tuple[int, int, int]


def edit_cost(edit: Edit) -> tuple[int, int, int]:
    """Sort key of an edit :math:`(m, s, d)`: parts, then delay, then steps."""
    m, s, d = edit
    return (m, d, s)


def best_response(
    detected: pd.DataFrame, cost: Callable[[Edit], Any] = edit_cost
) -> pd.Series:
    """Cheapest edit under which each event raises no alert.

    Parameters
    ----------
    detected
        Detection frame of :func:`evaluate_with_detections`, one column per
        edit of the budget.
    cost
        Sort key of an edit; the first edit in this order that evades is
        chosen.

    Returns
    -------
    pandas.Series
        Object Series indexed by event id holding the cheapest evading edit,
        or ``None`` when the event is detected under every edit.
    """
    if detected.shape[1] == 0:
        raise ValueError("The budget must contain at least one edit.")
    order = sorted(detected.columns, key=cost)
    evades = ~detected[order].to_numpy(dtype=bool)
    hidden = evades.any(axis=1)
    first = evades.argmax(axis=1)
    cheapest = [order[i] if h else None for i, h in zip(first, hidden, strict=True)]
    return pd.Series(cheapest, index=detected.index, dtype=object, name="edit")


def best_response_summary(cheapest: pd.Series) -> dict[str, Any]:
    """Event recall under the best response and the cheapest-edit counts.

    Returns
    -------
    dict
        ``events``; ``detected_events``, those no edit in the budget hides;
        ``event_recall``, their share (NaN without events); and
        ``cheapest_edit``, the number of events per cheapest edit, in order
        of first appearance in the cost order.
    """
    hidden = cheapest.dropna()
    counts = hidden.value_counts(sort=False)
    ordered = sorted(counts.index, key=edit_cost) if len(counts) else []
    n_events = len(cheapest)
    detected = n_events - len(hidden)
    return {
        "events": n_events,
        "detected_events": detected,
        "event_recall": detected / n_events if n_events else math.nan,
        "cheapest_edit": {edit: int(counts[edit]) for edit in ordered},
    }


Routing = tuple[int, int, int]


def routing_cost(routing: Routing) -> tuple[int, int, int]:
    """Sort key of a routing :math:`(k, s, r)`: accounts :math:`r k`, chains, steps."""
    k, s, r = routing
    return (r * k, r, s)


def theft_groups(
    df: pd.DataFrame,
    transfers: pd.Index | Sequence[Any],
    n_thefts: int,
    events: pd.Series,
    time_column: str = "step",
) -> pd.Series:
    """Network group of every theft, as formed by :func:`route_through_network`.

    Parameters
    ----------
    df
        Unedited transactions in PaySim layout.
    transfers
        Index labels of the fraudulent transfers that are routed.
    n_thefts
        Number of thefts :math:`q` per group, at least 1.
    events
        Output of :func:`fraud_events` on ``df``.
    time_column
        Step column.

    Returns
    -------
    pandas.Series
        Group number indexed by the event id of each theft, sorted by event.
        An event that holds transfers of two groups takes the first.
    """
    if n_thefts < 1:
        raise ValueError("n_thefts must be at least 1.")
    selected = np.flatnonzero(df.index.isin(pd.Index(transfers)))
    steps = df[time_column].to_numpy()[selected]
    ordered = selected[np.argsort(steps, kind="stable")]
    group = np.arange(len(ordered)) // n_thefts
    ids = events.to_numpy()[ordered]
    result = pd.Series(group, index=ids).groupby(level=0).min()
    result.index.name = "event"
    return result.rename("group")


@dataclass(frozen=True)
class RoutingResponse:
    """Routing chosen for every group and the resulting detections.

    Attributes
    ----------
    groups
        One row per group with its ``events``, the chosen ``routing``, the
        number of ``detected_events`` under it, and ``hidden``, True when no
        event of the group is detected.
    detected
        Detection of every event under the routing of its group.
    """

    groups: pd.DataFrame
    detected: pd.Series


def best_routing_response(
    detected: pd.DataFrame,
    groups: pd.Series,
    cost: Callable[[Routing], Any] = routing_cost,
) -> RoutingResponse:
    """Routing of each group that exposes the fewest thefts, cheapest first.

    Parameters
    ----------
    detected
        Detection frame of :func:`evaluate_with_detections`, one column per
        routing of the budget. Events absent from it count as not detected.
    groups
        Output of :func:`theft_groups`; only its events are used.
    cost
        Sort key of a routing; ties in the number of detected events go to
        the first routing in this order.

    Returns
    -------
    RoutingResponse
        Choice per group and detection per event under that choice.
    """
    if detected.shape[1] == 0:
        raise ValueError("The budget must contain at least one routing.")
    order = sorted(detected.columns, key=cost)
    matrix = detected.reindex(index=groups.index, columns=order, fill_value=False)
    matrix = matrix.astype(bool)
    counts = matrix.groupby(groups).sum()
    choice = counts.to_numpy().argmin(axis=1)
    chosen = [order[i] for i in choice]
    exposed = counts.to_numpy()[np.arange(len(counts)), choice]
    table = pd.DataFrame(
        {
            "events": groups.value_counts().reindex(counts.index).to_numpy(),
            "routing": pd.Series(chosen, index=counts.index, dtype=object),
            "detected_events": exposed.astype("int64"),
            "hidden": exposed == 0,
        },
        index=counts.index,
    )
    table.index.name = "group"
    column = pd.Series(choice, index=counts.index).reindex(groups.to_numpy())
    per_event = matrix.to_numpy()[np.arange(len(groups)), column.to_numpy()]
    return RoutingResponse(table, pd.Series(per_event, index=groups.index))


def routing_response_summary(response: RoutingResponse) -> dict[str, Any]:
    """Group and event recall under the best routing, with the routing counts.

    Returns
    -------
    dict
        ``groups``, ``hidden_groups``, ``group_recall`` (share of groups not
        hidden), ``events``, ``detected_events``, ``event_recall``, and
        ``cheapest_routing``, the number of hidden groups per routing in cost
        order. Recalls are NaN without groups.
    """
    table = response.groups
    hidden = table.loc[table["hidden"], "routing"]
    counts = hidden.value_counts(sort=False)
    ordered = sorted(counts.index, key=routing_cost) if len(counts) else []
    n_groups, n_events = len(table), len(response.detected)
    detected = int(response.detected.sum())
    return {
        "groups": n_groups,
        "hidden_groups": len(hidden),
        "group_recall": (n_groups - len(hidden)) / n_groups if n_groups else math.nan,
        "events": n_events,
        "detected_events": detected,
        "event_recall": detected / n_events if n_events else math.nan,
        "cheapest_routing": {routing: int(counts[routing]) for routing in ordered},
    }

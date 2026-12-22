r"""Training-fold augmentation with evaded copies of fraudulent transfers.

The stress tests of :mod:`fraud_detection.evaluation.evasion` show which
edits the fitted detector misses. A detector can be shown such edits before
they occur in the data by adding edited copies of the training frauds to the
training fold, in the spirit of adversarial training (Goodfellow et al.,
2015), with the edit taken from a fixed strategy rather than from the
gradient of the model.

Each fraudulent ``TRANSFER`` of the training fold is split into :math:`k`
parts and the parts are spread over :math:`s` consecutive steps, as in
:func:`~fraud_detection.evaluation.evasion.split_transfers` and
:func:`~fraud_detection.evaluation.evasion.spread_parts`. The point-in-time
features are rebuilt on the edited log, and the feature rows of the parts are
added to the training fold; the original rows stay in place. Validation and
test rows keep the features of the unedited log, so the edit never reaches
the threshold choice or the evaluation. Parts are placed no earlier than the
first step of the training fold, and since every part is on or before the
step of its transfer, no edited row moves into a later fold.

Every part carries the label of its transfer, so a transfer split into
:math:`k` parts adds :math:`k` positive rows. The rest of the edited log only
serves to compute the features of the parts; the legitimate rows and the
cash-outs of the edited log are not added. Weighting each part by
:math:`1 / k` (:func:`copy_row_weights`) makes each transfer add the weight of
one row, which separates the effect of the new pattern from that of the
extra positive weight.

With a delay :math:`d \ge 1`, the cash-out paired with each transfer is first
moved :math:`d` steps later, no further than the last step of the training
fold, as in :func:`~fraud_detection.evaluation.evasion.spread_and_delay`, and
the moved cash-outs are added to the training fold as well, since their
features now see the inflow of their event. A cash-out that does not move
(it already sits on the last training step) is not added. Each moved
cash-out is one row and keeps weight 1 under :func:`copy_row_weights`. With
:math:`d \ge 1` a single part (:math:`m = 1`) is allowed, and the copies are
the delayed cash-outs alone.

With :func:`random_evasion_copies`, the edit is drawn per transfer:
:math:`m` and :math:`s` are sampled independently and uniformly from given
sets, and the delay :math:`d` from a third set when one is given
(:func:`draw_delays`), so the copies cover several edits at the same total
number of transfers. A model trained on one fixed edit can learn that edit alone; a
mixture of edits is a simple form of the domain randomisation of Tobin et
al. (2017), applied to the fraud edit instead of the simulator.

:func:`routed_copies` takes the copies from a laundering network instead
(:func:`~fraud_detection.evaluation.evasion.route_through_network`). Groups of
:math:`q` consecutive training thefts are routed through :math:`r` parallel
chains of :math:`k` intermediate accounts to one receiving account, with the
hops on :math:`s` steps. Every hop of a theft becomes a positive row, so a
theft adds :math:`r (k + 1)` rows, each weighted :math:`1 / (r (k + 1))` by
:func:`copy_row_weights`. With a spread :math:`d`, every chain draws its length
from :math:`k` to :math:`k + d`, and the weight is one over the number of hops
of the theft. The cash-outs that change their originating account
are added as well, with weight 1, because they now leave an account with
earlier inflows. The groups are formed from training thefts only, so no copy
shares an intermediate account with an edited test log.

References
----------
Goodfellow, I. J., Shlens, J., and Szegedy, C. (2015). Explaining and
harnessing adversarial examples. *International Conference on Learning
Representations*.

Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., and Abbeel, P.
(2017). Domain randomization for transferring deep neural networks from
simulation to the real world. *IEEE/RSJ International Conference on
Intelligent Robots and Systems*, 23-30.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from fraud_detection.data.split import TimeSplit
from fraud_detection.evaluation.evasion import (
    cash_out_delays,
    fraud_transfers_between,
    paired_cash_outs,
    route_through_network,
    spread_and_delay,
    spread_parts,
)

COPY_PARTS = "copy_parts"


def _training_transfers(
    df: pd.DataFrame, split: TimeSplit, target: str, time_column: str
) -> pd.Index:
    bounds = split.boundaries
    transfers = fraud_transfers_between(
        df, bounds.train_start, bounds.train_end, target, time_column
    )
    if transfers.empty:
        raise ValueError("The training fold holds no fraudulent transfer.")
    return transfers


def _copies(
    df: pd.DataFrame,
    split: TimeSplit,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    transfers: pd.Index,
    n_parts: int | pd.Series,
    n_steps: int | pd.Series,
    delay: int | pd.Series,
    cap: float | None,
    target: str,
    time_column: str,
) -> pd.DataFrame:
    bounds = split.boundaries
    if isinstance(delay, pd.Series):
        delay = cash_out_delays(df, delay, target, time_column)
    edited = spread_and_delay(
        df,
        transfers,
        n_parts,
        n_steps,
        delay,
        cap,
        bounds.train_start,
        bounds.train_end,
        target,
        time_column,
    )
    parts = edited.source.value_counts().reindex(edited.source).to_numpy()
    cash_outs = paired_cash_outs(df, transfers, target, time_column)
    original_steps = df[time_column].reindex(edited.source).to_numpy()
    moved = edited.log[time_column].to_numpy() != original_steps
    keep = (edited.source.isin(transfers) & (parts > 1)) | (
        edited.source.isin(cash_outs) & moved
    )
    table = build(edited.log).assign(**{COPY_PARTS: parts})
    return table.loc[keep].reset_index(drop=True)


def evasion_copies(
    df: pd.DataFrame,
    split: TimeSplit,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    n_parts: int,
    n_steps: int = 1,
    cap: float | None = None,
    target: str = "isFraud",
    time_column: str = "step",
    delay: int = 0,
) -> pd.DataFrame:
    """Feature rows of the split copies of the training-fold fraud transfers.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    split
        Chronological folds of the feature table built on ``df``; only its
        step boundaries are used.
    build
        Feature construction applied to the edited log, the same as for
        ``split``.
    n_parts
        Minimum number of parts per transfer, at least 2, or at least 1 when
        ``delay`` is positive.
    n_steps
        Number of consecutive steps the parts occupy, at least 1.
    cap
        Largest amount of a part, or ``None``.
    target
        Binary label column.
    time_column
        Step column.
    delay
        Steps by which the paired cash-outs are moved, at least 0.

    Returns
    -------
    pandas.DataFrame
        One row per part and per moved cash-out, with the columns of
        ``build``, the number of parts of its transfer in :data:`COPY_PARTS`
        (1 for a cash-out), and a fresh ``RangeIndex``. Transfers that are
        not split (one part) and cash-outs that do not move contribute
        nothing, since their copy would equal the original row.
    """
    if delay < 0:
        raise ValueError("delay must be non-negative.")
    if n_parts < 2 and delay == 0:
        raise ValueError(
            "n_parts must be at least 2, or delay positive, for the copies to differ."
        )
    transfers = _training_transfers(df, split, target, time_column)
    return _copies(
        df, split, build, transfers, n_parts, n_steps, delay, cap, target, time_column
    )


def draw_edits(
    transfers: pd.Index,
    parts_choices: Sequence[int],
    steps_choices: Sequence[int],
    seed: int,
) -> tuple[pd.Series, pd.Series]:
    """Draw the parts and steps of each transfer uniformly from given sets.

    Parameters
    ----------
    transfers
        Index labels of the transfers to edit.
    parts_choices
        Candidate minimum numbers of parts, each at least 2.
    steps_choices
        Candidate numbers of steps, each at least 1.
    seed
        Seed of the generator; the draw depends only on it and the order of
        ``transfers``.

    Returns
    -------
    tuple of pandas.Series
        Parts and steps indexed by ``transfers``, drawn independently.
    """
    if not parts_choices or not steps_choices:
        raise ValueError("parts_choices and steps_choices must not be empty.")
    if min(parts_choices) < 2:
        raise ValueError("Every choice of parts must be at least 2.")
    if min(steps_choices) < 1:
        raise ValueError("Every choice of steps must be at least 1.")
    rng = np.random.default_rng(seed)
    parts = rng.choice(np.asarray(parts_choices, dtype="int64"), len(transfers))
    steps = rng.choice(np.asarray(steps_choices, dtype="int64"), len(transfers))
    return pd.Series(parts, index=transfers), pd.Series(steps, index=transfers)


def draw_delays(
    transfers: pd.Index, delay_choices: Sequence[int], seed: int
) -> pd.Series:
    """Draw the cash-out delay of each transfer uniformly from a given set.

    The draw uses a stream of its own, so adding delays leaves the parts and
    steps of :func:`draw_edits` with the same seed unchanged.

    Parameters
    ----------
    transfers
        Index labels of the transfers to edit.
    delay_choices
        Candidate delays in steps, each at least 0.
    seed
        Seed of the generator.

    Returns
    -------
    pandas.Series
        Delay indexed by ``transfers``.
    """
    if not delay_choices:
        raise ValueError("delay_choices must not be empty.")
    if min(delay_choices) < 0:
        raise ValueError("Every choice of delay must be non-negative.")
    rng = np.random.default_rng([seed, 1])
    delays = rng.choice(np.asarray(delay_choices, dtype="int64"), len(transfers))
    return pd.Series(delays, index=transfers)


def random_evasion_copies(
    df: pd.DataFrame,
    split: TimeSplit,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    parts_choices: Sequence[int],
    steps_choices: Sequence[int],
    seed: int,
    cap: float | None = None,
    target: str = "isFraud",
    time_column: str = "step",
    delay_choices: Sequence[int] = (),
) -> pd.DataFrame:
    """Copies of the training-fold fraud transfers with an edit drawn per transfer.

    Parameters
    ----------
    df, split, build, cap, target, time_column
        As for :func:`evasion_copies`.
    parts_choices, steps_choices, seed
        As for :func:`draw_edits`.
    delay_choices
        Candidate cash-out delays, drawn with :func:`draw_delays`; empty for
        no delay.

    Returns
    -------
    pandas.DataFrame
        One row per part and per moved cash-out, in the layout of
        :func:`evasion_copies`.
    """
    transfers = _training_transfers(df, split, target, time_column)
    parts, steps = draw_edits(transfers, parts_choices, steps_choices, seed)
    delays: int | pd.Series = 0
    if delay_choices:
        delays = draw_delays(transfers, delay_choices, seed)
    return _copies(
        df, split, build, transfers, parts, steps, delays, cap, target, time_column
    )


def edit_copies(
    df: pd.DataFrame,
    split: TimeSplit,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    edits: pd.Series,
    cap: float | None = None,
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.DataFrame:
    """Copies of chosen training transfers, each with an edit of its own.

    Parameters
    ----------
    df, split, build, cap, target, time_column
        As for :func:`evasion_copies`.
    edits
        Edit :math:`(m, s, d)` indexed by the labels of the training-fold
        fraud transfers to copy, for example the best response of each
        transfer's event; transfers not in the index are not copied.

    Returns
    -------
    pandas.DataFrame
        One row per part and per moved cash-out, in the layout of
        :func:`evasion_copies`; empty when no edit changes its transfer.
    """
    if edits.empty:
        raise ValueError("edits must not be empty.")
    if not edits.index.is_unique:
        raise ValueError("The index of edits must be unique.")
    training = _training_transfers(df, split, target, time_column)
    outside = edits.index.difference(training)
    if len(outside):
        raise ValueError(
            f"{len(outside)} edited rows are not fraud transfers of the training fold."
        )
    values = np.array(edits.tolist(), dtype="int64").reshape(len(edits), 3)
    parts, steps, delays = (
        pd.Series(values[:, i], index=edits.index) for i in range(3)
    )
    return _copies(
        df, split, build, edits.index, parts, steps, delays, cap, target, time_column
    )


def routed_copies(
    df: pd.DataFrame,
    split: TimeSplit,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    n_thefts: int,
    n_hops: int,
    n_steps: int = 1,
    n_chains: int = 1,
    target: str = "isFraud",
    time_column: str = "step",
    hop_spread: int = 0,
) -> pd.DataFrame:
    """Feature rows of the training-fold thefts routed through mule networks.

    Parameters
    ----------
    df, split, build, target, time_column
        As for :func:`evasion_copies`.
    n_thefts, n_hops, n_chains
        Thefts :math:`q` per network, intermediate accounts :math:`k` per
        chain, and parallel chains :math:`r`, as for
        :func:`~fraud_detection.evaluation.evasion.route_through_network`.
    n_steps
        Number of consecutive steps the hops of a chain occupy, at least 1.
    hop_spread
        Spread :math:`d` of the chain lengths, as for
        :func:`~fraud_detection.evaluation.evasion.route_through_network`.

    Returns
    -------
    pandas.DataFrame
        One row per hop and per cash-out with a new originating account, in
        the layout of :func:`evasion_copies`, with the number of hops of the
        theft (:math:`r (k + 1)` for chains of equal length) in
        :data:`COPY_PARTS` for a hop and 1 for a cash-out. With
        :math:`k = 0` and :math:`r = 1`, transfers that keep their receiving
        account are left out, since their copy would equal the original.
    """
    if n_thefts == 1 and n_hops == 0 and n_chains == 1 and hop_spread == 0:
        raise ValueError("The routing must change the transfers for copies to differ.")
    transfers = _training_transfers(df, split, target, time_column)
    bounds = split.boundaries
    routed = spread_parts(
        route_through_network(
            df,
            transfers,
            n_thefts,
            n_hops,
            target,
            time_column,
            n_chains,
            hop_spread=hop_spread,
        ),
        n_steps,
        bounds.train_start,
        time_column,
    )
    parts = routed.source.value_counts().reindex(routed.source).to_numpy()
    cash_outs = paired_cash_outs(df, transfers, target, time_column)
    edited = routed.source.isin(transfers.append(cash_outs))
    moved = np.zeros(len(routed.log), dtype=bool)
    for column in ("nameOrig", "nameDest"):
        before = df[column].astype(str).reindex(routed.source).to_numpy()
        moved |= routed.log[column].astype(str).to_numpy() != before
    table = build(routed.log).assign(**{COPY_PARTS: parts})
    return table.loc[edited & ((parts > 1) | moved)].reset_index(drop=True)


def _copy_labels(split: TimeSplit, n_copies: int) -> pd.RangeIndex:
    start = int(split.train.index.max()) + 1 if len(split.train) else 0
    return pd.RangeIndex(start, start + n_copies)


def augment_training_fold(
    split: TimeSplit, copies: pd.DataFrame, time_column: str = "step"
) -> TimeSplit:
    """Add feature rows to the training fold of ``split``.

    Parameters
    ----------
    split
        Chronological folds of the unedited feature table.
    copies
        Rows to add, with the columns of the training fold, all within its
        step range.
    time_column
        Step column.

    Returns
    -------
    TimeSplit
        The same validation and test folds, and a training fold holding the
        original rows and the copies, sorted by step (stable, originals
        first within a step). Copies receive index labels above the largest
        label of the training fold.
    """
    missing = split.train.columns.difference(copies.columns)
    if len(missing):
        raise ValueError(f"Copies lack training columns: {list(missing)}.")
    steps = copies[time_column].to_numpy()
    bounds = split.boundaries
    if len(steps) and (
        steps.min() < bounds.train_start or steps.max() > bounds.train_end
    ):
        raise ValueError("Every copy must lie within the training fold.")
    added = copies[split.train.columns].set_axis(_copy_labels(split, len(copies)))
    train = pd.concat([split.train, added]).sort_values(time_column, kind="stable")
    return replace(split, train=train)


def copy_row_weights(split: TimeSplit, copies: pd.DataFrame) -> pd.Series:
    """Training weights that give each split transfer the weight of one row.

    Parameters
    ----------
    split
        Chronological folds of the unedited feature table, before
        :func:`augment_training_fold`.
    copies
        Output of :func:`evasion_copies`.

    Returns
    -------
    pandas.Series
        Weight indexed by the training labels of
        ``augment_training_fold(split, copies)``: 1 for the original rows and
        :math:`1 / k` for each of the :math:`k` parts of a transfer.
    """
    if COPY_PARTS not in copies.columns:
        raise ValueError(f"Copies lack the {COPY_PARTS!r} column.")
    parts = copies[COPY_PARTS].to_numpy(dtype="float64")
    original = pd.Series(1.0, index=split.train.index)
    added = pd.Series(1.0 / parts, index=_copy_labels(split, len(copies)))
    return pd.concat([original, added])


__all__ = [
    "COPY_PARTS",
    "augment_training_fold",
    "copy_row_weights",
    "draw_delays",
    "draw_edits",
    "edit_copies",
    "evasion_copies",
    "random_evasion_copies",
    "routed_copies",
]

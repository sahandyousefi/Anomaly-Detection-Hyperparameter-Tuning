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

References
----------
Goodfellow, I. J., Shlens, J., and Szegedy, C. (2015). Explaining and
harnessing adversarial examples. *International Conference on Learning
Representations*.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pandas as pd

from fraud_detection.data.split import TimeSplit
from fraud_detection.evaluation.evasion import (
    fraud_transfers_between,
    split_transfers,
    spread_parts,
)

COPY_PARTS = "copy_parts"


def evasion_copies(
    df: pd.DataFrame,
    split: TimeSplit,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    n_parts: int,
    n_steps: int = 1,
    cap: float | None = None,
    target: str = "isFraud",
    time_column: str = "step",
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
        Minimum number of parts per transfer, at least 2.
    n_steps
        Number of consecutive steps the parts occupy, at least 1.
    cap
        Largest amount of a part, or ``None``.
    target
        Binary label column.
    time_column
        Step column.

    Returns
    -------
    pandas.DataFrame
        One row per part, with the columns of ``build``, the number of parts
        of its transfer in :data:`COPY_PARTS`, and a fresh ``RangeIndex``.
        Transfers that are not split (one part) contribute nothing, since
        their copy would equal the original row.
    """
    if n_parts < 2:
        raise ValueError("n_parts must be at least 2 for the copies to differ.")
    bounds = split.boundaries
    transfers = fraud_transfers_between(
        df, bounds.train_start, bounds.train_end, target, time_column
    )
    if transfers.empty:
        raise ValueError("The training fold holds no fraudulent transfer.")
    edited = spread_parts(
        split_transfers(df, transfers, n_parts, cap),
        n_steps,
        bounds.train_start,
        time_column,
    )
    parts = edited.source.value_counts().reindex(edited.source).to_numpy()
    keep = edited.source.isin(transfers) & (parts > 1)
    table = build(edited.log).assign(**{COPY_PARTS: parts})
    return table.loc[keep].reset_index(drop=True)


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


__all__ = ["COPY_PARTS", "augment_training_fold", "copy_row_weights", "evasion_copies"]

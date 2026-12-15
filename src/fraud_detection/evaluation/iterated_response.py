r"""Iterated best response between the detector and an adaptive fraudster.

:func:`~fraud_detection.evaluation.evasion.best_response` measures a
fraudster who adapts to a fixed detector, and the augmentation of
:mod:`fraud_detection.evaluation.augmentation` measures a detector trained on
a fixed edit. Neither lets one side respond to the other. The procedure below
alternates the two responses for :math:`R` rounds.

With :math:`f_0` the detector fitted on the unedited training fold and
:math:`\tau_0` its validation threshold, round :math:`r = 0, \dots, R - 1`
takes two steps:

1. Every fraud event of the training fold takes its cheapest edit in the
   budget :math:`B` that raises no alert, found as in the best response of
   the test fold, with all edits confined to the event's block (below).
2. The training transfers whose event evades with an edit that changes the
   log are copied with that edit
   (:func:`~fraud_detection.evaluation.augmentation.edit_copies`), the
   copies are added to those of earlier rounds (or replace them, see
   below), and :math:`f_{r+1}` is
   refitted on the augmented training fold, with :math:`\tau_{r+1}` chosen
   on the unedited validation fold.

A detector asked about the rows it was fitted on flags nearly all of them,
so a best response computed in sample finds almost no evading edit. The
fraudster's probe is therefore cross-fitted. The training steps are cut into
:math:`K` contiguous blocks :math:`b_1, \dots, b_K`; the events of block
:math:`b_j` respond to the detector :math:`f_r^{(-j)}`, fitted with the
round's configuration on the training rows and copies outside :math:`b_j`,
with its own validation threshold. This describes a fraudster who probes a
detector that has not seen the theft being planned. The blocks after
:math:`b_j` lie later in time, so :math:`f_r^{(-j)}` uses future rows; that
is acceptable for choosing edits, and the test fold, which is never used to
choose an edit, serves for the evaluation of every round with the full
refit :math:`f_r`.

By default the copies accumulate with weight 1 per row, so an edit that keeps
evading gains weight from round to round, as in adversarial training with a
growing set of adversarial examples. A gain after round 0 can then come from
the extra positive weight alone. Two controls separate this from adaptation.
With ``weighted_copies``, each of the :math:`k` parts of a copied transfer
has weight :math:`1 / k`
(:func:`~fraud_detection.evaluation.augmentation.copy_row_weights`), so a
theft adds the weight of one transfer, and of one cash-out when its edit
delays it, per round in which it evades. With
``accumulate=False``, the copies of a round replace those of the round
before, so :math:`f_{r+1}` sees only the response to :math:`f_r` and the
added weight does not grow with :math:`r`. A detector that forgets an earlier
edit can then be evaded by it again, and the recall can cycle between rounds.

The iteration stops early when no training event evades with an
edit of the log, since the fraudster then has nothing new to exploit. The
procedure is a heuristic for the min-max problem of a detector facing a
best-responding adversary (Dalvi et al., 2004) and need not converge to an
equilibrium; the recall after each round, not the final model alone, is the
result.

References
----------
Dalvi, N., Domingos, P., Mausam, Sanghai, S., and Verma, D. (2004).
Adversarial classification. *Proceedings of the 10th ACM SIGKDD International
Conference on Knowledge Discovery and Data Mining*, 99-108.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
import pandas as pd

from fraud_detection.data.split import StepBoundaries, TimeSplit
from fraud_detection.evaluation.augmentation import (
    augment_training_fold,
    copy_row_weights,
    edit_copies,
)
from fraud_detection.evaluation.evasion import (
    Edit,
    PerturbedLog,
    best_response,
    evaluate_with_detections,
    fraud_transfers_between,
    spread_and_delay,
)
from fraud_detection.evaluation.events import fraud_events
from fraud_detection.models.base import FraudModel

UNEDITED: Edit = (1, 1, 0)

Fit = Callable[..., tuple[FraudModel, float]]


@dataclass(frozen=True)
class ResponseRound:
    r"""Detector of one round and the fraudster's response to it.

    Attributes
    ----------
    round
        Round number :math:`r`, 0 for the detector fitted without copies.
    model
        Detector :math:`f_r`.
    threshold
        Validation threshold :math:`\tau_r`.
    cheapest
        Cheapest evading edit of every training-fold fraud event against the
        cross-fitted detector of its block, ``None`` when no edit in the
        budget evades.
    copies
        Number of copied rows in the training fold :math:`f_r` was fitted on.
    """

    round: int
    model: FraudModel
    threshold: float
    cheapest: pd.Series
    copies: int


def with_unedited(budget: Sequence[Edit]) -> list[Edit]:
    """Distinct edits of a budget with the unedited setting added."""
    edits = [tuple(int(v) for v in edit) for edit in budget]
    if any(len(edit) != 3 for edit in edits):
        raise ValueError("Every edit must be a triple (parts, steps, delay).")
    return list(dict.fromkeys([UNEDITED, *edits]))


def step_blocks(bounds: StepBoundaries, n_blocks: int) -> list[tuple[int, int]]:
    """Cut the training steps into contiguous blocks of near-equal length.

    Returns
    -------
    list of tuple
        Inclusive ``(start, end)`` steps of each block, in time order.
    """
    n_steps = bounds.train_end - bounds.train_start + 1
    if not 2 <= n_blocks <= n_steps:
        raise ValueError(f"n_blocks must be between 2 and {n_steps}.")
    edges = np.linspace(bounds.train_start, bounds.train_end + 1, n_blocks + 1)
    cuts = np.floor(edges).astype("int64")
    return [(int(a), int(b) - 1) for a, b in pairwise(cuts)]


def block_logs(
    df: pd.DataFrame,
    transfers: pd.Index,
    budget: Sequence[Edit],
    block: tuple[int, int],
    cap: float | None = None,
    target: str = "isFraud",
    time_column: str = "step",
) -> dict[Edit, PerturbedLog]:
    """One log per edit, with the transfers of one block edited within it."""
    start, end = block
    steps = df.loc[transfers, time_column].to_numpy()
    inside = transfers[(steps >= start) & (steps <= end)]
    return {
        (m, s, d): spread_and_delay(
            df, inside, m, s, d, cap, start, end, target, time_column
        )
        for m, s, d in budget
    }


def _fit_weighted(
    fit: Fit, split: TimeSplit, weights: pd.Series | None
) -> tuple[FraudModel, float]:
    return fit(split) if weights is None else fit(split, weights)


def _without_block(
    split: TimeSplit, block: tuple[int, int], time_column: str
) -> TimeSplit:
    steps = split.train[time_column].to_numpy()
    keep = (steps < block[0]) | (steps > block[1])
    return replace(split, train=split.train.loc[keep])


def out_of_fold_response(
    split: TimeSplit,
    blocks: Sequence[tuple[int, int]],
    logs: Sequence[dict[Edit, PerturbedLog]],
    events: pd.Series,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    features: Sequence[str],
    fit: Fit,
    target: str = "isFraud",
    time_column: str = "step",
    weights: pd.Series | None = None,
) -> pd.Series:
    """Best response of each block's events against a detector without the block.

    Parameters
    ----------
    split
        Folds whose training fold, copies included, is cross-fitted.
    blocks
        Output of :func:`step_blocks`.
    logs
        Output of :func:`block_logs` for each block, in the same order.
    events
        Event of every row of the unedited log.
    build, features, fit, target, time_column
        As for :func:`iterated_best_response`.
    weights
        Optional training weight per label of ``split.train``, passed to
        ``fit`` with the rows outside each block.

    Returns
    -------
    pandas.Series
        Cheapest evading edit indexed by event id, over all blocks.
    """
    responses = []
    for block, block_log in zip(blocks, logs, strict=True):
        reduced = _without_block(split, block, time_column)
        model, threshold = _fit_weighted(
            fit, reduced, None if weights is None else weights.loc[reduced.train.index]
        )
        scored = replace(split.boundaries, test_start=block[0], test_end=block[1])
        _, detected = evaluate_with_detections(
            model,
            threshold,
            block_log,
            events,
            scored,
            build,
            features,
            target,
            time_column,
        )
        if len(detected):
            responses.append(best_response(detected))
    if not responses:
        return pd.Series([], dtype=object, name="edit")
    return pd.concat(responses).sort_index()


def response_edits(
    cheapest: pd.Series, events: pd.Series, transfers: pd.Index
) -> pd.Series:
    """Edit of each transfer whose event evades with an edit of the log.

    Parameters
    ----------
    cheapest
        Output of :func:`~fraud_detection.evaluation.evasion.best_response`,
        indexed by event id.
    events
        Event of every row of the unedited log.
    transfers
        Index labels of the training-fold fraud transfers.

    Returns
    -------
    pandas.Series
        Object Series of edits indexed by transfer label. Transfers whose
        event is detected under every edit, or evades unedited, are left
        out, since a copy would add nothing new.
    """
    chosen = cheapest.reindex(events.loc[transfers].to_numpy()).to_numpy()
    edits = pd.Series(chosen, index=transfers, dtype=object, name="edit")
    changes = edits.map(lambda e: e is not None and tuple(e) != UNEDITED)
    return edits[changes.astype(bool)]


def iterated_best_response(
    df: pd.DataFrame,
    split: TimeSplit,
    build: Callable[[pd.DataFrame], pd.DataFrame],
    features: Sequence[str],
    fit: Fit,
    budget: Sequence[Edit],
    rounds: int,
    n_blocks: int = 3,
    cap: float | None = None,
    target: str = "isFraud",
    time_column: str = "step",
    weighted_copies: bool = False,
    accumulate: bool = True,
) -> list[ResponseRound]:
    r"""Alternate the fraudster's best response and a refit of the detector.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    split
        Chronological folds of ``build(df)``.
    build
        Feature construction, applied to ``df`` and to every edited log.
    features
        Model input columns.
    fit
        Fits a detector on a split and returns it with its validation
        threshold, for example :func:`fraud_detection.evasion.fit_on_split`
        with a fixed configuration. With ``weighted_copies`` it receives the
        training weights, a Series indexed like the training fold, as a
        second argument.
    budget
        Edits :math:`(m, s, d)` of spread splitting with a delayed cash-out
        available to the fraudster; the unedited setting is always added.
    rounds
        Number of refits :math:`R`, at least 0.
    n_blocks
        Number of training blocks :math:`K` of the cross-fitted probe.
    cap
        Largest amount of a part, or ``None``.
    target
        Binary label column.
    time_column
        Step column.
    weighted_copies
        Weight each of the :math:`k` parts of a copied transfer by
        :math:`1 / k` instead of 1.
    accumulate
        Keep the copies of earlier rounds; otherwise each round's copies
        replace those of the round before.

    Returns
    -------
    list of ResponseRound
        Rounds :math:`0, \dots, R`, or fewer when an earlier round leaves no
        training event that evades with an edit of the log.
    """
    if rounds < 0:
        raise ValueError("rounds must be non-negative.")
    edits = with_unedited(budget)
    bounds = split.boundaries
    blocks = step_blocks(bounds, n_blocks)
    transfers = fraud_transfers_between(
        df, bounds.train_start, bounds.train_end, target, time_column
    )
    if transfers.empty:
        raise ValueError("The training fold holds no fraudulent transfer.")
    events = fraud_events(df, target, time_column)
    logs = [
        block_logs(df, transfers, edits, block, cap, target, time_column)
        for block in blocks
    ]

    copies = pd.DataFrame()
    current = split
    weights: pd.Series | None = None
    model, threshold = fit(split)
    history: list[ResponseRound] = []
    for r in range(rounds + 1):
        cheapest = out_of_fold_response(
            current,
            blocks,
            logs,
            events,
            build,
            features,
            fit,
            target,
            time_column,
            weights,
        )
        history.append(ResponseRound(r, model, threshold, cheapest, len(copies)))
        chosen = response_edits(cheapest, events, transfers)
        if r == rounds or chosen.empty:
            break
        added = edit_copies(df, split, build, chosen, cap, target, time_column)
        if accumulate:
            added = pd.concat([copies, added], ignore_index=True)
        copies = added
        current = augment_training_fold(split, copies, time_column)
        if weighted_copies:
            weights = copy_row_weights(split, copies)
        model, threshold = _fit_weighted(fit, current, weights)
    return history


__all__ = [
    "UNEDITED",
    "ResponseRound",
    "block_logs",
    "iterated_best_response",
    "out_of_fold_response",
    "response_edits",
    "step_blocks",
    "with_unedited",
]

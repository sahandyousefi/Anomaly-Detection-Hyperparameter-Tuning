"""Test-fold metrics broken down by transaction segment.

An aggregate PR-AUC can hide large differences between segments. In PaySim,
fraud occurs only in ``TRANSFER`` and ``CASH_OUT``, the simulator's flag rule
acts on transfers above 200,000, and the point-in-time account aggregates are
undefined for an account's first transaction. Each of these defines a segment
in which the model may behave differently from the fold as a whole.

Three segmentations are always reported, and a fourth when the training fold
is given:

``type``
    The raw transaction type.
``amount_band``
    Fixed amount bands, with the simulator's 200,000 flag threshold as one
    edge, so the bands need no fitting.
``account_history``
    Whether the originator and the destination had any earlier transaction in
    the log at the time of the current one (``none``, ``orig_only``,
    ``dest_only``, ``both``).
``training_overlap``
    Whether the originator and the destination appear anywhere in the
    training fold, with the same four levels. Account history counts every
    earlier row, including validation and earlier test rows, whereas this
    segmentation isolates accounts the model was fitted on. A mule account
    that receives frauds on both sides of the fold boundary falls in
    ``dest_only`` or ``both``, so a gap between these cells and ``none``
    measures how much test performance rests on accounts seen in training.

Every cell reports its size and its number of frauds next to the metrics.
Ranking metrics are left undefined in cells with fewer frauds than
``min_positives`` or without legitimate rows, because a PR-AUC estimated from
a handful of positives says little. The decision threshold is the one chosen
on validation for the whole fold, not a per-segment threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.data.schema import FLAGGED_TRANSFER_THRESHOLD
from fraud_detection.evaluation.metrics import _check_costs, pr_auc, roc_auc

AMOUNT_BAND_EDGES: tuple[float, ...] = (
    0.0,
    1e4,
    1e5,
    FLAGGED_TRANSFER_THRESHOLD,
    1e6,
    np.inf,
)
AMOUNT_BAND_LABELS: tuple[str, ...] = (
    "<10k",
    "10k-100k",
    "100k-200k",
    "200k-1M",
    ">=1M",
)

HISTORY_LEVELS: tuple[str, ...] = ("none", "orig_only", "dest_only", "both")

SEGMENT_COLUMNS: tuple[str, ...] = (
    "dimension",
    "segment",
    "n",
    "positives",
    "prevalence",
    "pr_auc",
    "roc_auc",
    "flagged",
    "precision",
    "recall",
    "normalized_cost",
)


def amount_band(amounts: pd.Series) -> pd.Series:
    """Amount band of each transaction, closed on the left.

    Parameters
    ----------
    amounts
        Non-negative transaction amounts.

    Returns
    -------
    pandas.Series
        Ordered categorical with the labels in :data:`AMOUNT_BAND_LABELS`.
    """
    return pd.cut(
        amounts.astype("float64"),
        bins=list(AMOUNT_BAND_EDGES),
        labels=list(AMOUNT_BAND_LABELS),
        right=False,
    )


def account_history(
    orig_prior_count: pd.Series, dest_prior_count: pd.Series
) -> pd.Series:
    """Which side of each transaction had an earlier transaction in the log.

    Parameters
    ----------
    orig_prior_count, dest_prior_count
        Number of earlier transactions of the originator and the destination,
        as built by :func:`fraud_detection.features.build.add_account_features`.

    Returns
    -------
    pandas.Series
        Categorical with the levels in :data:`HISTORY_LEVELS`.
    """
    has_orig = orig_prior_count.to_numpy() > 0
    has_dest = dest_prior_count.to_numpy() > 0
    codes = has_orig.astype(int) + 2 * has_dest.astype(int)
    return pd.Series(
        pd.Categorical.from_codes(codes, categories=list(HISTORY_LEVELS)),
        index=orig_prior_count.index,
    )


def training_overlap(table: pd.DataFrame, training: pd.DataFrame) -> pd.Series:
    """Which side of each transaction appears in the training fold.

    An account counts as seen when it appears in the training fold as either
    originator or destination.

    Parameters
    ----------
    table
        Rows with ``nameOrig`` and ``nameDest``, such as the test fold.
    training
        Training fold with the same columns.

    Returns
    -------
    pandas.Series
        Categorical with the levels in :data:`HISTORY_LEVELS`.
    """
    seen = pd.Index(pd.concat([training["nameOrig"], training["nameDest"]]).unique())
    in_orig = table["nameOrig"].isin(seen).to_numpy()
    in_dest = table["nameDest"].isin(seen).to_numpy()
    codes = in_orig.astype(int) + 2 * in_dest.astype(int)
    return pd.Series(
        pd.Categorical.from_codes(codes, categories=list(HISTORY_LEVELS)),
        index=table.index,
    )


def segment_frame(
    table: pd.DataFrame, training: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Segment labels of each row of a feature table.

    Parameters
    ----------
    table
        Rows with ``type``, ``amount``, ``orig_prior_count``, and
        ``dest_prior_count``, such as the test fold of the feature table.
    training
        Training fold with ``nameOrig`` and ``nameDest``. When given, the
        ``training_overlap`` segmentation is added, and ``table`` must also
        carry both columns.

    Returns
    -------
    pandas.DataFrame
        Columns ``type``, ``amount_band``, and ``account_history``, followed
        by ``training_overlap`` when ``training`` is given.
    """
    frame = pd.DataFrame(
        {
            "type": table["type"].astype(str),
            "amount_band": amount_band(table["amount"]),
            "account_history": account_history(
                table["orig_prior_count"], table["dest_prior_count"]
            ),
        },
        index=table.index,
    )
    if training is not None:
        frame["training_overlap"] = training_overlap(table, training)
    return frame


def _cell_metrics(
    y: np.ndarray,
    s: np.ndarray,
    flagged: np.ndarray,
    cost_fp: float,
    cost_fn: float,
    min_positives: int,
) -> dict[str, float]:
    n, positives = len(y), int(y.sum())
    negatives = n - positives
    n_flagged = int(flagged.sum())
    tp = int((flagged & (y == 1)).sum())
    fp = n_flagged - tp
    fn = positives - tp
    rankable = positives >= max(min_positives, 1) and negatives > 0
    baseline = min(cost_fn * positives, cost_fp * negatives)
    return {
        "n": float(n),
        "positives": float(positives),
        "prevalence": positives / n if n else np.nan,
        "pr_auc": pr_auc(y, s) if rankable else np.nan,
        "roc_auc": roc_auc(y, s) if rankable else np.nan,
        "flagged": float(n_flagged),
        "precision": tp / n_flagged if n_flagged else np.nan,
        "recall": tp / positives if positives else np.nan,
        "normalized_cost": (cost_fn * fn + cost_fp * fp) / baseline
        if baseline > 0
        else np.nan,
    }


def segment_metrics(
    y_true: ArrayLike,
    y_score: ArrayLike,
    segments: pd.DataFrame,
    threshold: float,
    cost_fp: float,
    cost_fn: float,
    min_positives: int = 10,
) -> pd.DataFrame:
    """Ranking and decision metrics in every cell of each segmentation.

    Parameters
    ----------
    y_true
        Binary labels, aligned with the rows of ``segments``.
    y_score
        Scores, higher meaning more likely fraud.
    segments
        One column per segmentation, as returned by :func:`segment_frame`.
    threshold
        Decision threshold chosen on validation for the whole fold.
    cost_fp, cost_fn
        Unit costs of a false positive and a false negative.
    min_positives
        Minimum number of frauds in a cell for PR-AUC and ROC-AUC to be
        reported.

    Returns
    -------
    pandas.DataFrame
        One row for the whole fold (``dimension`` and ``segment`` equal to
        ``all``) and one per non-empty cell, with the columns in
        :data:`SEGMENT_COLUMNS`. Empty categorical levels are omitted.
    """
    _check_costs(cost_fp, cost_fn)
    if min_positives < 0:
        raise ValueError("min_positives must be non-negative.")
    y = np.asarray(y_true).astype("int8")
    s = np.asarray(y_score, dtype="float64")
    if not (len(y) == len(s) == len(segments)):
        raise ValueError("y_true, y_score, and segments must have equal length.")
    flagged = s >= threshold

    rows = [
        {
            "dimension": "all",
            "segment": "all",
            **_cell_metrics(y, s, flagged, cost_fp, cost_fn, min_positives),
        }
    ]
    for dimension in segments.columns:
        labels = segments[dimension]
        levels = (
            labels.cat.categories if hasattr(labels, "cat") else sorted(labels.unique())
        )
        values = labels.to_numpy()
        for level in levels:
            mask = values == level
            if not mask.any():
                continue
            cell = _cell_metrics(
                y[mask], s[mask], flagged[mask], cost_fp, cost_fn, min_positives
            )
            rows.append({"dimension": dimension, "segment": str(level), **cell})
    return pd.DataFrame(rows, columns=list(SEGMENT_COLUMNS))


__all__ = [
    "AMOUNT_BAND_EDGES",
    "AMOUNT_BAND_LABELS",
    "HISTORY_LEVELS",
    "SEGMENT_COLUMNS",
    "account_history",
    "amount_band",
    "segment_frame",
    "segment_metrics",
    "training_overlap",
]

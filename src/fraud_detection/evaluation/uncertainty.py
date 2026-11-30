r"""Block bootstrap confidence intervals for test-fold metrics.

The test period of PaySim spans a few days and a limited number of frauds, so
a single PR-AUC or recall value has wide sampling variation. Transactions in
the same hourly step are not independent (the transfer and cash-out of one
fraud event share a step, and activity varies by hour), so rows are not
resampled individually. Instead, whole blocks, by default the distinct values
of ``step``, are drawn with replacement (Kunsch, 1989; Efron and Tibshirani,
1993, ch. 8).

A resample is represented by a multiplicity :math:`m_b \in \{0, 1, \dots\}`
for each of the :math:`B` blocks, with :math:`\sum_b m_b = B`. Every row of
block :math:`b` receives weight :math:`m_b`, which is equivalent to
concatenating :math:`m_b` copies of the block. Average precision is then
computed with these weights on scores sorted once, and fixed-threshold
metrics are computed from per-block confusion counts, so a resample costs
:math:`O(n)` and no sorting.

Intervals are percentile intervals,

.. math::

    \big[\hat{\theta}^\ast_{(\alpha/2)},\ \hat{\theta}^\ast_{(1-\alpha/2)}\big],

where :math:`\hat{\theta}^\ast_{(q)}` is the :math:`q` quantile of the
bootstrap replicates. Replicates where a metric is undefined (no fraud in the
resample for PR-AUC and recall, nothing flagged for precision) are dropped and
their number is reported. The threshold is held fixed at the value chosen on
validation, so the intervals describe test-period sampling variation only,
not the variation of the threshold choice.

References
----------
Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
Chapman and Hall.

Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary
observations. *The Annals of Statistics*, 17(3), 1217-1241.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.metrics import _check_costs, _validate

METRICS: tuple[str, ...] = ("pr_auc", "recall", "precision", "normalized_cost")


@dataclass(frozen=True)
class BootstrapInterval:
    """Point estimate and percentile interval of one metric.

    Attributes
    ----------
    estimate
        Metric on the observed fold.
    lower, upper
        Percentile interval at the requested confidence level.
    std_error
        Standard deviation of the valid replicates.
    n_valid
        Number of replicates in which the metric was defined.
    """

    estimate: float
    lower: float
    upper: float
    std_error: float
    n_valid: int


def block_codes(blocks: ArrayLike) -> tuple[np.ndarray, int]:
    """Integer block index of each row and the number of blocks.

    Parameters
    ----------
    blocks
        One block label per row, typically the ``step`` column.

    Returns
    -------
    tuple
        Codes in ``0, ..., B - 1`` and ``B``.
    """
    labels = np.asarray(blocks)
    if labels.ndim != 1:
        raise ValueError("blocks must be one-dimensional.")
    _, codes = np.unique(labels, return_inverse=True)
    return codes.astype(np.intp), int(codes.max()) + 1 if len(codes) else 0


def resample_multiplicities(
    n_blocks: int, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Block multiplicities of ``n_resamples`` bootstrap draws.

    Each row of the result counts how often each block is drawn when
    ``n_blocks`` blocks are sampled with replacement.

    Returns
    -------
    numpy.ndarray
        Integer array of shape ``(n_resamples, n_blocks)`` with rows summing
        to ``n_blocks``.
    """
    if n_blocks < 2:
        raise ValueError("At least two blocks are needed to bootstrap.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1.")
    probabilities = np.full(n_blocks, 1.0 / n_blocks)
    return rng.multinomial(n_blocks, probabilities, size=n_resamples)


@dataclass(frozen=True)
class _SortedScores:
    """Sort order by decreasing score, sorted labels, and tie-run ends."""

    order: np.ndarray
    y: np.ndarray
    run_ends: np.ndarray

    @classmethod
    def build(cls, y: np.ndarray, s: np.ndarray) -> _SortedScores:
        order = np.argsort(-s, kind="stable")
        s_sorted = s[order]
        # Tied scores form one threshold, as in sklearn's precision_recall_curve
        run_ends = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s) - 1]
        return cls(order, y[order].astype("float64"), run_ends)


def _weighted_ap(sorted_scores: _SortedScores, row_weights: np.ndarray) -> float:
    # row_weights is aligned with the sorted rows
    positives = np.cumsum(row_weights * sorted_scores.y)[sorted_scores.run_ends]
    flagged = np.cumsum(row_weights)[sorted_scores.run_ends]
    total = positives[-1]
    if total <= 0:
        return float("nan")
    precision = np.divide(
        positives, flagged, out=np.zeros_like(positives), where=flagged > 0
    )
    recall_steps = np.diff(np.r_[0.0, positives / total])
    return float(np.sum(recall_steps * precision))


def weighted_average_precision(
    y_true: ArrayLike, y_score: ArrayLike, sample_weight: ArrayLike
) -> float:
    """Average precision with non-negative row weights.

    Equal to :func:`sklearn.metrics.average_precision_score` with
    ``sample_weight``, and to the unweighted value on a table in which each
    row is repeated as often as its integer weight. NaN when the weighted
    number of positives is zero.
    """
    y, s = _validate(y_true, y_score)
    w = np.asarray(sample_weight, dtype="float64")
    if w.shape != y.shape or (w < 0).any():
        raise ValueError("sample_weight must be non-negative, one value per row.")
    sorted_scores = _SortedScores.build(y, s)
    return _weighted_ap(sorted_scores, w[sorted_scores.order])


def _block_confusion(
    y: np.ndarray, flagged: np.ndarray, codes: np.ndarray, n_blocks: int
) -> np.ndarray:
    # Columns: tp, fp, fn, tn
    cells = np.stack([y & flagged, ~y & flagged, y & ~flagged, ~y & ~flagged], axis=1)
    counts = np.zeros((n_blocks, 4))
    np.add.at(counts, codes, cells.astype("float64"))
    return counts


def _decision_metrics(
    confusion: np.ndarray, cost_fp: float, cost_fn: float
) -> dict[str, np.ndarray]:
    tp, fp, fn, tn = confusion.T
    positives, negatives, flagged = tp + fn, fp + tn, tp + fp
    baseline = np.minimum(cost_fn * positives, cost_fp * negatives)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "recall": np.where(positives > 0, tp / positives, np.nan),
            "precision": np.where(flagged > 0, tp / flagged, np.nan),
            "normalized_cost": np.where(
                baseline > 0, (cost_fn * fn + cost_fp * fp) / baseline, np.nan
            ),
        }


def _interval(
    estimate: float, replicates: np.ndarray, confidence: float
) -> BootstrapInterval:
    valid = replicates[np.isfinite(replicates)]
    if len(valid) == 0:
        return BootstrapInterval(estimate, np.nan, np.nan, np.nan, 0)
    alpha = 1.0 - confidence
    lower, upper = np.quantile(valid, [alpha / 2, 1 - alpha / 2])
    std_error = float(np.std(valid, ddof=1)) if len(valid) > 1 else np.nan
    return BootstrapInterval(
        estimate, float(lower), float(upper), std_error, len(valid)
    )


def bootstrap_metrics(
    y_true: ArrayLike,
    y_score: ArrayLike,
    blocks: ArrayLike,
    threshold: float,
    cost_fp: float,
    cost_fn: float,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Block bootstrap intervals for PR-AUC and the metrics at a fixed threshold.

    Parameters
    ----------
    y_true
        Binary labels of the evaluated fold.
    y_score
        Scores of the evaluated fold, higher meaning more likely fraud.
    blocks
        Resampling unit of each row, typically ``step``.
    threshold
        Decision threshold chosen on validation; rows with a score at or above
        it are flagged.
    cost_fp, cost_fn
        Unit costs of a false positive and a false negative.
    n_resamples
        Number of bootstrap replicates.
    confidence
        Coverage of the percentile interval, in (0, 1).
    seed
        Seed of the resampling generator.

    Returns
    -------
    pandas.DataFrame
        One row per metric in :data:`METRICS`, with the columns of
        :class:`BootstrapInterval`.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    _check_costs(cost_fp, cost_fn)
    y, s = _validate(y_true, y_score)
    codes, n_blocks = block_codes(blocks)
    if len(codes) != len(y):
        raise ValueError("blocks must have one label per row.")

    rng = np.random.default_rng(seed)
    multiplicities = resample_multiplicities(n_blocks, n_resamples, rng)
    sorted_scores = _SortedScores.build(y, s)
    sorted_codes = codes[sorted_scores.order]
    flagged = s >= threshold
    confusion = _block_confusion(y.astype(bool), flagged, codes, n_blocks)

    observed_decisions = _decision_metrics(
        confusion.sum(axis=0, keepdims=True), cost_fp, cost_fn
    )
    observed = {
        "pr_auc": _weighted_ap(sorted_scores, np.ones(len(y))),
        **{name: float(values[0]) for name, values in observed_decisions.items()},
    }
    replicates = {
        "pr_auc": np.array(
            [
                _weighted_ap(sorted_scores, m[sorted_codes])
                for m in multiplicities.astype("float64")
            ]
        ),
        **_decision_metrics(multiplicities @ confusion, cost_fp, cost_fn),
    }
    rows = {
        name: asdict(_interval(observed[name], replicates[name], confidence))
        for name in METRICS
    }
    return pd.DataFrame.from_dict(rows, orient="index")


__all__ = [
    "METRICS",
    "BootstrapInterval",
    "block_codes",
    "bootstrap_metrics",
    "resample_multiplicities",
    "weighted_average_precision",
]

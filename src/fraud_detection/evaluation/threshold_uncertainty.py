r"""Bootstrap uncertainty of the threshold choice and its effect on the test fold.

The intervals of :mod:`fraud_detection.evaluation.uncertainty` hold the
decision threshold fixed, so they describe the sampling of the test period
alone. The threshold is itself an estimate from a validation period with few
frauds. Here the choice is repeated on block bootstrap resamples of the
validation fold: the steps of the fold are drawn with replacement, every row
of step :math:`b` gets the multiplicity :math:`m_b` as weight, and the
configured strategy of :mod:`fraud_detection.evaluation.thresholds` is applied
to the weighted fold, which gives a threshold :math:`t^\ast_r` per replicate.

The test metrics are then computed under three sources of variation:

``validation``
    the threshold :math:`t^\ast_r` on the observed test fold,
``test``
    the observed threshold :math:`t^\ast` on a resample of the test steps,
    which repeats the fixed-threshold intervals,
``both``
    the threshold :math:`t^\ast_r` on an independent resample of the test
    steps.

The two folds are resampled independently because they cover disjoint periods.
The model is held fixed, so the variation of training, and of the number of
boosting rounds chosen on validation, is not included.

The ``cost`` threshold minimises a step function of the threshold, an
estimator of the type for which the rate of convergence is slower than
:math:`n^{-1/2}` (Kim and Pollard, 1990) and the standard bootstrap is not
consistent in general (Abrevaya and Huang, 2005). The intervals of the
threshold itself are therefore a description of how much the choice moves
between resamples and not confidence intervals with a known coverage.

References
----------
Abrevaya, J., and Huang, J. (2005). On the bootstrap of the maximum score
estimator. *Econometrica*, 73(4), 1175-1204.

Kim, J., and Pollard, D. (1990). Cube root asymptotics. *The Annals of
Statistics*, 18(1), 191-219.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.metrics import _validate
from fraud_detection.evaluation.thresholds import conformal_rank, select_threshold
from fraud_detection.evaluation.uncertainty import (
    _block_confusion,
    _decision_metrics,
    _interval,
    block_codes,
    resample_multiplicities,
)

SOURCES: tuple[str, ...] = ("validation", "test", "both")
DECISION_METRICS: tuple[str, ...] = ("recall", "precision", "normalized_cost")


@dataclass(frozen=True)
class _ValidationFold:
    """Validation rows by decreasing score, with the end of each run of ties."""

    codes: np.ndarray
    n_blocks: int
    y: np.ndarray
    amounts: np.ndarray
    run_ends: np.ndarray
    thresholds: np.ndarray

    @classmethod
    def build(
        cls, y: np.ndarray, s: np.ndarray, blocks: ArrayLike, amounts: ArrayLike | None
    ) -> _ValidationFold:
        codes, n_blocks = block_codes(blocks)
        a = np.zeros(len(y)) if amounts is None else np.asarray(amounts, dtype=float)
        if len(codes) != len(y) or len(a) != len(y):
            raise ValueError("Blocks and amounts must have one value per row.")
        order = np.argsort(-s, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(s[order])), len(s) - 1]
        return cls(
            codes=codes[order],
            n_blocks=n_blocks,
            y=y[order].astype(float),
            amounts=a[order],
            run_ends=ends,
            thresholds=s[order][ends],
        )

    def cumulative(self, values: np.ndarray) -> np.ndarray:
        """Sum of ``values`` over the rows at or above each distinct score."""
        return np.cumsum(values)[self.run_ends]


def _weighted_threshold(
    fold: _ValidationFold, multiplicities: np.ndarray, config: EvaluationConfig
) -> float:
    w = multiplicities[fold.codes].astype(float)
    tp = fold.cumulative(w * fold.y)
    flagged = fold.cumulative(w)
    positives = tp[-1]
    if positives == 0 or positives == flagged[-1]:
        return np.nan
    strategy = config.threshold_strategy
    if strategy == "target_recall":
        first = np.argmax(tp / positives >= config.target_recall - 1e-12)
        return float(fold.thresholds[first])
    if strategy == "conformal_recall":
        rank = conformal_rank(int(positives), config.target_recall)
        if rank == 0:
            return -np.inf
        # The rank-th lowest fraud score is the (positives - rank + 1)-th highest
        first = np.argmax(tp >= positives - rank + 1)
        return float(fold.thresholds[first])
    if strategy == "amount_cost":
        caught = fold.cumulative(w * fold.y * fold.amounts)
        missed_all = caught[-1]
        cost = missed_all - caught + config.review_cost * flagged
    else:
        missed_all = config.cost_false_negative * positives
        cost = config.cost_false_negative * (positives - tp)
        cost += config.cost_false_positive * (flagged - tp)
    # Flagging nothing comes first, so ties keep the highest threshold
    best = int(np.argmin(np.r_[missed_all, cost]))
    return float("inf") if best == 0 else float(fold.thresholds[best - 1])


def bootstrap_thresholds(
    y_true: ArrayLike,
    y_score: ArrayLike,
    blocks: ArrayLike,
    config: EvaluationConfig,
    amounts: ArrayLike | None = None,
    n_resamples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Thresholds chosen on block bootstrap resamples of the validation fold.

    Parameters
    ----------
    y_true, y_score
        Validation labels and scores.
    blocks
        Resampling unit of each row, typically ``step``.
    config
        Threshold strategy, costs, and target recall.
    amounts
        Transaction amounts, required by the ``amount_cost`` strategy.
    n_resamples
        Number of bootstrap replicates.
    seed
        Seed of the resampling generator.

    Returns
    -------
    numpy.ndarray
        One threshold per replicate, equal to that of
        :func:`~fraud_detection.evaluation.thresholds.select_threshold` on the
        fold with its blocks repeated. Infinite when flagging nothing (or
        everything) is chosen, and NaN when the resample lacks a class.
    """
    if config.threshold_strategy == "amount_cost" and amounts is None:
        raise ValueError("The amount_cost strategy needs transaction amounts.")
    y, s = _validate(y_true, y_score)
    fold = _ValidationFold.build(y, s, blocks, amounts)
    multiplicities = resample_multiplicities(
        fold.n_blocks, n_resamples, np.random.default_rng([seed, 1])
    )
    return np.array([_weighted_threshold(fold, m, config) for m in multiplicities])


def _confusion_at(y: np.ndarray, s: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    # Columns as in _block_confusion: tp, fp, fn, tn
    order = np.argsort(-s, kind="stable")
    tp_through = np.r_[0.0, np.cumsum(y[order])]
    n_flagged = np.searchsorted(-s[order], -thresholds, side="right")
    tp = tp_through[n_flagged]
    fn = tp_through[-1] - tp
    return np.stack([tp, n_flagged - tp, fn, len(y) - n_flagged - fn], axis=1)


def _resampled_confusion(
    y: np.ndarray,
    s: np.ndarray,
    codes: np.ndarray,
    multiplicities: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    n_blocks = multiplicities.shape[1]
    labels = y.astype(bool)
    # One replicate at a time: a weight matrix would hold replicates times rows
    rows = [
        m @ _block_confusion(labels, s >= t, codes, n_blocks)
        for m, t in zip(multiplicities, thresholds, strict=True)
    ]
    return np.array(rows, dtype=float).reshape(-1, 4)


def threshold_uncertainty(
    y_validation: ArrayLike,
    validation_scores: ArrayLike,
    validation_blocks: ArrayLike,
    y_test: ArrayLike,
    test_scores: ArrayLike,
    test_blocks: ArrayLike,
    config: EvaluationConfig,
    validation_amounts: ArrayLike | None = None,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Intervals of the threshold and of the test metrics by source of variation.

    Parameters
    ----------
    y_validation, validation_scores, validation_blocks
        Labels, scores, and steps of the fold the threshold is chosen on.
    y_test, test_scores, test_blocks
        Labels, scores, and steps of the evaluated fold.
    config
        Threshold strategy and costs.
    validation_amounts
        Validation amounts, required by the ``amount_cost`` strategy.
    n_resamples
        Number of bootstrap replicates.
    confidence
        Coverage of the percentile intervals, in (0, 1).
    seed
        Seed of the resampling generators.

    Returns
    -------
    pandas.DataFrame
        One row per quantity (``threshold`` and :data:`DECISION_METRICS`) and
        source in :data:`SOURCES`, with the columns ``estimate``, ``lower``,
        ``upper``, ``std_error``, and ``n_valid``. The threshold varies with
        the validation fold only. Replicates with an infinite threshold count
        for the metrics but not for the interval of the threshold.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    observed = select_threshold(
        y_validation, validation_scores, config, validation_amounts
    ).threshold
    drawn = bootstrap_thresholds(
        y_validation,
        validation_scores,
        validation_blocks,
        config,
        validation_amounts,
        n_resamples,
        seed,
    )
    y, s = _validate(y_test, test_scores)
    codes, n_blocks = block_codes(test_blocks)
    if len(codes) != len(y):
        raise ValueError("test_blocks must have one label per row.")
    # Same stream as bootstrap_metrics, so the test rows match its intervals
    multiplicities = resample_multiplicities(
        n_blocks, n_resamples, np.random.default_rng(seed)
    )
    per_block = _block_confusion(y.astype(bool), s >= observed, codes, n_blocks)
    usable = ~np.isnan(drawn)
    thresholds = drawn[usable]
    confusion = {
        "validation": _confusion_at(y, s, thresholds),
        "test": multiplicities @ per_block,
        "both": _resampled_confusion(y, s, codes, multiplicities[usable], thresholds),
    }
    costs = (config.cost_false_positive, config.cost_false_negative)
    estimates = _decision_metrics(per_block.sum(axis=0, keepdims=True), *costs)
    replicates = {
        source: _decision_metrics(table, *costs) for source, table in confusion.items()
    }
    rows = [
        {
            "quantity": "threshold",
            "source": "validation",
            **asdict(_interval(float(observed), drawn, confidence)),
        }
    ]
    rows += [
        {
            "quantity": metric,
            "source": source,
            **asdict(
                _interval(
                    float(estimates[metric][0]), replicates[source][metric], confidence
                )
            ),
        }
        for metric in DECISION_METRICS
        for source in SOURCES
    ]
    return pd.DataFrame(rows)


__all__ = [
    "DECISION_METRICS",
    "SOURCES",
    "bootstrap_thresholds",
    "threshold_uncertainty",
]

r"""Cost handling in training against cost handling at the threshold.

Two ways of making a model act on amount-dependent costs are compared on the
same chronological folds, with the same model family, hyperparameters, and
seed:

``threshold_only``
    The model is trained with the configured rebalancing and no cost
    information; costs enter only through the threshold, chosen on
    validation as the minimiser of the amount-weighted cost (Elkan, 2001).
``amount_weighted``
    The training fold is not rebalanced, and each row is weighted by the cost
    of misclassifying it (:mod:`fraud_detection.data.cost_weights`), so the
    learner trades errors in proportion to their cost (Zadrozny et al.,
    2003). The threshold is chosen in the same way.

Both arms are evaluated once on the test fold. A missed fraud costs its
amount and every alert costs the review cost :math:`c_r`, so the cost of a
decision rule is a sum over rows,
:math:`C = \sum_i \ell_i`, with
:math:`\ell_i = a_i \, y_i (1 - \hat{y}_i) + c_r \, \hat{y}_i`. The paired
difference :math:`\Delta = C_{weighted} - C_{threshold}` is therefore a sum of
per-step differences :math:`d_b`, and its block bootstrap replicate under step
multiplicities :math:`m_b` is :math:`\sum_b m_b d_b`. A negative
:math:`\Delta` favours weighted training.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.config import EvaluationConfig, ResamplingConfig
from fraud_detection.data.cost_weights import weight_by_amount
from fraud_detection.data.resample import (
    ModelingFolds,
    ResampledFold,
    prepare_modeling_folds,
)
from fraud_detection.data.split import TimeSplit
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import (
    apply_threshold,
    evaluate_threshold,
    select_threshold,
)
from fraud_detection.evaluation.uncertainty import (
    BootstrapInterval,
    _interval,
    block_codes,
    resample_multiplicities,
)
from fraud_detection.models.base import fit_model

ARMS: tuple[str, ...] = ("threshold_only", "amount_weighted")


@dataclass(frozen=True)
class CostHandlingComparison:
    """Test results of the two arms and the paired cost difference.

    Attributes
    ----------
    table
        One row per arm, indexed by arm name.
    cost_difference
        Test amount cost of ``amount_weighted`` minus that of
        ``threshold_only``, with its block bootstrap interval; ``None`` when
        bootstrapping is disabled.
    share_not_negative
        Share of valid replicates in which weighted training is not cheaper.
    """

    table: pd.DataFrame
    cost_difference: BootstrapInterval | None
    share_not_negative: float | None


def row_costs(
    y_true: ArrayLike, decisions: ArrayLike, amounts: ArrayLike, review_cost: float
) -> np.ndarray:
    """Cost of each row under binary decisions.

    Parameters
    ----------
    y_true
        Binary labels.
    decisions
        Binary decisions, 1 meaning flagged.
    amounts
        Transaction amounts; a missed fraud costs its amount.
    review_cost
        Cost of one alert.

    Returns
    -------
    numpy.ndarray
        Per-row cost, summing to the amount-weighted cost of the rule.
    """
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(decisions).astype(bool)
    a = np.asarray(amounts, dtype="float64")
    if not y.shape == flagged.shape == a.shape:
        raise ValueError("Labels, decisions, and amounts must have equal length.")
    return np.where(y & ~flagged, a, 0.0) + review_cost * flagged


def paired_cost_difference(
    costs_a: ArrayLike,
    costs_b: ArrayLike,
    blocks: ArrayLike,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[BootstrapInterval, float]:
    """Paired block bootstrap of a difference in total cost.

    Parameters
    ----------
    costs_a, costs_b
        Per-row costs of two decision rules on the same rows.
    blocks
        Resampling unit of each row, typically ``step``.
    n_resamples
        Number of bootstrap replicates.
    confidence
        Coverage of the percentile interval, in (0, 1).
    seed
        Seed of the resampling generator.

    Returns
    -------
    tuple
        Interval of ``sum(costs_a) - sum(costs_b)`` and the share of
        replicates in which the difference is not negative.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    diff = np.asarray(costs_a, dtype="float64") - np.asarray(costs_b, dtype="float64")
    codes, n_blocks = block_codes(blocks)
    if diff.ndim != 1 or len(codes) != len(diff):
        raise ValueError("Costs and blocks must have one value per row.")
    per_block = np.bincount(codes, weights=diff, minlength=n_blocks)
    multiplicities = resample_multiplicities(
        n_blocks, n_resamples, np.random.default_rng(seed)
    )
    replicates = multiplicities @ per_block
    interval = _interval(float(diff.sum()), replicates, confidence)
    return interval, float(np.mean(replicates >= 0))


def _arm_training_fold(
    arm: str,
    split: TimeSplit,
    features: Sequence[str],
    target: str,
    resampling: ResamplingConfig,
    review_cost: float,
    clip_quantile: float,
    seed: int,
) -> tuple[ResampledFold, ModelingFolds]:
    if arm == "threshold_only":
        folds = prepare_modeling_folds(split, features, target, resampling, seed)
        return folds.train, folds
    folds = prepare_modeling_folds(
        split, features, target, ResamplingConfig("none"), seed
    )
    amounts = split.train.loc[folds.train.X.index, "amount"]
    return weight_by_amount(folds.train, amounts, review_cost, clip_quantile), folds


def compare_cost_handling(
    split: TimeSplit,
    features: Sequence[str],
    target: str,
    evaluation: EvaluationConfig,
    resampling: ResamplingConfig,
    model_name: str = "xgboost",
    params: Mapping[str, Any] | None = None,
    clip_quantile: float = 0.99,
    time_column: str = "step",
    seed: int = 0,
) -> CostHandlingComparison:
    """Fit both arms and evaluate them on the test fold.

    Parameters
    ----------
    split
        Chronological folds of a table that holds the feature columns and
        ``amount``.
    features
        Model input columns.
    target
        Binary label column.
    evaluation
        Review cost, bootstrap settings, and confidence level. Both arms use
        the ``amount_cost`` threshold rule whatever the configured strategy.
    resampling
        Rebalancing of the ``threshold_only`` arm.
    model_name
        Model family from :data:`fraud_detection.models.base.MODEL_REGISTRY`.
    params
        Hyperparameters shared by both arms.
    clip_quantile
        Cap on the fraud weights of the ``amount_weighted`` arm.
    time_column
        Step column used as the bootstrap block.
    seed
        Random state of the samplers, the models, and the bootstrap.

    Returns
    -------
    CostHandlingComparison
        Per-arm test table and the paired cost difference.
    """
    rule = replace(evaluation, threshold_strategy="amount_cost")
    rows: dict[str, dict[str, Any]] = {}
    costs: dict[str, np.ndarray] = {}
    test_amounts = split.test["amount"]
    for arm in ARMS:
        train, folds = _arm_training_fold(
            arm,
            split,
            features,
            target,
            resampling,
            rule.review_cost,
            clip_quantile,
            seed,
        )
        model = fit_model(
            model_name,
            train,
            folds.X_validation,
            folds.y_validation,
            params,
            seed=seed,
        )
        choice = select_threshold(
            folds.y_validation,
            model.predict_scores(folds.X_validation),
            rule,
            split.validation["amount"],
        )
        scores = model.predict_scores(folds.X_test)
        report = evaluate_threshold(folds.y_test, scores, choice, rule, test_amounts)
        fraud_amount = report["missed_amount"] + report["caught_amount"]
        rows[arm] = {
            "train_rows": len(train.y),
            "row_weights": train.row_weight is not None,
            "threshold": choice.threshold,
            "pr_auc": pr_auc(folds.y_test, scores),
            "recall": report["recall"],
            "precision": report["precision"],
            "amount_recall": report["caught_amount"] / fraud_amount
            if fraud_amount > 0
            else np.nan,
            "missed_amount": report["missed_amount"],
            "review_spend": report["review_spend"],
            "amount_cost": report["amount_cost"],
            "amount_normalized_cost": report["amount_normalized_cost"],
        }
        decisions = apply_threshold(scores, choice.threshold)
        costs[arm] = row_costs(folds.y_test, decisions, test_amounts, rule.review_cost)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "arm"
    if rule.bootstrap_resamples == 0:
        return CostHandlingComparison(table, None, None)
    interval, share = paired_cost_difference(
        costs["amount_weighted"],
        costs["threshold_only"],
        split.test[time_column],
        n_resamples=rule.bootstrap_resamples,
        confidence=rule.confidence_level,
        seed=seed,
    )
    return CostHandlingComparison(table, interval, share)

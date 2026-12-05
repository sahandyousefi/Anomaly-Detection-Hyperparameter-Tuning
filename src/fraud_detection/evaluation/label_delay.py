r"""Effect of delayed fraud labels on test performance.

Fraud labels are not known when a transaction occurs. They arrive after a
chargeback, a customer complaint, or an investigation, often weeks later. At
retraining time the most recent transactions therefore carry no confirmed
label, while the standard protocol assumes every training label is known.

The experiment withholds the labels of the last :math:`d` steps of the
training period, :math:`[T_{train} - d + 1,\ T_{train}]`, refits the model,
and measures the change in test PR-AUC relative to :math:`d = 0`. Three
treatments of the unlabelled rows are compared:

``drop``
    The rows are excluded from training. This is the policy of a team that
    trains only on matured labels.
``as_legitimate``
    Every unlabelled row is treated as legitimate, so the frauds among them
    become false negatives in the training data. This is what happens when
    the label column is read before the labels have matured.
``pu_weighted``
    Positive-unlabelled correction (Elkan and Noto, 2008). Let :math:`s = 1`
    mark a fraud whose label has matured. A first model :math:`g(x)` of
    :math:`P(s = 1 \mid x)` is fitted on the ``as_legitimate`` labels without
    rebalancing. If matured frauds are a random sample of all frauds, so that
    :math:`c = P(s = 1 \mid y = 1)` does not depend on :math:`x`, then
    :math:`P(y = 1 \mid x) = g(x) / c`. The label frequency :math:`c` is
    estimated by the mean of :math:`g` over the validation frauds (the
    estimator :math:`e_1` of Elkan and Noto). Each unlabelled row enters the
    training fold twice, as a fraud with weight
    :math:`w(x) = \min\{g(x) / c, 1\}` and as legitimate with weight
    :math:`1 - w(x)`; matured rows keep their label and unit weight. Row
    weights do not survive undersampling or SMOTE, so this arm replaces them
    by class weighting at the configured ratio, computed on the weighted
    class totals.

The validation and test periods keep their labels, so the threshold is chosen
as in the standard protocol and only the training data change. The feature
table is not rebuilt: point-in-time features use transactions, not labels, so
they are unaffected by the delay. When ``evaluation.bootstrap_resamples`` is
positive, the difference to :math:`d = 0` is given a paired block bootstrap
interval over test steps (see :mod:`fraud_detection.evaluation.uncertainty`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.config import EvaluationConfig, ResamplingConfig
from fraud_detection.data.resample import (
    ModelingFolds,
    ResampledFold,
    prepare_modeling_folds,
)
from fraud_detection.data.split import TimeSplit
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import evaluate_threshold, select_threshold
from fraud_detection.evaluation.uncertainty import paired_pr_auc_difference
from fraud_detection.models.base import fit_model

DelayTreatment = Literal["drop", "as_legitimate", "pu_weighted"]

MIN_LABEL_FREQUENCY = 1e-3


def withhold_recent_labels(
    train: pd.DataFrame,
    delay_steps: int,
    target: str,
    treatment: DelayTreatment = "drop",
    time_column: str = "step",
) -> pd.DataFrame:
    """Training rows as they would look with labels delayed by ``delay_steps``.

    Parameters
    ----------
    train
        Training period of the feature table.
    delay_steps
        Number of most recent training steps whose labels are not yet known.
    target
        Binary label column.
    treatment
        ``drop`` removes the unlabelled rows; ``as_legitimate`` and
        ``pu_weighted`` keep them with label 0, the starting point of the
        positive-unlabelled correction.
    time_column
        Integer time index.

    Returns
    -------
    pandas.DataFrame
        A copy of ``train`` with the treatment applied.
    """
    if delay_steps < 0:
        raise ValueError("delay_steps must be non-negative.")
    if treatment not in get_args(DelayTreatment):
        raise ValueError(f"Unknown label-delay treatment: {treatment!r}.")
    unlabelled = _pending_mask(train, delay_steps, time_column)
    if treatment == "drop":
        return train.loc[~unlabelled].copy()
    delayed = train.copy()
    delayed.loc[unlabelled, target] = 0
    return delayed


def estimate_label_frequency(labelled_positive_scores: ArrayLike) -> float:
    r"""Estimate :math:`c = P(s = 1 \mid y = 1)` from held-out positives.

    Parameters
    ----------
    labelled_positive_scores
        Scores :math:`g(x)` of the non-traditional classifier on positives
        that were not used to fit it.

    Returns
    -------
    float
        The mean score (estimator :math:`e_1` of Elkan and Noto, 2008),
        clipped to ``[MIN_LABEL_FREQUENCY, 1]``.
    """
    scores = np.asarray(labelled_positive_scores, dtype="float64")
    if scores.size == 0:
        raise ValueError("At least one held-out positive is needed to estimate c.")
    return float(np.clip(scores.mean(), MIN_LABEL_FREQUENCY, 1.0))


def pending_label_weights(scores: ArrayLike, label_frequency: float) -> np.ndarray:
    r"""Fraud weight :math:`\min\{g(x) / c, 1\}` of rows with pending labels.

    Parameters
    ----------
    scores
        :math:`g(x)`, the estimate of :math:`P(s = 1 \mid x)`.
    label_frequency
        :math:`c` in ``(0, 1]``.

    Returns
    -------
    numpy.ndarray
        Estimated :math:`P(y = 1 \mid x)` in ``[0, 1]``.
    """
    if not 0 < label_frequency <= 1:
        raise ValueError("label_frequency must be in (0, 1].")
    g = np.asarray(scores, dtype="float64")
    return np.clip(g / label_frequency, 0.0, 1.0)


def _pending_mask(
    train: pd.DataFrame, delay_steps: int, time_column: str
) -> np.ndarray:
    cutoff = int(train[time_column].max()) - delay_steps
    return train[time_column].to_numpy() > cutoff


def pu_weighted_folds(
    split: TimeSplit,
    delay_steps: int,
    features: Sequence[str],
    target: str,
    model_name: str,
    params: Mapping[str, Any],
    resampling: ResamplingConfig,
    time_column: str = "step",
    seed: int = 0,
) -> tuple[ModelingFolds, float]:
    """Modelling folds with the positive-unlabelled correction applied.

    Parameters
    ----------
    split
        Chronological split with matured labels throughout.
    delay_steps
        Number of most recent training steps whose labels are pending.
    features, target
        Model input columns and label column.
    model_name, params
        Model family and hyperparameters, used for :math:`g` and the final
        model alike.
    resampling
        Rebalancing of the final model; undersampling and SMOTE are replaced
        by class weighting at the same ratio.
    time_column
        Integer time index.
    seed
        Random state of the first model.

    Returns
    -------
    tuple of ModelingFolds and float
        The folds, whose training part holds the weighted duplicates, and
        the estimated label frequency :math:`c`.
    """
    columns = list(features)
    pending = _pending_mask(split.train, delay_steps, time_column)
    X = split.train[columns]
    observed = split.train[target].where(~pending, 0).astype("int64")
    validation_X = split.validation[columns]
    validation_y = split.validation[target]
    first = fit_model(
        model_name,
        ResampledFold(X=X, y=observed),
        validation_X,
        validation_y,
        params,
        seed=seed,
    )
    held_out = np.asarray(first.predict_scores(validation_X), dtype="float64")
    c = estimate_label_frequency(held_out[validation_y.to_numpy() == 1])
    w = pending_label_weights(first.predict_scores(X.loc[pending]), c)

    n_pending = int(pending.sum())
    train_X = pd.concat([X.loc[~pending], X.loc[pending], X.loc[pending]])
    train_y = pd.Series(
        np.r_[
            split.train[target].to_numpy()[~pending],
            np.ones(n_pending, dtype="int64"),
            np.zeros(n_pending, dtype="int64"),
        ],
        name=target,
    )
    row_weight = np.r_[np.ones(int((~pending).sum())), w, 1.0 - w]
    labels = train_y.to_numpy()
    positive = float(row_weight[labels == 1].sum())
    negative = float(row_weight[labels == 0].sum())
    if positive <= 0 or negative <= 0:
        raise ValueError("The weighted training fold must contain both classes.")
    scale = (
        1.0
        if resampling.method == "none"
        else resampling.sampling_strategy * negative / positive
    )
    train = ResampledFold(
        X=train_X.reset_index(drop=True),
        y=train_y,
        scale_pos_weight=scale,
        row_weight=row_weight,
    )
    folds = ModelingFolds(
        train=train,
        X_validation=validation_X,
        y_validation=validation_y,
        X_test=split.test[columns],
        y_test=split.test[target],
    )
    return folds, c


def _fit_and_score(
    folds: ModelingFolds,
    validation_amounts: pd.Series,
    model_name: str,
    params: Mapping[str, Any],
    evaluation: EvaluationConfig,
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    model = fit_model(
        model_name,
        folds.train,
        folds.X_validation,
        folds.y_validation,
        params,
        seed=seed,
    )
    choice = select_threshold(
        folds.y_validation,
        model.predict_scores(folds.X_validation),
        evaluation,
        validation_amounts,
    )
    scores = np.asarray(model.predict_scores(folds.X_test), dtype="float64")
    report = evaluate_threshold(folds.y_test, scores, choice, evaluation)
    return {
        "test_pr_auc": pr_auc(folds.y_test, scores),
        "test_recall": report["recall"],
        "test_precision": report["precision"],
        "test_normalized_cost": report["normalized_cost"],
    }, scores


def label_delay_experiment(
    split: TimeSplit,
    features: Sequence[str],
    target: str,
    model_name: str,
    params: Mapping[str, Any],
    evaluation: EvaluationConfig,
    resampling: ResamplingConfig,
    delays: Sequence[int] = (0, 24, 48, 96),
    treatment: DelayTreatment = "drop",
    time_column: str = "step",
    seed: int = 0,
) -> pd.DataFrame:
    """Refit and evaluate the model for each label delay.

    Parameters
    ----------
    split
        Chronological split of the feature table.
    features
        Model input columns.
    target
        Binary label column.
    model_name, params
        Model family and hyperparameters.
    evaluation
        Threshold strategy, costs, and bootstrap settings.
    resampling
        Rebalancing of the training period, applied after the delay.
    delays
        Label delays in steps. Zero is added if missing, as the reference.
    treatment
        Handling of the unlabelled rows, see :func:`withhold_recent_labels`.
    time_column
        Integer time index.
    seed
        Seed of resampling, model fitting, and the bootstrap.

    Returns
    -------
    pandas.DataFrame
        One row per delay, indexed by ``delay_steps``, with the number of
        training rows and frauds used, the number of frauds hidden by the
        delay, test PR-AUC and its change from delay zero, and recall,
        precision, and normalised cost at the validation threshold. The
        column ``label_frequency`` holds the estimate of :math:`c` for the
        ``pu_weighted`` treatment and is NaN otherwise. With
        bootstrap resampling enabled, ``delta_lower``, ``delta_upper``, and
        ``share_delayed_better`` (share of replicates in which the delayed
        model has the higher PR-AUC) are added.
    """
    train_steps = split.train[time_column].nunique()
    ordered = sorted({0, *delays})
    if ordered[0] < 0 or ordered[-1] >= train_steps:
        raise ValueError(
            f"Delays must lie in [0, {train_steps - 1}], the training period "
            f"spans {train_steps} steps."
        )
    total_frauds = int(split.train[target].sum())
    rows, scores = [], {}
    for delay in ordered:
        train = withhold_recent_labels(
            split.train, delay, target, treatment, time_column
        )
        used = int(train[target].sum())
        label_frequency = float("nan")
        if treatment == "pu_weighted" and delay > 0:
            folds, label_frequency = pu_weighted_folds(
                split,
                delay,
                features,
                target,
                model_name,
                params,
                resampling,
                time_column,
                seed,
            )
        else:
            folds = prepare_modeling_folds(
                replace(split, train=train), features, target, resampling, seed
            )
        metrics, scores[delay] = _fit_and_score(
            folds, split.validation["amount"], model_name, params, evaluation, seed
        )
        rows.append(
            {
                "delay_steps": delay,
                "treatment": treatment,
                "train_rows": len(train),
                "train_frauds": used,
                "hidden_frauds": total_frauds - used,
                "label_frequency": label_frequency,
                **metrics,
            }
        )
    table = pd.DataFrame(rows).set_index("delay_steps")
    table.insert(
        table.columns.get_loc("test_pr_auc") + 1,
        "delta_pr_auc",
        table["test_pr_auc"] - table.loc[0, "test_pr_auc"],
    )
    if evaluation.bootstrap_resamples > 0:
        _add_intervals(table, split, target, scores, evaluation, time_column, seed)
    return table


def _add_intervals(
    table: pd.DataFrame,
    split: TimeSplit,
    target: str,
    scores: Mapping[int, np.ndarray],
    evaluation: EvaluationConfig,
    time_column: str,
    seed: int,
) -> None:
    y, blocks = split.test[target], split.test[time_column]
    lower, upper, share = [], [], []
    for delay in table.index:
        if delay == 0:
            lower.append(0.0)
            upper.append(0.0)
            share.append(np.nan)
            continue
        diff = paired_pr_auc_difference(
            y,
            scores[delay],
            scores[0],
            blocks,
            evaluation.bootstrap_resamples,
            evaluation.confidence_level,
            seed,
        )
        lower.append(diff.interval.lower)
        upper.append(diff.interval.upper)
        # The difference is delayed minus reference
        share.append(1.0 - diff.share_not_positive)
    table["delta_lower"] = lower
    table["delta_upper"] = upper
    table["share_delayed_better"] = share


__all__ = [
    "DelayTreatment",
    "estimate_label_frequency",
    "label_delay_experiment",
    "pending_label_weights",
    "pu_weighted_folds",
    "withhold_recent_labels",
]

r"""Effect of delayed fraud labels on test performance.

Fraud labels are not known when a transaction occurs. They arrive after a
chargeback, a customer complaint, or an investigation, often weeks later. At
retraining time the most recent transactions therefore carry no confirmed
label, while the standard protocol assumes every training label is known.

The experiment withholds the labels of the last :math:`d` steps of the
training period, :math:`[T_{train} - d + 1,\ T_{train}]`, refits the model,
and measures the change in test PR-AUC relative to :math:`d = 0`. Two
treatments of the unlabelled rows are compared:

``drop``
    The rows are excluded from training. This is the policy of a team that
    trains only on matured labels.
``as_legitimate``
    Every unlabelled row is treated as legitimate, so the frauds among them
    become false negatives in the training data. This is what happens when
    the label column is read before the labels have matured.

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

from fraud_detection.config import EvaluationConfig, ResamplingConfig
from fraud_detection.data.resample import prepare_modeling_folds
from fraud_detection.data.split import TimeSplit
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import evaluate_threshold, select_threshold
from fraud_detection.evaluation.uncertainty import paired_pr_auc_difference
from fraud_detection.models.base import fit_model

DelayTreatment = Literal["drop", "as_legitimate"]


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
        ``drop`` removes the unlabelled rows; ``as_legitimate`` keeps them
        with label 0.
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
    cutoff = int(train[time_column].max()) - delay_steps
    unlabelled = train[time_column].to_numpy() > cutoff
    if treatment == "drop":
        return train.loc[~unlabelled].copy()
    delayed = train.copy()
    delayed.loc[unlabelled, target] = 0
    return delayed


def _fit_and_score(
    split: TimeSplit,
    features: Sequence[str],
    target: str,
    model_name: str,
    params: Mapping[str, Any],
    evaluation: EvaluationConfig,
    resampling: ResamplingConfig,
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    folds = prepare_modeling_folds(split, features, target, resampling, seed)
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
        split.validation["amount"],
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
        precision, and normalised cost at the validation threshold. With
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
        metrics, scores[delay] = _fit_and_score(
            replace(split, train=train),
            features,
            target,
            model_name,
            params,
            evaluation,
            resampling,
            seed,
        )
        rows.append(
            {
                "delay_steps": delay,
                "treatment": treatment,
                "train_rows": len(train),
                "train_frauds": used,
                "hidden_frauds": total_frauds - used,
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
    "label_delay_experiment",
    "withhold_recent_labels",
]

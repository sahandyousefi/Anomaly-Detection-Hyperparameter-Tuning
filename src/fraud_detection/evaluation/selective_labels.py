r"""Retraining when only reviewed transactions receive labels.

A deployed model decides which transactions are reviewed, and in operation
the reviews are the main source of new labels. A model retrained on them
learns from a sample selected by its predecessor: frauds that the incumbent
missed stay unlabelled, and treating them as legitimate teaches the next
model to miss them as well (Lakkaraju et al., 2017).

The simulation cuts the training fold at a step into a historic period, whose
labels are all known, and a labelling period that follows it. An incumbent
model fitted on the historic period scores the labelling period at a
threshold chosen on the validation fold; its alerts :math:`A` are reviewed.
A stratified random audit (:mod:`fraud_detection.evaluation.audit_sampling`)
labels :math:`n_h` of the :math:`N_h` unflagged rows of score stratum
:math:`h`. Each treatment then refits the model on the historic period plus
rows of the labelling period:

``reviewed_only``
    the alerts only; unreviewed rows are dropped.
``unreviewed_negative``
    every row, with the unreviewed rows labelled legitimate, which is the
    usual practice when no audit exists.
``reviewed_plus_audit``
    the alerts and the audited rows, each audited row weighted by its inverse
    inclusion probability :math:`N_h / n_h`, so that the weighted labelling
    period estimates the full one (Horvitz and Thompson, 1952).
``full_labels``
    every row with its true label, the reference that an operating system
    cannot observe.

All treatments use the same model family, hyperparameters, and seed, and are
trained without rebalancing so that the design weights are the only row
weights. The validation and test folds keep their full labels: each refit
chooses its threshold on validation with the configured rule and is
evaluated once on test, so the comparison isolates the effect of the labels
available for training.

References
----------
Horvitz, D. G., and Thompson, D. J. (1952). A generalization of sampling
without replacement from a finite universe. Journal of the American
Statistical Association, 47(260), 663-685.

Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., and Mullainathan, S.
(2017). The selective labels problem: evaluating algorithmic predictions in
the presence of unobservables. Proceedings of the 23rd ACM SIGKDD
International Conference on Knowledge Discovery and Data Mining, 275-284.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.config import EvaluationConfig
from fraud_detection.data.resample import ResampledFold
from fraud_detection.data.split import TimeSplit
from fraud_detection.evaluation.audit_sampling import (
    allocate_sample,
    anticipated_std,
    draw_audit_sample,
    score_strata,
)
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import (
    apply_threshold,
    evaluate_threshold,
    select_threshold,
)
from fraud_detection.models.base import FraudModel, fit_model

TREATMENTS: tuple[str, ...] = (
    "reviewed_only",
    "unreviewed_negative",
    "reviewed_plus_audit",
    "full_labels",
)
DEFAULT_AUDIT_SIZE = 500


@dataclass(frozen=True)
class LabellingPeriod:
    """Rows of the labelling period and the labels each treatment can see.

    Attributes
    ----------
    rows
        Index labels of the labelling period, in the training fold.
    alerted
        Whether the incumbent flagged each row.
    audited
        Whether each row was drawn into the audit sample.
    design_weight
        Inverse inclusion probability of each audited row, 1 for alerts, and
        0 for rows that received no label.
    summary
        Sizes of the two periods, the incumbent threshold, and the frauds in
        the alerts, the audit, and the whole labelling period.
    """

    rows: pd.Index
    alerted: np.ndarray
    audited: np.ndarray
    design_weight: np.ndarray
    summary: dict[str, Any]


@dataclass(frozen=True)
class SelectiveLabelsResult:
    """Labelling period and the test results of each refit.

    Attributes
    ----------
    labelling
        The simulated labelling period.
    table
        One row per treatment, indexed by treatment name.
    test_scores
        Test scores of each refit, keyed by treatment.
    """

    labelling: LabellingPeriod
    table: pd.DataFrame
    test_scores: dict[str, np.ndarray]


def labelling_cutoff(steps: pd.Series, labelling_share: float) -> int:
    """First step of the labelling period.

    Parameters
    ----------
    steps
        Step of every training row.
    labelling_share
        Approximate share of the training rows placed in the labelling
        period, in (0, 1).

    Returns
    -------
    int
        Smallest step of the labelling period. Whole steps stay together.
    """
    if not 0 < labelling_share < 1:
        raise ValueError("labelling_share must be in (0, 1).")
    unique = np.sort(steps.unique())
    if len(unique) < 2:
        raise ValueError("The training fold needs at least two steps.")
    cutoff = float(np.quantile(steps.to_numpy(), 1 - labelling_share))
    position = int(np.searchsorted(unique, cutoff, side="right"))
    return int(unique[min(max(position, 1), len(unique) - 1)])


def _fit(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    weights: np.ndarray | None,
    split: TimeSplit,
    features: Sequence[str],
    target: str,
    params: Mapping[str, Any] | None,
    seed: int,
) -> FraudModel:
    fold = ResampledFold(X=X, y=y, row_weight=weights)
    return fit_model(
        model_name,
        fold,
        split.validation[list(features)],
        split.validation[target],
        params,
        seed=seed,
    )


def simulate_labelling(
    split: TimeSplit,
    features: Sequence[str],
    target: str,
    evaluation: EvaluationConfig,
    model_name: str = "xgboost",
    params: Mapping[str, Any] | None = None,
    labelling_share: float = 0.4,
    time_column: str = "step",
    seed: int = 0,
) -> LabellingPeriod:
    """Fit the incumbent and decide which labelling-period rows are labelled.

    Parameters
    ----------
    split
        Chronological folds of a feature table.
    features
        Model input columns.
    target
        Binary label column.
    evaluation
        Threshold rule, costs, and audit size and strata. Without
        ``audit_sample_size``, :data:`DEFAULT_AUDIT_SIZE` rows are audited.
    model_name
        Model family from :data:`fraud_detection.models.base.MODEL_REGISTRY`.
    params
        Hyperparameters of the incumbent.
    labelling_share
        Approximate share of the training rows in the labelling period.
    time_column
        Step column.
    seed
        Random state of the incumbent and of the audit draw.

    Returns
    -------
    LabellingPeriod
        Alerts, audit sample, and design weights of the labelling period.
    """
    train = split.train
    cutoff = labelling_cutoff(train[time_column], labelling_share)
    historic = train[train[time_column] < cutoff]
    period = train[train[time_column] >= cutoff]
    if historic[target].nunique() < 2:
        raise ValueError("The historic period must contain both classes.")
    X = list(features)
    incumbent = _fit(
        model_name,
        historic[X],
        historic[target],
        None,
        split,
        features,
        target,
        params,
        seed,
    )
    choice = select_threshold(
        split.validation[target],
        incumbent.predict_scores(split.validation[X]),
        evaluation,
        split.validation["amount"],
    )
    scores = incumbent.predict_scores(period[X])
    alerted = apply_threshold(scores, choice.threshold).astype(bool)

    unflagged = np.flatnonzero(~alerted)
    audit_size = evaluation.audit_sample_size or DEFAULT_AUDIT_SIZE
    n_audit = min(audit_size, len(unflagged))
    audited = np.zeros(len(period), dtype=bool)
    weight = alerted.astype("float64")
    if n_audit > 0:
        n_strata = max(1, min(evaluation.audit_strata, n_audit // 2))
        strata = score_strata(scores[unflagged], n_strata)
        sizes = np.bincount(strata)
        in_unit = bool(((scores >= 0) & (scores <= 1)).all())
        std = anticipated_std(scores[unflagged], strata) if in_unit else None
        alloc = allocate_sample(sizes, n_audit, stratum_std=std)
        picked = draw_audit_sample(strata, alloc, np.random.default_rng(seed))
        audited[unflagged[picked]] = True
        weight[unflagged[picked]] = (sizes / alloc)[strata[picked]]

    y = period[target].to_numpy()
    summary = {
        "cutoff_step": cutoff,
        "historic_rows": len(historic),
        "labelling_rows": len(period),
        "incumbent_threshold": choice.threshold,
        "alerts": int(alerted.sum()),
        "audited": int(audited.sum()),
        "frauds": int(y.sum()),
        "frauds_alerted": int(y[alerted].sum()),
        "frauds_audited": int(y[audited].sum()),
    }
    return LabellingPeriod(period.index, alerted, audited, weight, summary)


def treatment_rows(
    treatment: str,
    split: TimeSplit,
    labelling: LabellingPeriod,
    features: Sequence[str],
    target: str,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Training rows, labels, and row weights of one treatment.

    Parameters
    ----------
    treatment
        One of :data:`TREATMENTS`.
    split
        Chronological folds used by :func:`simulate_labelling`.
    labelling
        Output of :func:`simulate_labelling`.
    features
        Model input columns.
    target
        Binary label column.

    Returns
    -------
    tuple
        Features, labels, and per-row weights, historic rows first.
    """
    if treatment not in TREATMENTS:
        raise ValueError(f"Unknown treatment: {treatment!r}.")
    train = split.train
    historic = train.loc[~train.index.isin(labelling.rows)]
    period = train.loc[labelling.rows]
    y_period = period[target].copy()
    weight = np.ones(len(period))
    keep = np.ones(len(period), dtype=bool)
    if treatment == "reviewed_only":
        keep = labelling.alerted
    elif treatment == "unreviewed_negative":
        y_period[~labelling.alerted] = 0
    elif treatment == "reviewed_plus_audit":
        keep = labelling.alerted | labelling.audited
        weight = labelling.design_weight
    X = pd.concat([historic[list(features)], period.loc[keep, list(features)]])
    y = pd.concat([historic[target], y_period[keep]])
    w = np.concatenate([np.ones(len(historic)), weight[keep]])
    return X, y, w


def compare_selective_labels(
    split: TimeSplit,
    features: Sequence[str],
    target: str,
    evaluation: EvaluationConfig,
    model_name: str = "xgboost",
    params: Mapping[str, Any] | None = None,
    labelling_share: float = 0.4,
    time_column: str = "step",
    seed: int = 0,
) -> SelectiveLabelsResult:
    """Simulate the labelling period and refit under every treatment.

    Parameters
    ----------
    split
        Chronological folds of a feature table with ``amount``.
    features
        Model input columns.
    target
        Binary label column.
    evaluation
        Threshold rule, costs, and audit settings.
    model_name
        Model family shared by the incumbent and every refit.
    params
        Hyperparameters shared by the incumbent and every refit.
    labelling_share
        Approximate share of the training rows in the labelling period.
    time_column
        Step column.
    seed
        Random state of the models and the audit draw.

    Returns
    -------
    SelectiveLabelsResult
        Labelling period, per-treatment test table, and test scores.
    """
    labelling = simulate_labelling(
        split,
        features,
        target,
        evaluation,
        model_name,
        params,
        labelling_share,
        time_column,
        seed,
    )
    X_validation = split.validation[list(features)]
    X_test = split.test[list(features)]
    y_test = split.test[target]
    rows: dict[str, dict[str, Any]] = {}
    test_scores: dict[str, np.ndarray] = {}
    for treatment in TREATMENTS:
        X, y, w = treatment_rows(treatment, split, labelling, features, target)
        model = _fit(model_name, X, y, w, split, features, target, params, seed)
        choice = select_threshold(
            split.validation[target],
            model.predict_scores(X_validation),
            evaluation,
            split.validation["amount"],
        )
        scores = model.predict_scores(X_test)
        report = evaluate_threshold(y_test, scores, choice, evaluation)
        rows[treatment] = {
            "train_rows": len(y),
            "train_frauds": int(y.sum()),
            "weighted_rows": float(w.sum()),
            "threshold": choice.threshold,
            "pr_auc": pr_auc(y_test, scores),
            "recall": report["recall"],
            "precision": report["precision"],
            "cost": report["cost"],
            "normalized_cost": report["normalized_cost"],
        }
        test_scores[treatment] = scores
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "treatment"
    return SelectiveLabelsResult(labelling, table, test_scores)

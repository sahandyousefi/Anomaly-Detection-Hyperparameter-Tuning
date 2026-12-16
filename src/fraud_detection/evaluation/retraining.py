r"""Retraining cadence over a fixed evaluation horizon.

The backtest refits the model for every test window, which answers how well
the pipeline performs when it is always current. A deployed model is
retrained on a schedule, and between refits it scores transactions from a
period it has not seen. This module simulates retraining every :math:`r`
steps over the last :math:`H` steps of the log and compares it with a static
model fitted once at the start of the horizon.

The horizon :math:`[\tau_H, \tau_{max}]` is cut into evaluation windows of
:math:`w` steps. A policy with cadence :math:`r` refits at the origins
:math:`o_j = \tau_H + j r`; :math:`r = 0` denotes the static policy with the
single origin :math:`\tau_H`. A refit at origin :math:`o` uses

.. math::

    \text{train} = [\tau_0,\ o - v - 1], \qquad
    \text{validation} = [o - v,\ o - 1],

chooses the threshold on validation, and scores every window from :math:`o`
until the next refit. Cadences are multiples of :math:`w`, so each window is
scored by one model. A refit whose training or validation period lacks one
class fails, and the model in force is kept, as a scheduler would.

With a label delay of :math:`d` steps, only the labels of steps before
:math:`o - d` have matured at the origin, so both periods move back by
:math:`d`:

.. math::

    \text{train} = [\tau_0,\ o - d - v - 1], \qquad
    \text{validation} = [o - d - v,\ o - d - 1].

The rows of the last :math:`d` steps are not used, which is the ``drop``
treatment of :mod:`fraud_detection.evaluation.label_delay` applied to both
periods. With :math:`d = 0` the labels of every step before the origin are
known.

A drift-triggered policy (cadence :data:`DRIFT`) refits only when the
monitoring of the model in force raises an alarm. Its reference is the
per-step mean score of the model on its own validation period; the per-step
mean scores of the windows it has scored since its origin follow, and the
two-sided Page-Hinkley test of
:func:`~fraud_detection.monitoring.change_detection.detect_changes` runs on
the concatenated series. An alarm in a window schedules a refit at the start
of the next window, so each window is still scored by one model. The mean
score needs no labels, so the trigger is available at scoring time, while the
refit itself is subject to the label delay below.

Per window, the table gives PR-AUC, recall, precision, and the
misclassification cost at the model's own threshold. The summary pools the
confusion counts over the horizon: total cost, its difference from the
static policy, pooled recall and precision, and the number of refits. Refits
at the same origin are identical across policies, so each is fitted once.

With :math:`c^r_\tau` the cost of policy :math:`r` in step :math:`\tau`, the
cost difference from the static policy is
:math:`D_r = \sum_\tau (c^r_\tau - c^0_\tau)`. Its interval comes from a
paired block bootstrap over the steps of the horizon: a replicate draws
multiplicities :math:`m_\tau` and gives
:math:`D^\ast_r = \sum_\tau m_\tau (c^r_\tau - c^0_\tau)`, with the same
multiplicities for every policy. The fitted models, their thresholds, and the
refit times are held fixed, so the interval describes the sampling of
transactions in the horizon and not the variation of training.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.config import EvaluationConfig, ResamplingConfig
from fraud_detection.data.resample import prepare_modeling_folds
from fraud_detection.data.split import StepBoundaries, split_by_boundaries
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import (
    ThresholdChoice,
    apply_threshold,
    evaluate_threshold,
    select_threshold,
)
from fraud_detection.evaluation.uncertainty import _interval, resample_multiplicities
from fraud_detection.models.base import FraudModel, fit_model
from fraud_detection.monitoring.change_detection import (
    DEFAULT_DELTA,
    DEFAULT_THRESHOLD,
    detect_changes,
)

STATIC = 0
DRIFT = -1


@dataclass(frozen=True)
class RetrainingSettings:
    """Horizon, window length, and cadences of the simulation.

    Attributes
    ----------
    horizon_steps
        Length :math:`H` of the evaluation horizon at the end of the log.
    window_steps
        Length :math:`w` of each evaluation window; divides ``horizon_steps``.
    validation_steps
        Length :math:`v` of the validation period before each origin.
    cadences
        Refit intervals :math:`r` in steps; 0 is the static policy and -1 the
        drift-triggered policy. Positive cadences are multiples of
        ``window_steps``.
    min_train_steps
        Minimum length of the training period at the first origin.
    label_delay_steps
        Number of steps :math:`d` before each origin whose labels have not
        matured.
    drift_delta, drift_threshold
        Page-Hinkley allowance and alarm threshold of the drift-triggered
        policy, in reference standard deviations.
    """

    horizon_steps: int = 144
    window_steps: int = 24
    validation_steps: int = 48
    cadences: tuple[int, ...] = (STATIC, 24, 72, DRIFT)
    min_train_steps: int = 24
    label_delay_steps: int = 0
    drift_delta: float = DEFAULT_DELTA
    drift_threshold: float = DEFAULT_THRESHOLD

    def __post_init__(self) -> None:
        lengths = (self.horizon_steps, self.window_steps, self.validation_steps)
        if min(lengths) < 1 or self.min_train_steps < 1:
            raise ValueError("Horizon, window, and period lengths must be positive.")
        if self.label_delay_steps < 0:
            raise ValueError("label_delay_steps must be non-negative.")
        if self.drift_delta < 0 or self.drift_threshold <= 0:
            raise ValueError(
                "drift_delta must be non-negative and drift_threshold positive."
            )
        if self.horizon_steps % self.window_steps:
            raise ValueError("window_steps must divide horizon_steps.")
        if not self.cadences:
            raise ValueError("At least one cadence is required.")
        for cadence in self.cadences:
            if cadence == DRIFT:
                continue
            if cadence < 0 or cadence % self.window_steps:
                raise ValueError(
                    f"Cadence {cadence} is not {DRIFT}, 0, or a positive multiple "
                    f"of window_steps ({self.window_steps})."
                )


@dataclass(frozen=True)
class RetrainingResult:
    """Outcome of the simulation per window and per step.

    Attributes
    ----------
    windows
        One row per cadence and window with the window bounds, the origin
        and age (steps since the refit) of the model in force, the window
        size and fraud count, whether a drift alarm was raised in the window
        (always false for scheduled policies), the threshold, PR-AUC, recall,
        precision, cost, normalised cost, and the confusion counts ``tp``,
        ``fp``, ``fn``.
    step_costs
        Misclassification cost per step of the horizon (index) and cadence
        (columns), zero in steps without transactions.
    """

    windows: pd.DataFrame
    step_costs: pd.DataFrame


@dataclass(frozen=True)
class _Refit:
    model: FraudModel
    choice: ThresholdChoice
    # Per-step mean validation score, the reference of drift monitoring
    reference: pd.Series


def retraining_origins(start: int, end: int, cadence: int) -> list[int]:
    """Refit origins of a policy over the horizon ``[start, end]``.

    Parameters
    ----------
    start, end
        Inclusive step bounds of the horizon.
    cadence
        Refit interval; 0 gives the static policy.

    Returns
    -------
    list of int
        Origins in increasing order, the first being ``start``. The
        drift-triggered policy has only ``start`` as a scheduled origin.
    """
    if cadence in (STATIC, DRIFT):
        return [start]
    return list(range(start, end + 1, cadence))


def _refit(
    table: pd.DataFrame,
    origin: int,
    first_step: int,
    features: Sequence[str],
    target: str,
    model_name: str,
    params: Mapping[str, Any],
    evaluation: EvaluationConfig,
    resampling: ResamplingConfig,
    validation_steps: int,
    label_delay_steps: int,
    time_column: str,
    seed: int,
) -> _Refit | None:
    labelled_end = origin - label_delay_steps - 1
    bounds = StepBoundaries(
        train_start=first_step,
        train_end=labelled_end - validation_steps,
        validation_start=labelled_end - validation_steps + 1,
        validation_end=labelled_end,
        test_start=origin,
        test_end=origin - 1,
    )
    split = split_by_boundaries(table, bounds, time_column)
    if split.train[target].nunique() < 2 or split.validation[target].nunique() < 2:
        return None
    folds = prepare_modeling_folds(split, features, target, resampling, seed)
    model = fit_model(
        model_name,
        folds.train,
        folds.X_validation,
        folds.y_validation,
        params,
        seed=seed,
    )
    validation_scores = np.asarray(model.predict_scores(folds.X_validation))
    choice = select_threshold(
        folds.y_validation, validation_scores, evaluation, split.validation["amount"]
    )
    reference = _step_means(validation_scores, split.validation[time_column])
    return _Refit(model, choice, reference)


def _step_means(scores: np.ndarray, steps: pd.Series) -> pd.Series:
    return pd.Series(scores, name="mean_score").groupby(steps.to_numpy()).mean()


def _drift_alarm(
    reference: pd.Series, monitored: list[pd.Series], settings: RetrainingSettings
) -> bool:
    current = pd.concat(monitored) if monitored else reference.iloc[:0]
    if current.empty or reference.empty:
        return False
    changes = detect_changes(
        reference.to_frame(),
        current.to_frame(),
        columns=("mean_score",),
        delta=settings.drift_delta,
        threshold=settings.drift_threshold,
    )
    return bool(changes["current_alarms"].sum() > 0)


def _score_window(
    window: pd.DataFrame,
    refit: _Refit,
    features: Sequence[str],
    target: str,
    evaluation: EvaluationConfig,
    time_column: str,
) -> tuple[dict[str, float], pd.Series, pd.Series]:
    y = window[target].to_numpy()
    if y.size == 0:
        undefined = ("pr_auc", "recall", "precision", "normalized_cost")
        empty = {
            "threshold": refit.choice.threshold,
            **dict.fromkeys(undefined, np.nan),
            "cost": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        return empty, refit.reference.iloc[:0], refit.reference.iloc[:0]
    scores = np.asarray(refit.model.predict_scores(window[list(features)]))
    report = evaluate_threshold(y, scores, refit.choice, evaluation)
    metrics = {
        "threshold": refit.choice.threshold,
        "pr_auc": pr_auc(y, scores) if 0 < y.sum() < len(y) else np.nan,
        "recall": report["recall"],
        "precision": report["precision"],
        "cost": report["cost"],
        "normalized_cost": report["normalized_cost"],
        "tp": report["tp"],
        "fp": report["fp"],
        "fn": report["fn"],
    }
    flagged = apply_threshold(scores, refit.choice.threshold).astype(bool)
    row_costs = np.where(
        y == 1,
        evaluation.cost_false_negative * ~flagged,
        evaluation.cost_false_positive * flagged,
    )
    steps = window[time_column]
    step_costs = pd.Series(row_costs).groupby(steps.to_numpy()).sum()
    return metrics, _step_means(scores, steps), step_costs


def simulate_retraining(
    table: pd.DataFrame,
    features: Sequence[str],
    target: str,
    model_name: str,
    params: Mapping[str, Any],
    evaluation: EvaluationConfig,
    resampling: ResamplingConfig,
    settings: RetrainingSettings,
    time_column: str = "step",
    seed: int = 0,
) -> RetrainingResult:
    """Score every evaluation window under each retraining policy.

    Parameters
    ----------
    table
        Feature table built on the full chronological log.
    features
        Model input columns.
    target
        Binary label column.
    model_name, params
        Model family and hyperparameters.
    evaluation
        Threshold strategy and costs.
    resampling
        Rebalancing of each training period.
    settings
        Horizon, windows, and cadences.
    time_column
        Integer time index.
    seed
        Seed of resampling and model fitting.

    Returns
    -------
    RetrainingResult
        Metrics per cadence and window, and cost per cadence and step.

    Raises
    ------
    ValueError
        If the first training period is shorter than
        ``settings.min_train_steps`` or the model cannot be fitted at the
        start of the horizon.
    """
    steps = table[time_column]
    first_step, last_step = int(steps.min()), int(steps.max())
    start = last_step - settings.horizon_steps + 1
    train_steps = (
        start - settings.label_delay_steps - settings.validation_steps - first_step
    )
    if train_steps < settings.min_train_steps:
        raise ValueError(
            f"Steps {first_step}-{last_step} leave {train_steps} training steps "
            f"before the horizon; at least {settings.min_train_steps} are required."
        )
    refits: dict[int, _Refit | None] = {}
    scored: dict[tuple[int, int], tuple[dict[str, float], pd.Series, pd.Series]] = {}

    def refit_at(origin: int) -> _Refit | None:
        if origin not in refits:
            refits[origin] = _refit(
                table,
                origin,
                first_step,
                features,
                target,
                model_name,
                params,
                evaluation,
                resampling,
                settings.validation_steps,
                settings.label_delay_steps,
                time_column,
                seed,
            )
        return refits[origin]

    if refit_at(start) is None:
        raise ValueError(
            f"The model cannot be fitted at the start of the horizon (step {start}): "
            "the training or validation period lacks one class."
        )
    rows = []
    horizon = pd.RangeIndex(start, last_step + 1, name=time_column)
    step_costs = pd.DataFrame(0.0, index=horizon, columns=list(settings.cadences))
    step_costs.columns.name = "cadence"
    for cadence in settings.cadences:
        origins = set(retraining_origins(start, last_step, cadence))
        in_force = start
        monitored: list[pd.Series] = []
        alarm = False
        for window_start in range(start, last_step + 1, settings.window_steps):
            due = alarm if cadence == DRIFT else window_start in origins
            if due and refit_at(window_start) is not None:
                in_force = window_start
                monitored = []
            window_end = window_start + settings.window_steps - 1
            window = table[(steps >= window_start) & (steps <= window_end)]
            key = (in_force, window_start)
            if key not in scored:
                scored[key] = _score_window(
                    window,
                    refits[in_force],
                    features,
                    target,
                    evaluation,
                    time_column,
                )
            metrics, step_means, costs = scored[key]
            step_costs.loc[costs.index, cadence] = costs
            if cadence == DRIFT:
                monitored.append(step_means)
                # A failed refit leaves the alarm standing, so the next
                # window retries.
                alarm = _drift_alarm(refits[in_force].reference, monitored, settings)
            rows.append(
                {
                    "cadence": cadence,
                    "window_start": window_start,
                    "window_end": window_end,
                    "model_origin": in_force,
                    "model_age": window_start - in_force,
                    "test_rows": len(window),
                    "test_positives": int(window[target].sum()),
                    "drift_alarm": cadence == DRIFT and alarm,
                    **metrics,
                }
            )
    return RetrainingResult(pd.DataFrame(rows), step_costs)


def policy_cost_intervals(
    step_costs: pd.DataFrame,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Paired block bootstrap of the cost difference from the static policy.

    Parameters
    ----------
    step_costs
        Cost per step (index) and cadence (columns), as in
        :class:`RetrainingResult`; must include the static policy.
    n_resamples
        Number of bootstrap replicates.
    confidence
        Coverage of the percentile interval, in (0, 1).
    seed
        Seed of the resampling generator.

    Returns
    -------
    pandas.DataFrame
        Indexed by cadence, the static policy left out, with the columns
        ``cost_vs_static``, ``cost_vs_static_lower``,
        ``cost_vs_static_upper``, and ``share_not_cheaper``, the share of
        replicates in which the policy costs at least as much as the static
        one. The intervals are not adjusted for the number of policies.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    if STATIC not in step_costs:
        raise ValueError("The static policy is needed as the reference.")
    differences = step_costs.drop(columns=STATIC).sub(step_costs[STATIC], axis=0)
    multiplicities = resample_multiplicities(
        len(step_costs), n_resamples, np.random.default_rng(seed)
    )
    replicates = multiplicities @ differences.to_numpy()
    rows = {}
    for i, cadence in enumerate(differences):
        interval = _interval(
            float(differences[cadence].sum()), replicates[:, i], confidence
        )
        rows[cadence] = {
            "cost_vs_static": interval.estimate,
            "cost_vs_static_lower": interval.lower,
            "cost_vs_static_upper": interval.upper,
            "share_not_cheaper": float(np.mean(replicates[:, i] >= 0)),
        }
    columns = [
        "cost_vs_static",
        "cost_vs_static_lower",
        "cost_vs_static_upper",
        "share_not_cheaper",
    ]
    table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    table.index.name = "cadence"
    return table


def summarize_retraining(
    results: pd.DataFrame, intervals: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Pooled cost and detection rates of each policy over the horizon.

    Parameters
    ----------
    results
        ``windows`` table of :func:`simulate_retraining`.
    intervals
        Output of :func:`policy_cost_intervals`, added to the summary when
        given.

    Returns
    -------
    pandas.DataFrame
        One row per cadence with the number of refits, total cost, its
        difference from the static policy (NaN if the static policy was not
        simulated) with its interval if given, pooled recall and precision,
        and the mean and minimum window PR-AUC.
    """
    grouped = results.groupby("cadence", sort=False)
    summary = pd.DataFrame(
        {
            "refits": grouped["model_origin"].nunique(),
            "total_cost": grouped["cost"].sum(),
            "tp": grouped["tp"].sum(),
            "fp": grouped["fp"].sum(),
            "fn": grouped["fn"].sum(),
            "mean_pr_auc": grouped["pr_auc"].mean(),
            "min_pr_auc": grouped["pr_auc"].min(),
        }
    )
    positives = summary["tp"] + summary["fn"]
    flagged = summary["tp"] + summary["fp"]
    summary["recall"] = (summary["tp"] / positives).where(positives > 0)
    summary["precision"] = (summary["tp"] / flagged).where(flagged > 0)
    static = summary.loc[STATIC, "total_cost"] if STATIC in summary.index else np.nan
    summary.insert(2, "cost_vs_static", summary["total_cost"] - static)
    if intervals is not None:
        bounds = intervals.drop(columns="cost_vs_static").reindex(summary.index)
        for offset, column in enumerate(bounds):
            summary.insert(3 + offset, column, bounds[column])
    return summary


__all__ = [
    "DRIFT",
    "STATIC",
    "RetrainingResult",
    "RetrainingSettings",
    "policy_cost_intervals",
    "retraining_origins",
    "simulate_retraining",
    "summarize_retraining",
]

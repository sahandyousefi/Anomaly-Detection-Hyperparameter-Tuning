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

Per window, the table gives PR-AUC, recall, precision, and the
misclassification cost at the model's own threshold. The summary pools the
confusion counts over the horizon: total cost, its difference from the
static policy, pooled recall and precision, and the number of refits. Refits
at the same origin are identical across policies, so each is fitted once.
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
    evaluate_threshold,
    select_threshold,
)
from fraud_detection.models.base import FraudModel, fit_model

STATIC = 0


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
        Refit intervals :math:`r` in steps; 0 is the static policy. Positive
        cadences are multiples of ``window_steps``.
    min_train_steps
        Minimum length of the training period at the first origin.
    label_delay_steps
        Number of steps :math:`d` before each origin whose labels have not
        matured.
    """

    horizon_steps: int = 144
    window_steps: int = 24
    validation_steps: int = 48
    cadences: tuple[int, ...] = (STATIC, 24, 72)
    min_train_steps: int = 24
    label_delay_steps: int = 0

    def __post_init__(self) -> None:
        lengths = (self.horizon_steps, self.window_steps, self.validation_steps)
        if min(lengths) < 1 or self.min_train_steps < 1:
            raise ValueError("Horizon, window, and period lengths must be positive.")
        if self.label_delay_steps < 0:
            raise ValueError("label_delay_steps must be non-negative.")
        if self.horizon_steps % self.window_steps:
            raise ValueError("window_steps must divide horizon_steps.")
        if not self.cadences:
            raise ValueError("At least one cadence is required.")
        for cadence in self.cadences:
            if cadence < 0 or cadence % self.window_steps:
                raise ValueError(
                    f"Cadence {cadence} is not 0 or a positive multiple of "
                    f"window_steps ({self.window_steps})."
                )


@dataclass(frozen=True)
class _Refit:
    model: FraudModel
    choice: ThresholdChoice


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
        Origins in increasing order, the first being ``start``.
    """
    if cadence == STATIC:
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
    choice = select_threshold(
        folds.y_validation,
        model.predict_scores(folds.X_validation),
        evaluation,
        split.validation["amount"],
    )
    return _Refit(model, choice)


def _score_window(
    window: pd.DataFrame,
    refit: _Refit,
    features: Sequence[str],
    target: str,
    evaluation: EvaluationConfig,
) -> dict[str, float]:
    y = window[target].to_numpy()
    if y.size == 0:
        undefined = ("pr_auc", "recall", "precision", "normalized_cost")
        return {
            "threshold": refit.choice.threshold,
            **dict.fromkeys(undefined, np.nan),
            "cost": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
    scores = np.asarray(refit.model.predict_scores(window[list(features)]))
    report = evaluate_threshold(y, scores, refit.choice, evaluation)
    return {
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
) -> pd.DataFrame:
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
    pandas.DataFrame
        One row per cadence and window with the window bounds, the origin
        and age (steps since the refit) of the model in force, the window
        size and fraud count, the threshold, PR-AUC, recall, precision, cost,
        normalised cost, and the confusion counts ``tp``, ``fp``, ``fn``.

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
    scored: dict[tuple[int, int], dict[str, float]] = {}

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
    for cadence in settings.cadences:
        origins = set(retraining_origins(start, last_step, cadence))
        in_force = start
        for window_start in range(start, last_step + 1, settings.window_steps):
            if window_start in origins and refit_at(window_start) is not None:
                in_force = window_start
            window_end = window_start + settings.window_steps - 1
            window = table[(steps >= window_start) & (steps <= window_end)]
            key = (in_force, window_start)
            if key not in scored:
                scored[key] = _score_window(
                    window, refits[in_force], features, target, evaluation
                )
            rows.append(
                {
                    "cadence": cadence,
                    "window_start": window_start,
                    "window_end": window_end,
                    "model_origin": in_force,
                    "model_age": window_start - in_force,
                    "test_rows": len(window),
                    "test_positives": int(window[target].sum()),
                    **scored[key],
                }
            )
    return pd.DataFrame(rows)


def summarize_retraining(results: pd.DataFrame) -> pd.DataFrame:
    """Pooled cost and detection rates of each policy over the horizon.

    Parameters
    ----------
    results
        Output of :func:`simulate_retraining`.

    Returns
    -------
    pandas.DataFrame
        One row per cadence with the number of refits, total cost, its
        difference from the static policy (NaN if the static policy was not
        simulated), pooled recall and precision, and the mean and minimum
        window PR-AUC.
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
    return summary


__all__ = [
    "STATIC",
    "RetrainingSettings",
    "retraining_origins",
    "simulate_retraining",
    "summarize_retraining",
]

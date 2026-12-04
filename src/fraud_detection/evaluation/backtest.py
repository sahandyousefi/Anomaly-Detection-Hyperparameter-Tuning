r"""Rolling-origin backtest over successive test windows.

A single chronological split gives one test period, so it cannot show whether
performance holds over time. The rolling-origin backtest (Tashman, 2000)
repeats the full protocol at successive forecast origins. The last
:math:`K \cdot h` steps are cut into :math:`K` consecutive test windows of
:math:`h` steps. For window :math:`k` with first test step :math:`o_k`,

.. math::

    \text{train} = [\tau_0,\ o_k - v - 1], \qquad
    \text{validation} = [o_k - v,\ o_k - 1], \qquad
    \text{test} = [o_k,\ o_k + h - 1],

where :math:`v` is the length of the validation period. The training window
expands with :math:`k`. In every window the model is refitted on its training
period, the threshold is chosen on its validation period, and the test window
is scored once, so no window uses information from its own test period or
later.

Windows are reported separately. Their spread shows the stability of the
pipeline over time, but successive windows share most of their training data,
so the per-window metrics are not independent replicates. A window whose
training or validation period contains no fraud cannot be fitted or
thresholded and is reported as skipped. PaySim activity is concentrated in the
first part of the month, so late windows hold few transactions and few frauds.

References
----------
Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an
analysis and review. *International Journal of Forecasting*, 16(4), 437-450.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.config import EvaluationConfig, ResamplingConfig
from fraud_detection.data.resample import prepare_modeling_folds
from fraud_detection.data.split import (
    StepBoundaries,
    TimeSplit,
    split_by_boundaries,
)
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import (
    conformal_recall_guarantee,
    evaluate_threshold,
    select_threshold,
)
from fraud_detection.models.base import fit_model

SUMMARY_METRICS: tuple[str, ...] = (
    "pr_auc",
    "recall",
    "precision",
    "normalized_cost",
)


@dataclass(frozen=True)
class BacktestSettings:
    """Window layout of the rolling-origin backtest.

    Attributes
    ----------
    n_windows
        Number of consecutive test windows :math:`K`.
    validation_steps
        Length :math:`v` of the validation period before each test window.
    test_steps
        Length :math:`h` of each test window.
    min_train_steps
        Minimum length of the first training period.
    """

    n_windows: int = 4
    validation_steps: int = 48
    test_steps: int = 48
    min_train_steps: int = 24

    def __post_init__(self) -> None:
        if min(self.n_windows, self.validation_steps, self.test_steps) < 1:
            raise ValueError("Window counts and lengths must be at least 1.")
        if self.min_train_steps < 1:
            raise ValueError("min_train_steps must be at least 1.")


def rolling_origin_boundaries(
    first_step: int, last_step: int, settings: BacktestSettings
) -> list[StepBoundaries]:
    """Step boundaries of every backtest window, oldest first.

    Parameters
    ----------
    first_step, last_step
        Inclusive bounds of the observed step range.
    settings
        Number and length of the windows.

    Returns
    -------
    list of StepBoundaries
        One entry per window; the last test window ends at ``last_step``.

    Raises
    ------
    ValueError
        If the first training period would be shorter than
        ``settings.min_train_steps``.
    """
    h, v = settings.test_steps, settings.validation_steps
    first_origin = last_step - settings.n_windows * h + 1
    first_train_steps = first_origin - v - first_step
    if first_train_steps < settings.min_train_steps:
        raise ValueError(
            f"Steps {first_step}-{last_step} leave {first_train_steps} training "
            f"steps for the first window; at least {settings.min_train_steps} "
            "are required."
        )
    windows = []
    for k in range(settings.n_windows):
        origin = first_origin + k * h
        windows.append(
            StepBoundaries(
                train_start=first_step,
                train_end=origin - v - 1,
                validation_start=origin - v,
                validation_end=origin - 1,
                test_start=origin,
                test_end=origin + h - 1,
            )
        )
    return windows


def _window_frame(bounds: StepBoundaries) -> dict[str, int]:
    return {
        "train_start": bounds.train_start,
        "train_end": bounds.train_end,
        "test_start": bounds.test_start,
        "test_end": bounds.test_end,
    }


def _skip_reason(split: TimeSplit, target: str) -> str | None:
    for name in ("train", "validation"):
        labels = getattr(split, name)[target]
        if labels.nunique() < 2:
            return f"{name} period lacks one class"
    if split.test.empty:
        return "empty test window"
    return None


def _evaluate_window(
    split: TimeSplit,
    features: Sequence[str],
    target: str,
    model_name: str,
    params: Mapping[str, Any],
    evaluation: EvaluationConfig,
    resampling: ResamplingConfig,
    seed: int,
) -> dict[str, float]:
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
    y_test = folds.y_test.to_numpy()
    scores = model.predict_scores(folds.X_test)
    report = evaluate_threshold(y_test, scores, choice, evaluation)
    validation_positives = int(folds.y_validation.sum())
    row = {
        "validation_positives": validation_positives,
        "threshold": choice.threshold,
        "pr_auc": pr_auc(y_test, scores) if 0 < y_test.sum() < len(y_test) else np.nan,
        "recall": report["recall"],
        "precision": report["precision"],
        "normalized_cost": report["normalized_cost"],
        "flagged": report["tp"] + report["fp"],
    }
    if evaluation.threshold_strategy == "conformal_recall":
        guarantee = conformal_recall_guarantee(
            validation_positives, evaluation.target_recall
        )
        row["expected_recall"] = guarantee.expected_recall
        row["recall_q05"] = guarantee.recall_quantile
    return row


def run_backtest(
    table: pd.DataFrame,
    features: Sequence[str],
    target: str,
    model_name: str,
    params: Mapping[str, Any],
    evaluation: EvaluationConfig,
    resampling: ResamplingConfig,
    settings: BacktestSettings,
    time_column: str = "step",
    seed: int = 0,
) -> pd.DataFrame:
    """Refit, threshold, and evaluate the model in every backtest window.

    Parameters
    ----------
    table
        Feature table built on the full chronological log.
    features
        Model input columns.
    target
        Binary label column.
    model_name, params
        Model family and hyperparameters, as in the ``model`` config section.
    evaluation
        Threshold strategy and costs.
    resampling
        Rebalancing of each training period.
    settings
        Window layout.
    time_column
        Integer time index.
    seed
        Seed passed to resampling and model fitting.

    Returns
    -------
    pandas.DataFrame
        One row per window, indexed by window number, with the step ranges,
        test size and fraud count, the number of validation frauds, the
        threshold chosen on validation, test PR-AUC, recall, precision,
        normalised cost, number of alerts, and ``status`` (``evaluated`` or
        the reason the window was skipped). With the ``conformal_recall``
        strategy, ``expected_recall`` and ``recall_q05`` give the guarantee of
        the window's threshold (see
        :func:`~fraud_detection.evaluation.thresholds.conformal_recall_guarantee`),
        against which the realised ``recall`` can be read.
    """
    steps = table[time_column]
    windows = rolling_origin_boundaries(int(steps.min()), int(steps.max()), settings)
    rows = []
    for bounds in windows:
        split = split_by_boundaries(table, bounds, time_column)
        row: dict[str, Any] = {
            **_window_frame(bounds),
            "train_rows": len(split.train),
            "test_rows": len(split.test),
            "test_positives": int(split.test[target].sum()),
        }
        reason = _skip_reason(split, target)
        if reason is None:
            row.update(
                _evaluate_window(
                    split,
                    features,
                    target,
                    model_name,
                    params,
                    evaluation,
                    resampling,
                    seed,
                )
            )
        row["status"] = reason or "evaluated"
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="window")
    return frame


def summarize_backtest(results: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard deviation, minimum, and maximum over evaluated windows.

    Parameters
    ----------
    results
        Output of :func:`run_backtest`.

    Returns
    -------
    pandas.DataFrame
        One row per metric in :data:`SUMMARY_METRICS`, with the columns
        ``mean``, ``std``, ``min``, ``max``, and ``windows`` (number of
        windows in which the metric is defined).
    """
    evaluated = results[results["status"] == "evaluated"]
    rows = {}
    for metric in SUMMARY_METRICS:
        values = (
            evaluated[metric].dropna() if metric in evaluated else pd.Series([])
        ).astype("float64")
        rows[metric] = {
            "mean": values.mean(),
            "std": values.std(ddof=1) if len(values) > 1 else np.nan,
            "min": values.min(),
            "max": values.max(),
            "windows": len(values),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


__all__ = [
    "SUMMARY_METRICS",
    "BacktestSettings",
    "rolling_origin_boundaries",
    "run_backtest",
    "summarize_backtest",
]

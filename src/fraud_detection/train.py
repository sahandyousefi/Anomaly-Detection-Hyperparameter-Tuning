"""End-to-end training run driven by a configuration file.

The run follows the evaluation protocol of the package:

1. build features on the full chronological log (row-level and point-in-time
   only, so no fold sees later information);
2. split on ``step`` into train, validation, and test;
3. rebalance the training fold only;
4. fit the configured model, early-stopping on validation where supported;
5. choose the decision threshold on validation;
6. score the test fold once, at the chosen threshold.

Global random generators are seeded with ``config.seed`` before step 1.

Artifacts written to the output directory are the pickled model, the
resolved feature list, ``metrics.json`` with validation and test results,
``split_summary.csv``, ``test_scores.csv`` with the step, label, score, and
alert decision of every test row (the input of ``fraud-detection
compare-runs``), ``test_segments.csv`` with test metrics by transaction
type, amount band, account history, and presence of the accounts in the
training fold, ``validation_test_drift.csv`` with the
shift of every feature and of the score from validation to test,
``test_intervals.csv`` with block bootstrap intervals of the test metrics (when
``evaluation.bootstrap_resamples`` is positive), ``threshold_uncertainty.csv``
with the intervals of the threshold and of the test decision metrics when the
threshold choice is repeated on resampled validation steps (under the same
condition), the top-k-per-step alert
cap and the first-in, first-out review queue of the test alerts in
``metrics.json`` (when ``evaluation.review_capacity`` is set, with the queue
worked by arrival, by score, and by expected loss (also per unit of review
time when ``evaluation.review_time_by_type`` is set, and with the maximum waits
of ``evaluation.review_max_waits``), the flat budget compared
with an hour-of-day profile when ``evaluation.review_capacity_profile`` is also
set, equal review times compared with unequal ones under
``evaluation.review_time_by_type`` and ``evaluation.review_time_cv``, a
single server compared with the teams of ``evaluation.review_team_sizes``, and
the cost-optimal threshold compared with one that counts the review delay at
``evaluation.review_delay_cost``, the latter also over the delay costs and
budgets of ``evaluation.review_delay_cost_grid`` and
``evaluation.review_capacity_grid``, and a threshold, review order, and maximum
wait chosen together under the same cost, also repeated over those grids and
on block bootstrap resamples of the validation days when
``evaluation.joint_choice_resamples`` is positive), the
label-free EM estimate of the test fraud rate next to the observed rate in
``metrics.json`` (``prior_shift``), ``threshold_adaptation.csv`` with the
test cost of the fixed validation threshold against the Bayes rule adapted to
that estimate, the normalised expected cost of the threshold and of the
cost-curve envelope in ``metrics.json`` (``cost_curve``), the recall of the
threshold estimated from the alerts and a random audit of the unflagged test
rows in ``metrics.json`` (``audit``, when ``evaluation.audit_sample_size`` is
set), detection per fraud event (a transfer and its cash-out) with the share
of the stolen amount caught in ``metrics.json`` (``event_level``), the test
metrics on destinations absent from the training fold against those present
in it, with a block bootstrap interval of the recall difference, in
``metrics.json`` (``new_accounts``), the
account-level PR-AUC of receiving accounts ranked by their aggregated
transaction scores in ``metrics.json`` (``account_ranking``, with block
bootstrap intervals over the step of each account's first received transfer
and the paired difference of each aggregation from the maximum when
``evaluation.bootstrap_resamples`` is positive, and the propagated score with
suspicion carried from the validation fold against the cold start), ``figures/``
with the test
precision-recall curve at the chosen threshold and the test reliability
diagram, and ``artifact/``, a
self-contained scoring artifact with a versioned feature schema (see
:mod:`fraud_detection.serving.artifact`).
Numbers produced with ``--synthetic-rows`` come from the synthetic generator
and say nothing about performance on PaySim. With ``--track`` (or
``tracking.enabled`` in the config) the run is also logged to MLflow.

Usage::

    fraud-detection train --config configs/default.yaml
    fraud-detection train --config configs/default.yaml --synthetic-rows 50000
    fraud-detection train --config configs/default.yaml --track --run-name base
    fraud-detection train --params artifacts/tuning/best_params.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.load import load_transactions
from fraud_detection.data.resample import ModelingFolds, prepare_modeling_folds
from fraud_detection.data.split import TimeSplit, split_summary, time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.data.versioning import data_fingerprint
from fraud_detection.evaluation.account_ranking import (
    account_ranking_intervals,
    account_ranking_report,
    decay_grid,
    warm_start_grid,
)
from fraud_detection.evaluation.audit_sampling import audit_report
from fraud_detection.evaluation.bounded_waiting import compare_waiting_bounds
from fraud_detection.evaluation.calibration import (
    calibration_report,
    fit_calibrator,
    plot_reliability,
)
from fraud_detection.evaluation.capacity import evaluate_capacity, select_capacity
from fraud_detection.evaluation.capacity_profile import (
    alert_matched_weights,
    compare_profiles,
)
from fraud_detection.evaluation.cost_curves import (
    cost_curve,
    cost_curve_summary,
    plot_cost_curve,
)
from fraud_detection.evaluation.events import event_report, fraud_events
from fraud_detection.evaluation.joint_policy import compare_joint_policy
from fraud_detection.evaluation.joint_policy_choice import joint_choice_uncertainty
from fraud_detection.evaluation.metrics import (
    OperatingPoint,
    plot_precision_recall,
    ranking_report,
)
from fraud_detection.evaluation.new_accounts import new_account_report
from fraud_detection.evaluation.prior_shift import calibrated_prior_shift
from fraud_detection.evaluation.queue_sensitivity import (
    joint_policy_sensitivity,
    queue_threshold_sensitivity,
)
from fraud_detection.evaluation.queue_threshold import (
    ReviewCosts,
    ReviewFold,
    compare_queue_thresholds,
)
from fraud_detection.evaluation.review_order import (
    ARRIVAL,
    EXPECTED_LOSS,
    SCORE,
    compare_review_orders,
    expected_loss,
)
from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue
from fraud_detection.evaluation.review_team import compare_team_sizes
from fraud_detection.evaluation.review_times import compare_review_times, type_durations
from fraud_detection.evaluation.segments import segment_frame, segment_metrics
from fraud_detection.evaluation.threshold_adaptation import threshold_adaptation
from fraud_detection.evaluation.threshold_uncertainty import threshold_uncertainty
from fraud_detection.evaluation.thresholds import (
    ThresholdChoice,
    apply_threshold,
    evaluate_threshold,
    select_threshold,
)
from fraud_detection.evaluation.uncertainty import bootstrap_metrics
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.features.state import AccountStateStore
from fraud_detection.models.base import FraudModel, fit_model
from fraud_detection.monitoring.drift import SCORE_COLUMN, drift_report
from fraud_detection.reproducibility import environment_info, seed_everything
from fraud_detection.serving.artifact import (
    FeatureSchema,
    ModelArtifact,
    artifact_metadata,
    save_artifact,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("configs/default.yaml")


@dataclass(frozen=True)
class TrainingResult:
    """Fitted model and its evaluation.

    Attributes
    ----------
    model
        Fitted model behind the common interface.
    features
        Model input columns, in training order.
    threshold
        Decision threshold chosen on the validation fold.
    validation, test
        Ranking metrics, calibration summary, and cost at the chosen
        threshold, per fold.
    splits
        Size, positives, and step range of each fold.
    schema
        Versioned input contract of the model.
    segments
        Test metrics per transaction type, amount band, and account-history
        cell, at the validation threshold.
    drift
        PSI and KS statistics of every feature and of the score, with the
        validation fold as reference and the test fold as current.
    intervals
        Block bootstrap intervals of the test metrics, or ``None`` when
        ``evaluation.bootstrap_resamples`` is zero.
    threshold_uncertainty
        Intervals of the threshold and of the test decision metrics by source
        of variation, the validation choice, the test period, or both (see
        :mod:`fraud_detection.evaluation.threshold_uncertainty`); ``None``
        without resampling or when the validation fold lacks a class.
    figures
        Test-fold diagnostics by file stem: ``precision_recall``,
        ``reliability``, and ``cost_curve`` when the test fold has both
        classes.
    capacity
        The validation threshold capped at ``k`` alerts per step, with ``k``
        chosen on validation under ``evaluation.review_capacity``, and the
        validation and test metrics of that policy; ``None`` when no capacity
        is configured.
    test_scores
        Step, label, score, and alert decision of every test row, indexed by
        the row index of the transaction log.
    prior_shift
        Fraud rate of the test fold estimated without its labels (EM after
        Platt calibration on validation), with the observed rate; ``None``
        when the validation fold lacks one of the classes.
    threshold_adaptation
        Test cost of the validation threshold and of the Bayes rule at the
        validation, EM-estimated, and observed test fraud rates (see
        :mod:`fraud_detection.evaluation.threshold_adaptation`); ``None`` under
        the same condition as ``prior_shift``.
    cost_curve
        Normalised expected cost of the validation threshold and of the
        lower envelope on the test fold (Drummond and Holte, 2006), at the
        observed condition and integrated over all conditions; ``None`` when
        the test fold lacks one of the classes.
    audit
        Recall of the validation threshold on the test fold estimated from
        the alerts and a stratified random audit of the unflagged rows, with
        the observed recall; ``None`` when ``evaluation.audit_sample_size`` is
        not set.
    event_level
        Detection per fraud event on the test fold at the validation
        threshold (see :mod:`fraud_detection.evaluation.events`); ``None``
        when the test fold holds no fraud.
    account_ranking
        Ranking of the receiving accounts of the test fold by aggregated
        transaction scores, with account-level PR-AUC and R-precision per
        aggregation (see :mod:`fraud_detection.evaluation.account_ranking`);
        ``None`` when the candidates hold no mule or no legitimate account.
    new_accounts
        Test metrics at the validation threshold on rows whose destination is
        absent from the training fold and on the other rows, with the
        difference in recall (see
        :mod:`fraud_detection.evaluation.new_accounts`); ``None`` when the
        test fold holds no fraud.
    """

    model: FraudModel
    features: list[str]
    threshold: ThresholdChoice
    validation: dict[str, float]
    test: dict[str, float]
    splits: pd.DataFrame
    schema: FeatureSchema
    segments: pd.DataFrame
    drift: pd.DataFrame
    intervals: pd.DataFrame | None = None
    threshold_uncertainty: pd.DataFrame | None = None
    figures: dict[str, Figure] = field(default_factory=dict)
    capacity: dict[str, Any] | None = None
    test_scores: pd.DataFrame | None = None
    prior_shift: dict[str, Any] | None = None
    threshold_adaptation: pd.DataFrame | None = None
    cost_curve: dict[str, float] | None = None
    audit: dict[str, Any] | None = None
    event_level: dict[str, Any] | None = None
    account_ranking: dict[str, Any] | None = None
    new_accounts: dict[str, Any] | None = None


def load_dataset(config: Config, synthetic_rows: int | None = None) -> pd.DataFrame:
    """Read the configured PaySim file, or generate a synthetic log.

    Parameters
    ----------
    config
        Source of ``paths.raw_data`` and the seed.
    synthetic_rows
        When set, generate this many synthetic rows instead of reading the
        file. Used for smoke tests and CI.

    Returns
    -------
    pandas.DataFrame
        Transactions in PaySim layout.
    """
    if synthetic_rows is not None:
        logger.info("Generating %d synthetic transactions", synthetic_rows)
        return generate_paysim_like(n_rows=synthetic_rows, seed=config.seed)
    logger.info("Reading %s", config.paths.raw_data)
    return load_transactions(config.paths.raw_data)


def _fold_report(
    y: pd.Series,
    scores: Any,
    choice: ThresholdChoice,
    config: Config,
    amounts: pd.Series,
) -> dict[str, float]:
    decisions = evaluate_threshold(y, scores, choice, config.evaluation, amounts)
    return {
        **ranking_report(y, scores),
        **{f"calibration_{k}": v for k, v in calibration_report(y, scores).items()},
        **{f"decision_{k}": v for k, v in decisions.items()},
    }


def _test_figures(
    y: pd.Series,
    scores: Any,
    threshold: float,
    test: dict[str, float],
    cost_summary: dict[str, float] | None,
) -> dict[str, Figure]:
    point = OperatingPoint(
        threshold, test["decision_precision"], test["decision_recall"]
    )
    figures = {
        "precision_recall": plot_precision_recall(y, scores, point, label="test"),
        "reliability": plot_reliability({"test": (y, scores)}),
    }
    if cost_summary is not None:
        figures["cost_curve"] = plot_cost_curve(
            cost_curve(y, scores, threshold),
            cost_summary["operating_pc"],
            label="Validation threshold",
        )
    return figures


def _score_table(
    split: TimeSplit, y: pd.Series, scores: Any, threshold: float, config: Config
) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            config.data.time_column: split.test[config.data.time_column],
            config.data.target: y,
            "score": scores,
            "alert": apply_threshold(scores, threshold).astype("int8"),
        },
        index=y.index,
    )
    table.index.name = "row"
    return table


def _threshold_uncertainty(
    split: TimeSplit,
    folds: ModelingFolds,
    validation_scores: Any,
    test_scores: Any,
    config: Config,
) -> pd.DataFrame | None:
    if folds.y_validation.nunique() < 2:
        return None
    evaluation = config.evaluation
    time_column = config.data.time_column
    return threshold_uncertainty(
        folds.y_validation,
        validation_scores,
        split.validation[time_column],
        folds.y_test,
        test_scores,
        split.test[time_column],
        evaluation,
        validation_amounts=split.validation["amount"],
        n_resamples=evaluation.bootstrap_resamples,
        confidence=evaluation.confidence_level,
        seed=config.seed,
    )


def _capacity_policy(
    split: TimeSplit,
    folds: ModelingFolds,
    validation_scores: Any,
    test_scores: Any,
    threshold: float,
    config: Config,
) -> dict[str, Any]:
    evaluation = config.evaluation
    time_column = config.data.time_column
    choice = select_capacity(
        folds.y_validation,
        validation_scores,
        split.validation[time_column],
        evaluation.review_capacity,
        evaluation.cost_false_positive,
        evaluation.cost_false_negative,
        min_score=threshold,
    )
    policy = {
        "budget": choice.budget,
        "k": choice.k,
        "min_score": threshold,
        "validation": evaluate_capacity(
            folds.y_validation,
            validation_scores,
            split.validation[time_column],
            choice.k,
            evaluation,
            min_score=threshold,
        ),
        "test": evaluate_capacity(
            folds.y_test,
            test_scores,
            split.test[time_column],
            choice.k,
            evaluation,
            min_score=threshold,
        ),
        # Alerts beyond the budget wait instead of being dropped
        "queue": summarize_queue(
            simulate_queue(
                folds.y_test,
                test_scores,
                split.test[time_column],
                split.test["amount"],
                threshold,
                evaluation.review_capacity,
            )
        ),
        **_review_orders(
            split, folds, validation_scores, test_scores, threshold, config
        ),
    }
    if evaluation.review_capacity_profile is not None:
        policy["profiles"] = _capacity_profiles(
            split, folds, validation_scores, test_scores, threshold, config
        )
    if evaluation.review_time_by_type or evaluation.review_time_cv:
        policy["review_times"] = _review_times(
            split, folds, test_scores, threshold, config
        )
    if evaluation.review_team_sizes:
        policy["team_sizes"] = _team_sizes(split, folds, test_scores, threshold, config)
    if evaluation.review_delay_cost and folds.y_validation.nunique() == 2:
        policy.update(
            _queue_thresholds(split, folds, validation_scores, test_scores, config)
        )
    return policy


def _queue_thresholds(
    split: TimeSplit,
    folds: ModelingFolds,
    validation_scores: Any,
    test_scores: Any,
    config: Config,
) -> dict[str, Any]:
    calibrator = fit_calibrator(folds.y_validation, validation_scores)

    def review_fold(rows: pd.DataFrame, y: pd.Series, scores: Any) -> ReviewFold:
        amount = rows["amount"].to_numpy(dtype="float64")
        weight = expected_loss(calibrator.transform(scores), amount)
        return ReviewFold(
            y_true=y.to_numpy(),
            y_score=np.asarray(scores, dtype="float64"),
            steps=rows[config.data.time_column].to_numpy(),
            amount=amount,
            priorities={ARRIVAL: None, EXPECTED_LOSS: weight},
        )

    evaluation = config.evaluation
    validation = review_fold(split.validation, folds.y_validation, validation_scores)
    test = review_fold(split.test, folds.y_test, test_scores)
    capacity = evaluation.review_capacity
    costs = ReviewCosts(
        false_positive=evaluation.cost_false_positive,
        false_negative=evaluation.cost_false_negative,
        amount_step=evaluation.review_delay_cost,
    )
    table = compare_queue_thresholds(validation, test, capacity, costs)
    tables = {"queue_thresholds": table.to_dict("records")}
    delay_costs = evaluation.review_delay_cost_grid or ()
    capacities = evaluation.review_capacity_grid or ()
    if delay_costs or capacities:
        grid = queue_threshold_sensitivity(
            validation,
            test,
            [capacity, *capacities],
            [costs.amount_step, *delay_costs],
            costs,
        )
        tables["queue_sensitivity"] = grid.to_dict("records")
    validation, test = (
        replace(fold, priorities={**fold.priorities, SCORE: fold.y_score})
        for fold in (validation, test)
    )
    if delay_costs or capacities:
        joint_grid = joint_policy_sensitivity(
            validation,
            test,
            [capacity, *capacities],
            [costs.amount_step, *delay_costs],
            costs,
            evaluation.review_max_waits or (),
        )
        tables["joint_sensitivity"] = joint_grid.to_dict("records")
    joint = compare_joint_policy(
        validation,
        test,
        capacity,
        costs,
        evaluation.review_max_waits or (),
        n_resamples=evaluation.bootstrap_resamples,
        confidence=evaluation.confidence_level,
        seed=config.seed,
    )
    tables["joint_policy"] = {
        "candidates": joint["candidates"].to_dict("records"),
        "policies": joint["policies"].to_dict("records"),
        "test_difference": joint["test_difference"],
    }
    if evaluation.joint_choice_resamples:
        choice = joint_choice_uncertainty(
            validation,
            test,
            capacity,
            costs,
            evaluation.review_max_waits or (),
            evaluation.joint_choice_resamples,
            confidence=evaluation.confidence_level,
            seed=config.seed,
        )
        tables["joint_choice"] = {
            "replicates": len(choice["replicates"]),
            "choices": choice["choices"].to_dict("records"),
            "test_difference": choice["test_difference"],
        }
    return tables


def _review_orders(
    split: TimeSplit,
    folds: ModelingFolds,
    validation_scores: Any,
    test_scores: Any,
    threshold: float,
    config: Config,
) -> dict[str, list[dict[str, Any]]]:
    probability = None
    if folds.y_validation.nunique() == 2:
        calibrator = fit_calibrator(folds.y_validation, validation_scores)
        probability = calibrator.transform(test_scores)
    durations = None
    if config.evaluation.review_time_by_type:
        durations = type_durations(
            split.test["type"].astype(str).to_numpy(),
            np.asarray(test_scores, dtype="float64") >= threshold,
            config.evaluation.review_time_by_type,
        )
    arguments = (
        folds.y_test.to_numpy(),
        test_scores,
        split.test[config.data.time_column].to_numpy(),
        split.test["amount"].to_numpy(),
        threshold,
        config.evaluation.review_capacity,
        probability,
    )
    orders = compare_review_orders(*arguments, durations)
    tables = {"review_orders": orders.reset_index().to_dict("records")}
    max_waits = config.evaluation.review_max_waits
    if max_waits and probability is not None:
        bounds = compare_waiting_bounds(*arguments, max_waits, durations)
        tables["waiting_bounds"] = bounds.reset_index().to_dict("records")
    return tables


def _review_times(
    split: TimeSplit,
    folds: ModelingFolds,
    test_scores: Any,
    threshold: float,
    config: Config,
) -> list[dict[str, Any]]:
    evaluation = config.evaluation
    table = compare_review_times(
        folds.y_test.to_numpy(),
        test_scores,
        split.test[config.data.time_column].to_numpy(),
        split.test["amount"].to_numpy(),
        split.test["type"].astype(str).to_numpy(),
        threshold,
        evaluation.review_capacity,
        by_type=evaluation.review_time_by_type,
        cv=evaluation.review_time_cv or 0.0,
        n_draws=evaluation.review_time_draws,
        confidence=evaluation.confidence_level,
        seed=config.seed,
    )
    return table.reset_index().to_dict("records")


def _team_sizes(
    split: TimeSplit,
    folds: ModelingFolds,
    test_scores: Any,
    threshold: float,
    config: Config,
) -> list[dict[str, Any]]:
    evaluation = config.evaluation
    table = compare_team_sizes(
        folds.y_test.to_numpy(),
        test_scores,
        split.test[config.data.time_column].to_numpy(),
        split.test["amount"].to_numpy(),
        split.test["type"].astype(str).to_numpy(),
        threshold,
        evaluation.review_capacity,
        evaluation.review_team_sizes,
        by_type=evaluation.review_time_by_type,
        cv=evaluation.review_time_cv or 0.0,
        n_draws=evaluation.review_time_draws,
        confidence=evaluation.confidence_level,
        seed=config.seed,
    )
    return table.reset_index().to_dict("records")


def _profile_weights(
    split: TimeSplit, validation_scores: Any, threshold: float, config: Config
) -> dict[str, Any]:
    profile = config.evaluation.review_capacity_profile
    if profile is None:
        return {}
    if not isinstance(profile, str):
        return {"operator": np.asarray(profile, dtype="float64")}
    alerts = np.asarray(validation_scores, dtype="float64") >= threshold
    if not alerts.any():
        return {}
    steps = split.validation[config.data.time_column].to_numpy()
    return {"alert_matched": alert_matched_weights(steps, alerts)}


def _capacity_profiles(
    split: TimeSplit,
    folds: ModelingFolds,
    validation_scores: Any,
    test_scores: Any,
    threshold: float,
    config: Config,
) -> list[dict[str, Any]]:
    evaluation = config.evaluation
    table = compare_profiles(
        folds.y_test.to_numpy(),
        np.asarray(test_scores, dtype="float64"),
        split.test[config.data.time_column].to_numpy(),
        split.test["amount"].to_numpy(),
        threshold,
        evaluation.review_capacity,
        _profile_weights(split, validation_scores, threshold, config),
        evaluation,
    )
    return table.to_dict("records")


def _audit(
    y_test: pd.Series, test_scores: Any, threshold: float, config: Config
) -> dict[str, Any] | None:
    evaluation = config.evaluation
    if evaluation.audit_sample_size is None:
        return None
    scores = np.asarray(test_scores, dtype="float64")
    # Neyman allocation reads the scores as probabilities
    in_unit = bool(((scores >= 0) & (scores <= 1)).all())
    return audit_report(
        y_test.to_numpy(),
        scores,
        apply_threshold(scores, threshold),
        evaluation.audit_sample_size,
        n_strata=evaluation.audit_strata,
        confidence=evaluation.confidence_level,
        seed=config.seed,
        allocation="neyman" if in_unit else "proportional",
        target_half_width=evaluation.audit_target_half_width,
    )


def _event_level(
    test: pd.DataFrame, test_scores: Any, threshold: float, config: Config
) -> dict[str, Any] | None:
    target = config.data.target
    if not test[target].any():
        return None
    # Both hops of an event share a step, so pairing within the fold is complete
    events = fraud_events(test, target, config.data.time_column)
    return event_report(
        events.to_numpy(),
        apply_threshold(test_scores, threshold),
        test["type"].astype(str).to_numpy(),
        test["amount"].to_numpy(),
    )


def run_training(df: pd.DataFrame, config: Config) -> TrainingResult:
    """Train and evaluate the configured model on a transaction log.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.

    Returns
    -------
    TrainingResult
        Fitted model with validation and test results.
    """
    seed_everything(config.seed)
    target = config.data.target
    features = feature_columns(config.features)
    table = build_features(df, config.features, config.data.time_column)
    split = time_split(table, config.split, config.data.time_column)
    folds = prepare_modeling_folds(
        split, features, target, config.resampling, config.seed
    )
    logger.info(
        "Fitting %s on %d rows (%d positives)",
        config.model.name,
        len(folds.train.y),
        int(folds.train.y.sum()),
    )
    model = fit_model(
        config.model.name,
        folds.train,
        folds.X_validation,
        folds.y_validation,
        config.model.params,
        seed=config.seed,
    )
    validation_scores = model.predict_scores(folds.X_validation)
    choice = select_threshold(
        folds.y_validation,
        validation_scores,
        config.evaluation,
        split.validation["amount"],
    )
    test_scores = model.predict_scores(folds.X_test)
    test = _fold_report(folds.y_test, test_scores, choice, config, split.test["amount"])
    evaluation = config.evaluation
    segments = segment_metrics(
        folds.y_test,
        test_scores,
        segment_frame(split.test, split.train),
        choice.threshold,
        evaluation.cost_false_positive,
        evaluation.cost_false_negative,
    )
    intervals = choice_uncertainty = None
    if evaluation.bootstrap_resamples > 0:
        intervals = bootstrap_metrics(
            folds.y_test,
            test_scores,
            split.test[config.data.time_column],
            choice.threshold,
            evaluation.cost_false_positive,
            evaluation.cost_false_negative,
            n_resamples=evaluation.bootstrap_resamples,
            confidence=evaluation.confidence_level,
            seed=config.seed,
        )
        choice_uncertainty = _threshold_uncertainty(
            split, folds, validation_scores, test_scores, config
        )
    capacity = None
    if evaluation.review_capacity is not None:
        capacity = _capacity_policy(
            split, folds, validation_scores, test_scores, choice.threshold, config
        )
    prior_shift = adaptation = None
    if folds.y_validation.nunique() == 2:
        prior_shift = calibrated_prior_shift(
            folds.y_validation, validation_scores, test_scores, folds.y_test
        )
        adaptation = threshold_adaptation(
            folds.y_validation, validation_scores, test_scores, folds.y_test, evaluation
        )
    cost_summary = None
    if folds.y_test.nunique() == 2:
        cost_summary = cost_curve_summary(
            folds.y_test,
            test_scores,
            choice.threshold,
            evaluation.cost_false_negative,
            evaluation.cost_false_positive,
        )
    drift = drift_report(
        folds.X_validation.assign(**{SCORE_COLUMN: validation_scores}),
        folds.X_test.assign(**{SCORE_COLUMN: test_scores}),
        n_bins=config.monitoring.psi_bins,
    )
    return TrainingResult(
        model=model,
        features=features,
        threshold=choice,
        validation=_fold_report(
            folds.y_validation,
            validation_scores,
            choice,
            config,
            split.validation["amount"],
        ),
        test=test,
        splits=split_summary(split, target),
        schema=FeatureSchema.from_table(
            table, features, config.features, config.data.time_column
        ),
        segments=segments,
        drift=drift,
        intervals=intervals,
        threshold_uncertainty=choice_uncertainty,
        figures=_test_figures(
            folds.y_test, test_scores, choice.threshold, test, cost_summary
        ),
        capacity=capacity,
        test_scores=_score_table(
            split, folds.y_test, test_scores, choice.threshold, config
        ),
        prior_shift=prior_shift,
        threshold_adaptation=adaptation,
        cost_curve=cost_summary,
        audit=_audit(folds.y_test, test_scores, choice.threshold, config),
        event_level=_event_level(split.test, test_scores, choice.threshold, config),
        account_ranking=_account_ranking(
            split.test, test_scores, config, split.validation, validation_scores
        ),
        new_accounts=new_account_report(
            split.test,
            split.train,
            test_scores,
            apply_threshold(test_scores, choice.threshold),
            target,
            config.data.time_column,
            evaluation.bootstrap_resamples,
            evaluation.confidence_level,
            config.seed,
        ),
    )


_RANKING_INTERVAL_KEYS = {
    "lower": "pr_auc_lower",
    "upper": "pr_auc_upper",
    "difference": "difference_from_max",
    "difference_lower": "difference_lower",
    "difference_upper": "difference_upper",
    "share_not_positive": "share_not_positive",
}


def _table_by_decay(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        f"{decay:g}": {key: float(value) for key, value in row.items()}
        for decay, row in table.iterrows()
    }


def _account_ranking(
    fold: pd.DataFrame,
    scores: np.ndarray,
    config: Config,
    previous: pd.DataFrame,
    previous_scores: np.ndarray,
) -> dict[str, Any] | None:
    target = config.data.target
    time_column = config.data.time_column
    report = account_ranking_report(fold, scores, target, time_column=time_column)
    evaluation = config.evaluation
    if report is not None and evaluation.account_decays is not None:
        grid = decay_grid(fold, scores, evaluation.account_decays, target, time_column)
        report["decay_grid"] = _table_by_decay(grid)
    if report is not None:
        # The validation fold precedes the test fold and is scored by the same model
        warm = warm_start_grid(
            previous,
            previous_scores,
            fold,
            scores,
            evaluation.account_decays or (),
            target,
            time_column,
        )
        report["warm_start"] = _table_by_decay(warm)
    if report is None or evaluation.bootstrap_resamples == 0:
        return report
    intervals = account_ranking_intervals(
        fold,
        scores,
        evaluation.bootstrap_resamples,
        evaluation.confidence_level,
        config.seed,
        target,
        time_column=config.data.time_column,
    )
    for aggregation, row in intervals.iterrows():
        report[aggregation].update(
            {
                key: float(row[column])
                for column, key in _RANKING_INTERVAL_KEYS.items()
                if column in row and pd.notna(row[column])
            }
        )
    return report


def _json_safe(value: Any) -> Any:
    # JSON has no inf or NaN
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def save_artifacts(
    result: TrainingResult,
    config: Config,
    output_dir: Path,
    synthetic: bool = False,
    data_sha256: str | None = None,
    state: AccountStateStore | None = None,
) -> dict[str, Path]:
    """Write the model, features, metrics, tables, and figures to disk.

    Parameters
    ----------
    result
        Output of :func:`run_training`.
    config
        Configuration of the run, recorded in ``metrics.json``.
    output_dir
        Directory to write to; created if missing.
    synthetic
        Whether the data came from the synthetic generator, recorded so that
        the metrics are not mistaken for PaySim results.
    data_sha256
        Digest of the raw data file, see
        :func:`fraud_detection.data.versioning.data_fingerprint`.
    state
        Account state after the full log, stored with the scoring artifact
        so that the service needs no history in its requests.

    Returns
    -------
    dict
        Artifact name mapped to its path; ``artifact`` is a directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "model": output_dir / "model.pkl",
        "features": output_dir / "features.json",
        "metrics": output_dir / "metrics.json",
        "splits": output_dir / "split_summary.csv",
        "segments": output_dir / "test_segments.csv",
        "drift": output_dir / "validation_test_drift.csv",
        "artifact": output_dir / "artifact",
    }
    with paths["model"].open("wb") as fh:
        pickle.dump(result.model, fh)
    paths["features"].write_text(json.dumps(result.features, indent=2) + "\n")
    metrics = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "data_sha256": data_sha256,
        "model": config.model.name,
        "model_params": dict(config.model.params),
        "resampling": asdict(config.resampling),
        "seed": config.seed,
        "environment": environment_info(),
        "threshold": asdict(result.threshold),
        "validation": result.validation,
        "test": result.test,
    }
    if result.capacity is not None:
        metrics["capacity"] = result.capacity
    if result.prior_shift is not None:
        metrics["prior_shift"] = result.prior_shift
    if result.cost_curve is not None:
        metrics["cost_curve"] = result.cost_curve
    if result.audit is not None:
        metrics["audit"] = result.audit
    if result.event_level is not None:
        metrics["event_level"] = result.event_level
    if result.account_ranking is not None:
        metrics["account_ranking"] = result.account_ranking
    if result.new_accounts is not None:
        metrics["new_accounts"] = result.new_accounts
    paths["metrics"].write_text(json.dumps(_json_safe(metrics), indent=2) + "\n")
    result.splits.to_csv(paths["splits"])
    if result.test_scores is not None:
        paths["test_scores"] = output_dir / "test_scores.csv"
        result.test_scores.to_csv(paths["test_scores"])
    result.segments.to_csv(paths["segments"], index=False)
    result.drift.to_csv(paths["drift"])
    if result.threshold_adaptation is not None:
        paths["threshold_adaptation"] = output_dir / "threshold_adaptation.csv"
        result.threshold_adaptation.to_csv(paths["threshold_adaptation"])
    if result.intervals is not None:
        paths["intervals"] = output_dir / "test_intervals.csv"
        result.intervals.to_csv(paths["intervals"], index_label="metric")
    if result.threshold_uncertainty is not None:
        paths["threshold_uncertainty"] = output_dir / "threshold_uncertainty.csv"
        result.threshold_uncertainty.to_csv(paths["threshold_uncertainty"], index=False)
    if result.figures:
        paths["figures"] = output_dir / "figures"
        paths["figures"].mkdir(exist_ok=True)
        for name, fig in result.figures.items():
            fig.savefig(paths["figures"] / f"{name}.png", dpi=150, bbox_inches="tight")
    artifact = ModelArtifact(
        model=result.model,
        schema=result.schema,
        threshold=result.threshold.threshold,
        metadata=artifact_metadata(
            config.model.name, config.seed, synthetic, data_sha256
        ),
        state=state,
    )
    save_artifact(artifact, paths["artifact"])
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``train`` command."""
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="YAML configuration file (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Artifact directory (default: paths.artifacts from the config).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        metavar="N",
        help="Train on N synthetic rows instead of the PaySim file.",
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=None,
        help="YAML model section, such as best_params.yaml from the tune command,"
        " that replaces the model section of the config.",
    )
    parser.add_argument(
        "--account-state",
        action="store_true",
        help="Replay the full log into an account-state snapshot and store it"
        " with the scoring artifact.",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Log the run to MLflow, regardless of tracking.enabled.",
    )
    parser.add_argument(
        "--run-name", default=None, help="Display name of the MLflow run."
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``train`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    result = run_training(df, config)
    output = args.output or config.paths.artifacts
    synthetic = args.synthetic_rows is not None
    digest = None if synthetic else data_fingerprint(config.paths.raw_data)
    state = None
    if args.account_state:
        state = AccountStateStore.from_log(df, config.features, config.data.time_column)
    paths = save_artifacts(result, config, output, synthetic, digest, state)
    test = result.test
    logger.info(
        "Test PR-AUC %.4f, recall %.3f, precision %.3f at threshold %.4g",
        test["pr_auc"],
        test["decision_recall"],
        test["decision_precision"],
        result.threshold.threshold,
    )
    logger.info("Artifacts written to %s", paths["metrics"].parent)
    if args.track or config.tracking.enabled:
        from fraud_detection.tracking import log_training_run

        run_id = log_training_run(
            result, config, paths, synthetic, args.run_name, data_sha256=digest
        )
        logger.info("Logged MLflow run %s", run_id)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m fraud_detection.train``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return run_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

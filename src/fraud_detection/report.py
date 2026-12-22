"""Markdown report of a training run.

Collects the files written by ``fraud-detection train`` into one document:
provenance (data source and digest, package version, model, seed), fold
sizes, validation and test metrics at the chosen threshold, the alert-capacity
policy when configured, the label-free estimate of the test fraud rate, the
recall estimated from an audit of unflagged test rows when configured,
detection per fraud event, test metrics on accounts absent from training,
block bootstrap intervals at the fixed threshold and with the threshold choice
repeated, test metrics by segment,
validation-to-test drift, and links to the test-fold figures. Tables from
``fraud-detection backtest``, ``fraud-detection label-delay``,
``fraud-detection retraining``, and the evasion commands (``fraud-detection
evasion`` and ``fraud-detection evasion-augmentation``) are appended when
their output directories are given.

The report only restates numbers already on disk. A run on synthetic data is
labelled as such at the top of the document.

Usage::

    fraud-detection report --run artifacts/model
    fraud-detection report --run artifacts/model --backtest artifacts/backtest
    fraud-detection report --run artifacts/model --retraining artifacts/retraining
    fraud-detection report --run artifacts/model --evasion artifacts/evasion
    fraud-detection report --run artifacts/model --output reports/run_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.account_ranking import (
    AGGREGATIONS,
    DECAY_COLUMN_PREFIX,
)
from fraud_detection.evaluation.queue_sensitivity import (
    JOINT_SENSITIVITY_COLUMNS,
    SENSITIVITY_COLUMNS,
)
from fraud_detection.evaluation.queue_threshold import QUEUE_COST_METRICS
from fraud_detection.evaluation.retraining import DRIFT, STATIC
from fraud_detection.monitoring.drift import SCORE_COLUMN

logger = logging.getLogger(__name__)

HEADLINE_METRICS: tuple[str, ...] = (
    "n",
    "positives",
    "prevalence",
    "pr_auc",
    "roc_auc",
    "recall@p0.9",
    "precision@r0.8",
    "decision_precision",
    "decision_recall",
    "decision_normalized_cost",
    "calibration_brier",
    "calibration_ece",
)
QUEUE_ROWS: dict[str, str] = {
    "alerts": "Alerts",
    "reviewed": "Reviewed",
    "unreviewed": "Unreviewed at the end",
    "mean_backlog": "Mean backlog",
    "max_backlog": "Maximum backlog",
    "mean_delay": "Mean review delay",
    "p90_delay": "90th percentile of review delay",
    "max_delay": "Maximum delay",
    "frauds_alerted": "Frauds alerted",
    "mean_fraud_delay": "Mean review delay of frauds",
    "fraud_amount_steps": "Fraud amount times delay (amount-steps)",
    "max_exposed_fraud_amount": "Maximum fraud amount waiting",
    "unreviewed_fraud_amount": "Fraud amount unreviewed at the end",
}
PROFILE_ROWS: tuple[str, ...] = (
    "min_hourly_capacity",
    "max_hourly_capacity",
    "recall",
    "precision",
    "normalized_cost",
    "mean_backlog",
    "max_backlog",
    "mean_delay",
    "p90_delay",
    "unreviewed",
)
REVIEW_ORDER_ROWS: tuple[str, ...] = (
    "mean_fraud_delay",
    "unreviewed_frauds",
    "unreviewed_fraud_amount",
    "max_exposed_fraud_amount",
    "fraud_amount_steps",
    "exposure_vs_arrival",
    "mean_delay",
    "max_delay",
)
REVIEW_TIME_ROWS: tuple[str, ...] = (
    "mean_backlog",
    "max_backlog",
    "max_backlog_lower",
    "max_backlog_upper",
    "mean_delay",
    "mean_delay_lower",
    "mean_delay_upper",
    "p90_delay",
    "mean_fraud_delay",
    "unreviewed",
)
TEAM_ROWS: tuple[str, ...] = (
    "mean_backlog",
    "max_backlog",
    "mean_delay",
    "p90_delay",
    "mean_fraud_delay",
    "unreviewed",
    "delay_vs_single",
    "delay_vs_single_lower",
    "delay_vs_single_upper",
)
CAPACITY_METRICS: tuple[str, ...] = (
    "alerts_per_step",
    "capped_steps",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "normalized_cost",
)
PRIOR_SHIFT_ROWS: dict[str, str] = {
    "source_prior": "Validation fraud rate (reference)",
    "mean_posterior": "Mean calibrated score on test",
    "em_prior": "EM estimate (Saerens et al., 2002)",
    "observed_rate": "Observed test fraud rate",
    "mean_posterior_error": "Absolute error of the mean score",
    "em_error": "Absolute error of the EM estimate",
}
EVENT_ROWS: dict[str, str] = {
    "events": "Fraud events in the test fold",
    "detected_events": "Events detected",
    "event_recall": "Event recall",
    "transfer_recall": "Share of events flagged on the transfer",
    "cash_out_recall": "Share of events flagged on the cash-out",
    "fraud_amount": "Stolen amount",
    "amount_recall": "Share of the stolen amount in detected events",
    "alerts_per_detected_event": "Fraud alerts per detected event",
}
NEW_ACCOUNT_ROWS: dict[str, str] = {
    "rows": "Test rows",
    "frauds": "Frauds",
    "prevalence": "Prevalence",
    "alerts": "Alerts",
    "recall": "Recall",
    "precision": "Precision",
    "pr_auc": "PR-AUC",
    "events": "Fraud events",
    "event_recall": "Event recall",
}
AUDIT_ROWS: dict[str, str] = {
    "unflagged": "Unflagged test rows",
    "audit_size": "Rows audited",
    "strata": "Score strata",
    "allocation": "Allocation",
    "alert_frauds": "Frauds confirmed among alerts",
    "audit_frauds": "Frauds found by the audit",
    "missed_frauds_estimate": "Estimated missed frauds",
    "missed_frauds_se": "Standard error of the estimate",
    "recall_estimate": "Estimated recall",
    "recall_lower": "Lower end of the recall interval",
    "recall_upper": "Upper end of the recall interval",
    "observed_missed_frauds": "Observed missed frauds",
    "observed_recall": "Observed recall",
    "target_half_width": "Target half-width of the recall interval",
    "planned_audit_size": "Audit size planned for the target",
}
PLANNING_ROWS: tuple[str, ...] = ("target_half_width", "planned_audit_size")
DRIFT_ROWS = 10
FIGURES: dict[str, str] = {
    "precision_recall": "Precision-recall curve of the test fold",
    "reliability": "Reliability diagram of the test fold",
    "cost_curve": "Cost curves of the test fold",
}
COST_CURVE_ROWS: dict[str, str] = {
    "operating_pc": "Probability cost PC(+) at the observed condition",
    "threshold_nec": "NEC of the validation threshold",
    "envelope_nec": "NEC of the best test threshold (envelope)",
    "regret": "Difference",
    "threshold_area": "Area under the threshold line",
    "envelope_area": "Area under the envelope",
    "pc_better_than_trivial": "Share of PC(+) where it beats both trivial rules",
}

EVASION_STRATEGIES: dict[str, str] = {
    "amount_splitting": "Amount splitting",
    "delayed_cash_out": "Delayed cash-out",
    "spread_splitting": "Spread splitting",
    "spread_and_delay": "Spread splitting with a delayed cash-out",
    "best_response": "Best response",
    "mule_chain": "Mule chain",
    "shared_mule": "Shared mule",
    "mule_network": "Mule network",
}
EVASION_ABLATIONS: dict[str, str] = {
    "feature": "feature-group ablation",
    "window": "window ablation",
}
EVASION_AUGMENTATION: dict[str, str] = {
    "evasion_augmentation": "Evasion-augmented training",
    "evasion_augmentation_grid": "Generalisation grid of the augmentation",
    "routing_augmentation": "Training with routed copies",
    "routing_best_response": "Best response over routings",
    "iterated_response": "Iterated best response",
}
# Columns of the evasion tables that identify a row rather than measure it
EVASION_INDEX = (
    "features",
    "window_steps",
    "parts",
    "steps",
    "delay",
    "hops",
    "thefts",
    "chains",
    "concentration",
    "hop_spread",
    "test_log",
    "test_parts",
    "test_steps",
    "test_delay",
    "test_thefts",
    "test_hops",
    "test_chains",
    "test_hop_spread",
    "model",
    "round",
)
STRESS_COLUMNS = (
    "events",
    "alerts",
    "event_recall",
    "transfer_recall",
    "cash_out_recall",
    "pr_auc",
    "cheapest_for",
    "mule_accounts",
    "mule_share",
    *(f"account_pr_auc_{aggregation}" for aggregation in AGGREGATIONS),
    "n_features",
    "threshold",
)

SYNTHETIC_NOTICE = (
    "> These numbers come from the synthetic generator. They test the pipeline"
    " and say nothing about performance on PaySim.\n"
)


def _read_csv(path: Path, index_col: str | None = None) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return pd.read_csv(path, index_col=index_col)


def provenance_section(metrics: dict[str, Any]) -> str:
    """Data source, code version, and model settings of the run."""
    threshold = metrics.get("threshold", {})
    source = "synthetic generator" if metrics.get("synthetic_data") else "PaySim file"
    rows = {
        "Data source": source,
        "Data SHA-256": metrics.get("data_sha256") or "not recorded",
        "Package version": metrics.get("package_version", "unknown"),
        "Model": metrics.get("model", "unknown"),
        "Model parameters": json.dumps(metrics.get("model_params", {})),
        "Resampling": json.dumps(metrics.get("resampling", {})),
        "Seed": metrics.get("seed", "unknown"),
        "Threshold strategy": threshold.get("strategy", "unknown"),
        "Threshold": _format_value(threshold.get("threshold")),
    }
    lines = ["| Item | Value |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in rows.items()]
    return "\n".join(lines) + "\n"


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def metrics_section(metrics: dict[str, Any]) -> str:
    """Headline metrics of the validation and test folds side by side."""
    table = pd.DataFrame(
        {
            fold: [metrics.get(fold, {}).get(name) for name in HEADLINE_METRICS]
            for fold in ("validation", "test")
        },
        index=pd.Index(HEADLINE_METRICS, name="metric"),
    ).astype(float)
    return markdown_table(table)


def capacity_section(capacity: dict[str, Any]) -> str:
    """Alerts per step chosen under the review budget and its fold metrics."""
    table = pd.DataFrame(
        {
            fold: [capacity[fold].get(name) for name in CAPACITY_METRICS]
            for fold in ("validation", "test")
        },
        index=pd.Index(CAPACITY_METRICS, name="metric"),
    ).astype(float)
    intro = (
        f"Budget of {capacity['budget']} alerts per step; the validation fold "
        f"selects k = {capacity['k']}. Within each step, the k highest scores at "
        f"or above the threshold {_format_value(capacity.get('min_score'))} are "
        "flagged. `capped_steps` is the share of steps in which the threshold "
        "admits more than k rows.\n\n"
    )
    section = intro + markdown_table(table)
    if "queue" in capacity:
        section += "\n" + queue_section(capacity["queue"])
    if capacity.get("review_orders"):
        section += "\n" + review_order_section(capacity["review_orders"])
    if capacity.get("waiting_bounds"):
        section += "\n" + waiting_bound_section(capacity["waiting_bounds"])
    if capacity.get("profiles"):
        section += "\n" + profile_section(capacity["profiles"])
    if capacity.get("review_times"):
        section += "\n" + review_time_section(capacity["review_times"])
    if capacity.get("team_sizes"):
        section += "\n" + team_size_section(capacity["team_sizes"])
    if capacity.get("queue_thresholds"):
        section += "\n" + queue_threshold_section(capacity["queue_thresholds"])
    if capacity.get("queue_sensitivity"):
        section += "\n" + queue_sensitivity_section(capacity["queue_sensitivity"])
    if capacity.get("joint_policy"):
        section += "\n" + joint_policy_section(capacity["joint_policy"])
    if capacity.get("joint_choice"):
        section += "\n" + joint_choice_section(capacity["joint_choice"])
    if capacity.get("joint_sensitivity"):
        section += "\n" + joint_sensitivity_section(capacity["joint_sensitivity"])
    return section


def review_order_section(rows: list[dict[str, Any]]) -> str:
    """Review queue worked by arrival, by score, and by expected loss."""
    table = pd.DataFrame(rows).set_index("order")[list(REVIEW_ORDER_ROWS)]
    intro = (
        "Review queue under different orders of the waiting alerts, with the same "
        "alerts and budget. `expected_loss` ranks by the calibrated probability of "
        "fraud times the amount, and `loss_rate`, present when review times "
        "depend on the transaction type, divides it by the expected review time. "
        "`mean_fraud_delay` covers every alerted fraud, "
        "with unreviewed ones censored at the last step, and "
        "`exposure_vs_arrival` is the fraud amount times delay relative to the "
        "first-in, first-out order.\n\n"
    )
    return intro + markdown_table(table.astype(float))


def waiting_bound_section(rows: list[dict[str, Any]]) -> str:
    """Expected-loss order with maximum waits, between arrival and no bound."""
    table = pd.DataFrame(rows).set_index("order")[list(REVIEW_ORDER_ROWS)]
    intro = (
        "Review queue by expected loss with a maximum wait. Under `max_wait_g`, "
        "an alert whose review has not started g steps after its arrival step "
        "goes before all others, in order of arrival. `arrival` and "
        "`expected_loss` are the two orders without a maximum wait.\n\n"
    )
    return intro + markdown_table(table.astype(float))


def review_time_section(rows: list[dict[str, Any]]) -> str:
    """Review queue under equal, type-dependent, and random review times."""
    table = pd.DataFrame(rows).set_index("review_time")[list(REVIEW_TIME_ROWS)]
    intro = (
        "Review queue with unequal review times and the same expected work. "
        "`by_type` scales the time by transaction type, and `random` adds a "
        "log-normal factor per alert and reports means over draws, with the "
        "central range over draws for the maximum backlog and the mean delay. "
        "The alerts are the same in every row.\n\n"
    )
    return intro + markdown_table(table.astype(float))


def team_size_section(rows: list[dict[str, Any]]) -> str:
    """Review queue of a single server and of teams of the same total rate."""
    table = pd.DataFrame(rows).set_index("reviewers")[list(TEAM_ROWS)]
    intro = (
        "Review queue by number of reviewers, who share the budget equally. The "
        "total review rate and the review times are the same in every row. "
        "`delay_vs_single` is the difference in mean delay from the single "
        "server over all alerts, with unreviewed ones censored at the last step, "
        "and its central range over draws of the review times.\n\n"
    )
    return intro + markdown_table(table.astype(float))


def queue_threshold_section(rows: list[dict[str, Any]]) -> str:
    """Cost-optimal threshold with and without the cost of review delay."""
    table = pd.DataFrame(rows)
    table.insert(
        0, "setting", table["order"] + ", " + table["rule"] + ", " + table["fold"]
    )
    table = table.set_index("setting")[list(QUEUE_COST_METRICS)]
    intro = (
        "Thresholds chosen on validation by misclassification cost alone "
        "(`unconstrained`) and by misclassification cost plus the cost of the "
        "fraud amount waiting for review (`queue_aware`), for the queue worked "
        "by arrival and by expected loss. `total_cost` is the sum of both "
        "costs. The validation rows show the fold the thresholds were fitted "
        "on.\n\n"
    )
    return intro + markdown_table(table.astype(float))


def queue_sensitivity_section(rows: list[dict[str, Any]]) -> str:
    """Queue-aware threshold over a grid of delay costs and review budgets."""
    table = pd.DataFrame(rows).set_index("order")[list(SENSITIVITY_COLUMNS[1:])]
    intro = (
        "The `queue_aware` threshold recomputed for each budget `capacity` "
        "(reviews per step) and delay cost `amount_step_cost`. "
        "`change_vs_unconstrained` is the total cost minus that of the "
        "cost-optimal threshold under the same budget and delay cost; it cannot "
        "be positive on validation, where the threshold is fitted, but can be "
        "on test.\n\n"
    )
    return intro + markdown_table(table.astype(float))


def joint_policy_section(joint: dict[str, Any]) -> str:
    """Threshold, order, and maximum wait chosen together, against the reference."""

    def rule(row: dict[str, Any]) -> str:
        wait = row.get("max_wait")
        return row["order"] + ("" if wait is None else f" (max wait {int(wait)})")

    table = pd.DataFrame(
        [{"setting": f"{r['policy']}, {r['fold']}", **r} for r in joint["policies"]]
    ).set_index("setting")[list(QUEUE_COST_METRICS)]
    candidates = pd.DataFrame(
        [{"rule": rule(row), **row} for row in joint["candidates"]]
    ).set_index("rule")[["threshold", "validation_total_cost", "test_total_cost"]]
    chosen = next(row for row in joint["policies"] if row["policy"] == "joint")
    difference = joint["test_difference"]
    text = (
        "Threshold, review order, and maximum wait chosen together on validation "
        "(`joint`) against the cost-optimal threshold worked first in, first out "
        f"(`reference`). The chosen order is {rule(chosen)}. On test the total "
        f"cost changes by {_format_value(difference['estimate'])}"
    )
    if difference.get("n_valid"):
        text += (
            f", with a block bootstrap interval of "
            f"[{_format_value(difference['lower'])}, "
            f"{_format_value(difference['upper'])}] over blocks of 24 steps"
        )
    return (
        f"{text}.\n\n{markdown_table(table.astype(float))}\n"
        "Best threshold on validation for each order and maximum wait:\n\n"
        f"{markdown_table(candidates.astype(float))}"
    )


def joint_choice_section(choice: dict[str, Any]) -> str:
    """Joint policy chosen again on resampled validation days."""
    intervals = pd.DataFrame(choice["test_difference"]).T
    intervals.index.name = "source"
    intervals = intervals[["estimate", "lower", "upper", "std_error", "n_valid"]]
    shares = pd.DataFrame(
        [
            {
                "policy": row["order"]
                + ("" if row.get("max_wait") is None else f", wait {row['max_wait']}")
                + (" (observed)" if row["observed"] else ""),
                "share": row["share"],
            }
            for row in choice["choices"]
        ]
    )
    text = (
        f"The joint policy and the reference threshold chosen again on "
        f"{choice['replicates']} block bootstrap resamples of the validation "
        "days. `validation` is the variation of the choice on the observed test "
        "fold; `both` adds an independent resample of the test days. The "
        "estimate is the observed test cost difference of the joint policy from "
        "the reference.\n\n"
    )
    body = text + markdown_table(intervals.astype(float))
    if len(shares):
        body += "\nShare of resamples choosing each order and maximum wait:\n\n"
        body += markdown_table(shares.set_index("policy").astype(float))
    return body


def joint_sensitivity_section(rows: list[dict[str, Any]]) -> str:
    """Joint review policy chosen again for every budget and delay cost."""
    table = pd.DataFrame(rows)
    table["policy"] = [
        row["order"]
        + ("" if row.get("max_wait") is None else f", wait {row['max_wait']}")
        for row in rows
    ]
    numeric = [c for c in JOINT_SENSITIVITY_COLUMNS if c not in ("order", "max_wait")]
    table = table.set_index("policy")[numeric]
    intro = (
        "Threshold, order, and maximum wait chosen together on validation for "
        "each budget `capacity` and delay cost `amount_step_cost`, against the "
        "cost-optimal threshold worked first in, first out under the same "
        "budget and delay cost. `test_difference` is the test cost of the chosen "
        "policy minus that of the reference; a negative value in every row "
        "means the gain does not rest on the assumed budget and delay cost.\n\n"
    )
    return intro + markdown_table(table.astype(float))


def profile_section(profiles: list[dict[str, Any]]) -> str:
    """Capped rule and review queue under each hour-of-day capacity profile."""
    table = pd.DataFrame(profiles).set_index("profile")[list(PROFILE_ROWS)]
    intro = (
        "Every profile has the same daily budget and the same threshold; only "
        "the allocation of reviews over the hours of the day differs. "
        "`alert_matched` follows the validation alerts per hour, and "
        "`operator` uses the configured weights. Recall, precision, and "
        "normalised cost refer to the capped rule; backlog, delay, and "
        "unreviewed alerts refer to the review queue.\n\n"
    )
    return intro + markdown_table(table.astype(float))


def threshold_uncertainty_section(table: pd.DataFrame) -> str:
    """Test metrics with the threshold choice repeated on resampled validation."""
    intro = (
        "Block bootstrap intervals by source of variation. `validation` repeats "
        "the threshold choice on resampled validation steps and scores the "
        "observed test fold, `test` resamples the test steps at the fixed "
        "threshold, and `both` does the two independently. The model is fixed. "
        "Replicates that flag nothing are left out of the threshold interval, "
        "and `n_valid` counts the replicates used.\n\n"
    )
    return intro + markdown_table(table)


def queue_section(queue: dict[str, Any]) -> str:
    """Backlog and delay of the test alerts reviewed first in, first out."""
    lines = ["| Quantity | Value |", "|---|---|"]
    lines += [
        f"| {label} | {_format_value(queue.get(key))} |"
        for key, label in QUEUE_ROWS.items()
    ]
    intro = (
        f"Test alerts at or above the threshold wait in a first-in, first-out "
        f"queue and {_format_value(queue.get('capacity'))} are reviewed per step, "
        "so alerts beyond the budget are delayed instead of dropped. Delays are "
        "in steps; alerts still waiting at the end of the test period are "
        "unreviewed, with delays censored there.\n\n"
    )
    return intro + "\n".join(lines) + "\n"


def cost_curve_section(summary: dict[str, Any]) -> str:
    """Normalised expected cost of the threshold against the envelope."""
    lines = ["| Quantity | Value |", "|---|---|"]
    lines += [
        f"| {label} | {_format_value(summary.get(key))} |"
        for key, label in COST_CURVE_ROWS.items()
    ]
    intro = (
        "Normalised expected cost (Drummond and Holte, 2006) of the test fold. "
        "The envelope is the best threshold for each condition chosen with the "
        "test labels, so the difference is the cost of fixing the threshold on "
        "validation. Areas average NEC over a uniform PC(+).\n\n"
    )
    return intro + "\n".join(lines) + "\n"


def prior_shift_section(prior_shift: dict[str, Any]) -> str:
    """Label-free estimates of the test fraud rate against the observed rate."""
    lines = ["| Quantity | Value |", "|---|---|"]
    lines += [
        f"| {label} | {_format_value(prior_shift.get(key))} |"
        for key, label in PRIOR_SHIFT_ROWS.items()
    ]
    converged = "converged" if prior_shift.get("em_converged") else "did not converge"
    note = (
        "Test scores are Platt-calibrated on the validation fold; the EM "
        f"iteration {converged} after {prior_shift.get('em_iterations')} steps.\n\n"
    )
    return note + "\n".join(lines) + "\n"


def audit_section(audit: dict[str, Any]) -> str:
    """Recall estimated from the alerts and the audit, against the observed."""
    lines = ["| Quantity | Value |", "|---|---|"]
    lines += [
        f"| {label} | {_format_value(audit.get(key))} |"
        for key, label in AUDIT_ROWS.items()
        if key in audit or key not in PLANNING_ROWS
    ]
    note = (
        "Only the labels of the alerts and of a stratified random sample of "
        "the unflagged test rows enter the estimate; the missed frauds are "
        "estimated by the Horvitz-Thompson estimator, and the interval at "
        f"confidence {_format_value(audit.get('confidence'))} is a normal "
        "approximation. The observed values use every test label and are "
        "available offline only. The planned size, when shown, treats this "
        "audit as a pilot and gives the audit size under the same strata and "
        "allocation whose recall interval has the target half-width, to first "
        "order.\n\n"
    )
    return note + "\n".join(lines) + "\n"


def event_section(event_level: dict[str, Any]) -> str:
    """Detection, stolen amount, and alert load per fraud event."""
    lines = ["| Quantity | Value |", "|---|---|"]
    lines += [
        f"| {label} | {_format_value(event_level.get(key))} |"
        for key, label in EVENT_ROWS.items()
    ]
    note = (
        "A fraud event is a transfer and the cash-out of its receiving account "
        "in the same step; it counts as detected when either row is flagged at "
        "the validation threshold. The stolen amount of an event is the amount "
        "of its transfer.\n\n"
    )
    return note + "\n".join(lines) + "\n"


def new_accounts_section(new_accounts: dict[str, Any]) -> str:
    """Test metrics on destinations absent from and present in training."""
    lines = ["| Quantity | New destination | Seen destination |", "|---|---|---|"]
    lines += [
        f"| {label} | {_format_value(new_accounts['new'].get(key))} "
        f"| {_format_value(new_accounts['seen'].get(key))} |"
        for key, label in NEW_ACCOUNT_ROWS.items()
    ]
    note = (
        "A destination is new when it appears nowhere in the training fold. A "
        "fraud event is new when the account that receives its transfer is "
        "new. PR-AUC depends on the prevalence of each group.\n\n"
    )
    body = note + "\n".join(lines) + "\n"
    differences = []
    for key, label in (
        ("recall_difference", "recall"),
        ("event_recall_difference", "event recall"),
    ):
        values = new_accounts.get(key)
        if values is None or values.get("lower") is None:
            continue
        differences.append(
            f"{label} {_format_value(values['estimate'])} "
            f"{_ranking_interval(values, 'lower', 'upper')}"
        )
    if differences:
        body += (
            "\nDifference, new minus seen, with a percentile interval of a block "
            f"bootstrap over the test steps: {'; '.join(differences)}.\n"
        )
    return body


def _ranking_interval(values: dict[str, Any], lower: str, upper: str) -> str:
    if lower not in values or upper not in values:
        return ""
    return f"[{_format_value(values[lower])}, {_format_value(values[upper])}]"


def account_ranking_section(ranking: dict[str, Any]) -> str:
    """Account-level PR-AUC and R-precision of each score aggregation."""
    names = [name for name in AGGREGATIONS if name in ranking]
    with_intervals = any("pr_auc_lower" in ranking[name] for name in names)
    if with_intervals:
        lines = [
            "| Aggregation | PR-AUC | Interval | R-precision "
            "| Difference from max | Interval |",
            "|---|---|---|---|---|---|",
        ]
    else:
        lines = ["| Aggregation | PR-AUC | R-precision |", "|---|---|---|"]
    for name in names:
        values = ranking[name]
        cells = [name, _format_value(values["pr_auc"])]
        if with_intervals:
            cells.append(_ranking_interval(values, "pr_auc_lower", "pr_auc_upper"))
        cells.append(_format_value(values["r_precision"]))
        if with_intervals:
            cells += [
                _format_value(values.get("difference_from_max")),
                _ranking_interval(values, "difference_lower", "difference_upper"),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    note = (
        f"{ranking['accounts']} accounts receive a transfer in the test fold, "
        f"of which {ranking['mule_accounts']} receive a fraudulent one (mule "
        f"share {_format_value(ranking['mule_share'])}, the PR-AUC of a "
        "random ranking). Each account is scored by aggregating the scores of "
        "the test rows it receives. R-precision is the precision "
        "among as many top-ranked accounts as there are mules.\n\n"
    )
    if with_intervals:
        note += (
            "Intervals are percentile intervals of a block bootstrap that "
            "resamples the steps of each account's first received transfer; "
            "the difference from `max` is paired, with the same resamples for "
            "both rankings.\n\n"
        )
    body = note + "\n".join(lines) + "\n"
    if ranking.get("decay_grid"):
        body += "\n" + _decay_grid_section(ranking["decay_grid"])
    if ranking.get("warm_start"):
        body += "\n" + _warm_start_section(ranking["warm_start"])
    return body


def _warm_start_section(grid: dict[str, dict[str, float]]) -> str:
    lines = [
        "Propagated score with a cold start and with the suspicion of the "
        "validation fold carried into the test fold, discounted by the decay "
        "at the boundary. Carried counts are test candidates that start with "
        "positive suspicion.\n",
        "| Decay | Cold PR-AUC | Warm PR-AUC | Difference | Cold R-precision "
        "| Warm R-precision | Carried accounts | Carried mules |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for decay, values in grid.items():
        cells = [decay]
        cells += [
            _format_value(values[key])
            for key in (
                "cold_pr_auc",
                "warm_pr_auc",
                "pr_auc_difference",
                "cold_r_precision",
                "warm_r_precision",
            )
        ]
        cells += [str(int(values["carried_accounts"]))]
        cells += [str(int(values["carried_mules"]))]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _decay_grid_section(grid: dict[str, dict[str, float]]) -> str:
    lines = [
        "Propagated score by decay; a decay of 0 is the maximum.\n",
        "| Decay | PR-AUC | R-precision |",
        "|---|---|---|",
    ]
    for decay, values in grid.items():
        cells = [decay, _format_value(values["pr_auc"])]
        cells.append(_format_value(values["r_precision"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def threshold_adaptation_section(table: pd.DataFrame) -> str:
    """Test cost of the fixed threshold against the prior-adapted Bayes rules."""
    note = (
        "Each rule is applied once to the test fold. `validation_threshold` is "
        "the cost-optimal threshold of the validation fold; the `bayes_*` rules "
        "flag a transaction when its Platt-calibrated posterior, adjusted to "
        "`assumed_prior`, reaches c_FP / (c_FP + c_FN). The observed-rate rule "
        "uses the test labels and is a reference only. `cost_change` is "
        "relative to the validation threshold.\n\n"
    )
    return note + markdown_table(table)


def drift_section(drift: pd.DataFrame, n_rows: int = DRIFT_ROWS) -> str:
    """Score drift and the features with the largest PSI.

    Parameters
    ----------
    drift
        Contents of ``validation_test_drift.csv``, indexed by variable.
    n_rows
        Number of features listed, in decreasing order of PSI.

    Returns
    -------
    str
        Markdown with a status count and a table of the score and the top
        features.
    """
    counts = drift["status"].value_counts()
    features = drift.drop(index=SCORE_COLUMN, errors="ignore")
    top = features.sort_values("psi", ascending=False).head(n_rows)
    listed = f"the {len(top)} features with the largest PSI"
    if SCORE_COLUMN in drift.index:
        top = pd.concat([drift.loc[[SCORE_COLUMN]], top])
        listed = "the score and " + listed
    columns = ["psi", "ks_statistic", "missing_reference", "missing_current", "status"]
    summary = (
        f"{len(drift)} variables: {counts.get('significant', 0)} significant, "
        f"{counts.get('moderate', 0)} moderate, {counts.get('stable', 0)} stable. "
        f"The table lists {listed}.\n\n"
    )
    return summary + markdown_table(top[columns])


def figures_section(figure_dir: Path, link_base: Path) -> str | None:
    """Image links to the test-fold figures written by ``train``, if any.

    Parameters
    ----------
    figure_dir
        ``figures/`` directory of the training run.
    link_base
        Directory of the report file; links are relative to it.

    Returns
    -------
    str or None
        Markdown image links, or ``None`` when no known figure exists.
    """
    links = [
        f"![{caption}]({Path(os.path.relpath(path, link_base)).as_posix()})\n"
        for name, caption in FIGURES.items()
        if (path := figure_dir / f"{name}.png").is_file()
    ]
    return "\n".join(links) if links else None


def backtest_section(backtest_dir: Path) -> str | None:
    """Per-window table and spread of the rolling-origin backtest, if present."""
    windows = _read_csv(backtest_dir / "backtest.csv", index_col="window")
    if windows is None:
        return None
    parts = ["### Windows\n", markdown_table(windows)]
    summary = _read_csv(backtest_dir / "backtest_summary.csv", index_col="metric")
    if summary is not None:
        parts += ["### Spread over evaluated windows\n", markdown_table(summary)]
    return "\n".join(parts)


def label_delay_section(label_delay_dir: Path) -> str | None:
    """Table of the label-delay experiment, if present."""
    table = _read_csv(label_delay_dir / "label_delay.csv", index_col="delay_steps")
    return None if table is None else markdown_table(table)


def policy_label(cadence: int) -> str:
    """Readable name of a retraining policy from its cadence."""
    if cadence == STATIC:
        return "static"
    if cadence == DRIFT:
        return "drift-triggered"
    return f"every {cadence} steps"


def retraining_section(retraining_dir: Path) -> str | None:
    """Policy table of the retraining simulation, if present."""
    summary = _read_csv(retraining_dir / "retraining_summary.csv")
    if summary is None:
        return None
    summary.insert(0, "policy", summary["cadence"].map(policy_label))
    summary = summary.drop(columns="cadence").set_index("policy")
    run_path = retraining_dir / "retraining_run.json"
    intro = ""
    if run_path.is_file():
        run = json.loads(run_path.read_text())
        settings = run.get("settings", {})
        intro = (
            f"Horizon of {settings.get('horizon_steps')} steps in windows of "
            f"{settings.get('window_steps')}, validation of "
            f"{settings.get('validation_steps')} steps before each refit, and a "
            f"label delay of {settings.get('label_delay_steps')} steps. The "
            "drift-triggered policy refits after a Page-Hinkley alarm on the "
            f"per-step mean score (delta = {settings.get('drift_delta')}, "
            f"lambda = {settings.get('drift_threshold')}). Costs are pooled over "
            "the horizon; `cost_vs_static` is the difference to the static "
            "model.\n\n"
        )
        if "cost_vs_static_lower" in summary:
            intro = intro.rstrip() + (
                " Its bounds come from a paired block bootstrap over the steps of "
                "the horizon with the fitted models held fixed, and "
                "`share_not_cheaper` is the share of replicates in which the "
                "policy costs at least as much as the static model.\n\n"
            )
        if run.get("synthetic_data"):
            intro = "Simulated on synthetic data. " + intro
    return intro + markdown_table(summary)


def _evasion_table(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    table = pd.read_csv(path)
    index = [c for c in table.columns if c in EVASION_INDEX]
    table = table.set_index(index) if index else table
    if columns is not None:
        kept = [c for c in columns if c in table.columns]
        # One column per decay of the propagated account score
        kept += [c for c in table.columns if c.startswith(DECAY_COLUMN_PREFIX)]
        table = table[kept]
    return table


def _format_setting(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return _format_value(value)


def _evasion_run_line(run_path: Path) -> str:
    if not run_path.is_file():
        return ""
    run = json.loads(run_path.read_text())
    settings = run.get("settings", {})
    if "grid" in run:
        settings = {**settings, **run["grid"]}
    parts = [f"Model `{run.get('model', 'unknown')}`, seed {run.get('seed')}"]
    if "threshold" in run:
        parts.append(
            f"threshold {_format_value(run['threshold'])}"
            f" ({run.get('threshold_strategy', 'unknown')})"
        )
    if "thresholds" in run:
        thresholds = ", ".join(
            f"{name} {_format_value(value)}"
            for name, value in run["thresholds"].items()
        )
        parts.append(f"thresholds: {thresholds}")
    if "training_copies" in run:
        parts.append(f"{run['training_copies']} training copies")
    line = "; ".join(parts) + "."
    if settings:
        listed = "; ".join(f"{k} = {_format_setting(v)}" for k, v in settings.items())
        line += f" Settings: {listed}."
    if run.get("synthetic_data"):
        line = "Run on synthetic data. " + line
    return line + "\n\n"


def _best_response_summary(run_path: Path) -> str:
    if not run_path.is_file():
        return ""
    summary = json.loads(run_path.read_text()).get("best_response")
    if not summary:
        return ""
    recall = _format_value(summary["event_recall"])
    lines = [
        f"Event recall under the best response: {recall}"
        f" ({summary['detected_events']} of {summary['events']} events detected"
        " under every edit of the budget).\n",
        "| Cheapest edit (m, s, d) | Events |",
        "|---|---|",
    ]
    lines += [
        f"| {edit.replace(',', ', ')} | {count} |"
        for edit, count in summary.get("cheapest_edit", {}).items()
    ]
    return "\n".join(lines) + "\n"


def _evasion_part(title: str, stem: Path, columns: Sequence[str] | None) -> str | None:
    csv = stem.with_name(stem.name + ".csv")
    if not csv.is_file():
        return None
    run_path = stem.with_name(stem.name + "_run.json")
    body = f"### {title}\n\n" + _evasion_run_line(run_path)
    body += markdown_table(_evasion_table(csv, columns))
    if stem.name == "evasion_best_response":
        summary = _best_response_summary(run_path)
        if summary:
            body += "\n" + summary
    return body


def evasion_section(evasion_dir: Path) -> str | None:
    """Stress-test, best-response, ablation, and augmentation tables, if present.

    Each table is preceded by the settings recorded in its run file. The
    stress-test tables keep the event-level columns; the augmentation tables
    are shown in full.
    """
    parts: list[str] = []
    for key, title in EVASION_STRATEGIES.items():
        stem = evasion_dir / f"evasion_{key}"
        part = _evasion_part(title, stem, STRESS_COLUMNS)
        if part is not None:
            parts.append(part)
        for kind, label in EVASION_ABLATIONS.items():
            ablation = stem.with_name(f"{stem.name}_{kind}_ablation")
            part = _evasion_part(f"{title}: {label}", ablation, STRESS_COLUMNS)
            if part is not None:
                parts.append(part)
    for name, title in EVASION_AUGMENTATION.items():
        part = _evasion_part(title, evasion_dir / name, None)
        if part is not None:
            parts.append(part)
    return "\n".join(parts) if parts else None


def build_report(
    run_dir: Path,
    backtest_dir: Path | None = None,
    label_delay_dir: Path | None = None,
    link_base: Path | None = None,
    retraining_dir: Path | None = None,
    evasion_dir: Path | None = None,
) -> str:
    """Assemble the Markdown report of a training run.

    Parameters
    ----------
    run_dir
        Output directory of ``fraud-detection train``; must hold
        ``metrics.json``.
    backtest_dir, label_delay_dir
        Output directories of the backtest and label-delay commands. Missing
        directories or files are skipped.
    link_base
        Directory the report will be written to, used to make figure links
        relative. Defaults to ``run_dir``.
    retraining_dir
        Output directory of the retraining command, skipped like the others.
    evasion_dir
        Output directory shared by the evasion and evasion-augmentation
        commands, skipped like the others.

    Returns
    -------
    str
        The report as Markdown.

    Raises
    ------
    FileNotFoundError
        If ``metrics.json`` is not in ``run_dir``.
    """
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"{metrics_path} not found; run `fraud-detection train` first"
        )
    metrics = json.loads(metrics_path.read_text())
    sections = ["# Training run report\n"]
    if metrics.get("synthetic_data"):
        sections.append(SYNTHETIC_NOTICE)
    sections += ["## Provenance\n", provenance_section(metrics)]

    splits = _read_csv(run_dir / "split_summary.csv", index_col="fold")
    if splits is not None:
        sections += ["## Folds\n", markdown_table(splits)]
    sections += [
        "## Metrics at the validation threshold\n",
        metrics_section(metrics),
    ]
    if "capacity" in metrics:
        sections += [
            "## Alert-capacity policy\n",
            capacity_section(metrics["capacity"]),
        ]
    if "prior_shift" in metrics:
        sections += [
            "## Test fraud rate estimated without labels\n",
            prior_shift_section(metrics["prior_shift"]),
        ]
    if "audit" in metrics:
        sections += [
            "## Recall estimated from an audit of unflagged rows\n",
            audit_section(metrics["audit"]),
        ]
    if "event_level" in metrics:
        sections += [
            "## Detection per fraud event\n",
            event_section(metrics["event_level"]),
        ]
    if "new_accounts" in metrics:
        sections += [
            "## Accounts absent from the training fold\n",
            new_accounts_section(metrics["new_accounts"]),
        ]
    if "account_ranking" in metrics:
        sections += [
            "## Ranking of receiving accounts\n",
            account_ranking_section(metrics["account_ranking"]),
        ]
    if "cost_curve" in metrics:
        sections += [
            "## Cost curves\n",
            cost_curve_section(metrics["cost_curve"]),
        ]
    adaptation = _read_csv(run_dir / "threshold_adaptation.csv", index_col="policy")
    if adaptation is not None:
        sections += [
            "## Threshold adapted to the estimated fraud rate\n",
            threshold_adaptation_section(adaptation),
        ]
    intervals = _read_csv(run_dir / "test_intervals.csv", index_col="metric")
    if intervals is not None:
        sections += [
            "## Block bootstrap intervals of the test metrics\n",
            markdown_table(intervals),
        ]
    choice = _read_csv(run_dir / "threshold_uncertainty.csv", index_col="quantity")
    if choice is not None:
        sections += [
            "## Uncertainty of the threshold choice\n",
            threshold_uncertainty_section(choice),
        ]
    segments = _read_csv(run_dir / "test_segments.csv", index_col="dimension")
    if segments is not None:
        sections += ["## Test metrics by segment\n", markdown_table(segments)]
    drift = _read_csv(run_dir / "validation_test_drift.csv", index_col="variable")
    if drift is not None:
        sections += ["## Validation-to-test drift\n", drift_section(drift)]
    figures = figures_section(run_dir / "figures", link_base or run_dir)
    if figures is not None:
        sections += ["## Figures\n", figures]

    optional = (
        ("Rolling-origin backtest", backtest_dir, backtest_section),
        ("Label delay", label_delay_dir, label_delay_section),
        ("Retraining policies", retraining_dir, retraining_section),
        ("Robustness to evasion", evasion_dir, evasion_section),
    )
    for title, directory, render in optional:
        if directory is None:
            continue
        body = render(directory)
        if body is None:
            logger.warning("No %s output in %s; section skipped", title, directory)
            continue
        sections += [f"## {title}\n", body]
    return "\n".join(sections).rstrip("\n") + "\n"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``report`` command."""
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Output directory of a training run (holds metrics.json).",
    )
    parser.add_argument(
        "--backtest",
        type=Path,
        default=None,
        help="Output directory of `fraud-detection backtest`.",
    )
    parser.add_argument(
        "--label-delay",
        type=Path,
        default=None,
        help="Output directory of `fraud-detection label-delay`.",
    )
    parser.add_argument(
        "--retraining",
        type=Path,
        default=None,
        help="Output directory of `fraud-detection retraining`.",
    )
    parser.add_argument(
        "--evasion",
        type=Path,
        default=None,
        help="Output directory of `fraud-detection evasion` and"
        " `fraud-detection evasion-augmentation`.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Report file (default: <run>/report.md).",
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``report`` command from parsed arguments."""
    output = args.output or args.run / "report.md"
    report = build_report(
        args.run,
        args.backtest,
        args.label_delay,
        output.parent,
        retraining_dir=args.retraining,
        evasion_dir=args.evasion,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report)
    logger.info("Report written to %s", output)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m fraud_detection.report``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(parser)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return run_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

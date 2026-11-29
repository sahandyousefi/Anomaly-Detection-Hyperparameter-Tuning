"""Offline batch scoring of a transaction log with a model artifact.

The command scores every transaction of a CSV in PaySim layout with a saved
artifact and writes one row per transaction with its score, alert decision,
and, optionally, reason codes for the flagged rows. When the file carries the
``isFraud`` label, the run also evaluates the artifact at its stored
threshold: ranking metrics, confusion counts, and misclassification cost
under the costs of the configuration file.

Point-in-time account features are rebuilt from the rows in the file, so a
scoring window should be passed together with the earlier transactions of
its accounts. ``--start-step`` and ``--end-step`` restrict the output and the
evaluation to a window while the full file still serves as history, which is
how a test period is scored offline without truncating account histories.

Written to the output directory: ``scores.csv``, ``summary.json``, and, for
labelled input, ``metrics.json``.

Usage::

    fraud-detection score --artifact artifacts/model/artifact \\
        --input data/raw/PS_20174392719_1491204439457_log.csv \\
        --start-step 600 --max-reasons 3
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.config import EvaluationConfig, load_config
from fraud_detection.evaluation.metrics import cost_report, ranking_report
from fraud_detection.models.gbm import BoostedModel
from fraud_detection.serving.artifact import ModelArtifact, load_artifact
from fraud_detection.train import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

LABEL_COLUMN = "isFraud"
SCORE_COLUMN = "score"
FLAG_COLUMN = "flagged"
PASSTHROUGH_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
)

SCORES_FILE = "scores.csv"
METRICS_FILE = "metrics.json"
SUMMARY_FILE = "summary.json"


def window_mask(
    steps: pd.Series, start_step: int | None = None, end_step: int | None = None
) -> np.ndarray:
    """Rows whose time index lies in the closed interval ``[start, end]``."""
    if start_step is not None and end_step is not None and start_step > end_step:
        raise ValueError("start_step must not exceed end_step.")
    mask = np.ones(len(steps), dtype=bool)
    if start_step is not None:
        mask &= steps.to_numpy() >= start_step
    if end_step is not None:
        mask &= steps.to_numpy() <= end_step
    return mask


def alert_reasons(
    artifact: ModelArtifact, features: pd.DataFrame, max_reasons: int
) -> pd.DataFrame | None:
    """Reason-code columns for the given rows, or ``None`` if unavailable.

    Reasons need exact TreeSHAP values, so only boosted models get them.
    """
    if max_reasons <= 0 or not isinstance(artifact.model, BoostedModel):
        return None
    from fraud_detection.explain.reason_codes import reason_table
    from fraud_detection.explain.shap_analysis import tree_shap

    if features.empty:
        return pd.DataFrame(index=features.index)
    return reason_table(tree_shap(artifact.model, features), max_reasons)


def score_log(
    artifact: ModelArtifact,
    transactions: pd.DataFrame,
    start_step: int | None = None,
    end_step: int | None = None,
    max_reasons: int = 0,
) -> pd.DataFrame:
    """Score a transaction log and return one result row per transaction.

    Parameters
    ----------
    artifact
        Loaded model artifact.
    transactions
        Raw transactions in PaySim layout, in chronological order.
    start_step, end_step
        Optional closed window on the time column. Rows outside it are used
        as account history only and are not returned.
    max_reasons
        Reason codes per flagged transaction; 0 disables explanations.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``transactions``, with the identifying raw columns,
        ``score``, ``flagged``, the label when present, and the
        ``reason_<i>`` columns when reasons are requested.
    """
    time_column = artifact.schema.time_column
    features = artifact.build_features(transactions)
    mask = window_mask(transactions[time_column], start_step, end_step)
    features = features.loc[mask]
    scores = artifact.model.predict_scores(features)
    flagged = artifact.decide(scores).astype(bool)

    keep = [c for c in (time_column, *PASSTHROUGH_COLUMNS) if c in transactions]
    if LABEL_COLUMN in transactions:
        keep.append(LABEL_COLUMN)
    result = transactions.loc[mask, list(dict.fromkeys(keep))].copy()
    result[SCORE_COLUMN] = scores
    result[FLAG_COLUMN] = flagged

    reasons = alert_reasons(artifact, features.loc[flagged], max_reasons)
    if reasons is not None:
        result = result.join(reasons)
    return result


def offline_metrics(
    scored: pd.DataFrame, evaluation: EvaluationConfig
) -> dict[str, float]:
    """Ranking and decision metrics of a labelled batch at the stored threshold.

    Parameters
    ----------
    scored
        Output of :func:`score_log` with the label column.
    evaluation
        Source of the false-positive and false-negative costs.

    Returns
    -------
    dict
        Entries of :func:`ranking_report` and ``decision_``-prefixed entries
        of :func:`cost_report`. Ranking metrics are omitted when the batch
        holds a single class, since they are undefined there.
    """
    y = scored[LABEL_COLUMN].to_numpy()
    metrics: dict[str, float] = {}
    if 0 < y.sum() < len(y):
        metrics.update(ranking_report(y, scored[SCORE_COLUMN].to_numpy()))
    decisions = cost_report(y, scored[FLAG_COLUMN].to_numpy(), evaluation)
    metrics.update({f"decision_{k}": v for k, v in decisions.items()})
    return metrics


def batch_summary(artifact: ModelArtifact, scored: pd.DataFrame) -> dict[str, Any]:
    """Volume and alert-rate figures of one batch run."""
    n = len(scored)
    alerts = int(scored[FLAG_COLUMN].sum())
    time_column = artifact.schema.time_column
    return {
        "model": str(artifact.metadata.get("model", "unknown")),
        "schema_version": artifact.schema.version,
        "threshold": None if math.isinf(artifact.threshold) else artifact.threshold,
        "transactions": n,
        "alerts": alerts,
        "alert_rate": alerts / n if n else None,
        "first_step": int(scored[time_column].min()) if n else None,
        "last_step": int(scored[time_column].max()) if n else None,
        "labelled": LABEL_COLUMN in scored,
    }


def _json_ready(values: dict[str, Any]) -> dict[str, Any]:
    # JSON has no NaN; undefined metrics are written as null
    return {
        k: None if isinstance(v, float) and not math.isfinite(v) else v
        for k, v in values.items()
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``score`` command."""
    parser.add_argument(
        "--artifact", type=Path, required=True, help="Model artifact directory."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Raw transactions to score (CSV in PaySim layout).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/scoring"), help="Output directory."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Configuration holding the evaluation costs (default: %(default)s).",
    )
    parser.add_argument("--start-step", type=int, default=None)
    parser.add_argument("--end-step", type=int, default=None)
    parser.add_argument(
        "--max-reasons",
        type=int,
        default=0,
        help="Reason codes per flagged transaction (boosted models only).",
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``score`` command."""
    artifact = load_artifact(args.artifact)
    transactions = pd.read_csv(args.input)
    scored = score_log(
        artifact, transactions, args.start_step, args.end_step, args.max_reasons
    )
    args.output.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output / SCORES_FILE, index=False)
    summary = batch_summary(artifact, scored)
    (args.output / SUMMARY_FILE).write_text(
        json.dumps(_json_ready(summary), indent=2) + "\n"
    )
    logger.info(
        "Scored %d transactions, %d alerts", summary["transactions"], summary["alerts"]
    )
    if summary["labelled"] and len(scored):
        evaluation = load_config(args.config).evaluation
        metrics = offline_metrics(scored, evaluation)
        (args.output / METRICS_FILE).write_text(
            json.dumps(_json_ready(metrics), indent=2) + "\n"
        )
        logger.info(
            "PR-AUC %s, decision cost %.1f",
            f"{metrics['pr_auc']:.4f}" if "pr_auc" in metrics else "n/a",
            metrics["decision_cost"],
        )
    return 0


__all__ = [
    "alert_reasons",
    "batch_summary",
    "offline_metrics",
    "score_log",
    "window_mask",
]

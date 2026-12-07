"""Selective-labels feedback-loop experiment driven by a configuration file.

Runs :func:`~fraud_detection.evaluation.selective_labels.compare_selective_labels`
for the configured model on the configured chronological split: an incumbent
fitted on the first part of the training fold decides which rows of the rest
are reviewed, a stratified audit labels a sample of the unflagged rows, and
the model is refitted under each labelling treatment. Written to the output
directory: ``feedback_loop.csv`` and ``feedback_loop.md`` with the test
PR-AUC, recall, precision, and cost of each treatment,
``feedback_loop_differences.csv`` and ``.md`` with paired block bootstrap
intervals of each treatment's difference from the fully labelled refit (when
``evaluation.bootstrap_resamples`` is positive), and ``feedback_loop_run.json``
with the data source, seed, and the sizes of the labelling period.

Usage::

    fraud-detection feedback-loop --config configs/default.yaml
    fraud-detection feedback-loop --labelling-share 0.3 --synthetic-rows 50000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.split import time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.selective_labels import (
    SelectiveLabelsResult,
    compare_selective_labels,
    paired_differences,
)
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeedbackLoopOutput:
    """Per-treatment table and paired differences of one experiment.

    Attributes
    ----------
    result
        Labelling period, test table, and test scores of every refit.
    differences
        Paired differences from the fully labelled refit, or ``None`` when
        bootstrapping is disabled.
    """

    result: SelectiveLabelsResult
    differences: pd.DataFrame | None


def feedback_loop_from_config(
    df: pd.DataFrame, config: Config, labelling_share: float = 0.4
) -> FeedbackLoopOutput:
    """Build features, split, and compare the labelling treatments.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    labelling_share
        Approximate share of the training rows in the labelling period.

    Returns
    -------
    FeedbackLoopOutput
        Test table of every treatment and the paired differences.
    """
    seed_everything(config.seed)
    time_column = config.data.time_column
    table = build_features(df, config.features, time_column)
    split = time_split(table, config.split, time_column)
    result = compare_selective_labels(
        split,
        feature_columns(config.features),
        config.data.target,
        config.evaluation,
        model_name=config.model.name,
        params=config.model.params,
        labelling_share=labelling_share,
        time_column=time_column,
        seed=config.seed,
    )
    differences = None
    if config.evaluation.bootstrap_resamples > 0:
        differences = paired_differences(
            result,
            split.test[config.data.target],
            split.test[time_column],
            config.evaluation,
            seed=config.seed,
        )
    return FeedbackLoopOutput(result, differences)


def _json_value(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def save_feedback_loop(
    output: FeedbackLoopOutput,
    config: Config,
    output_dir: Path,
    labelling_share: float,
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the treatment table, the differences, and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": output_dir / "feedback_loop.csv",
        "markdown": output_dir / "feedback_loop.md",
        "run": output_dir / "feedback_loop_run.json",
    }
    output.result.table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(output.result.table))
    if output.differences is not None:
        paths["differences"] = output_dir / "feedback_loop_differences.csv"
        paths["differences_markdown"] = output_dir / "feedback_loop_differences.md"
        output.differences.to_csv(paths["differences"])
        paths["differences_markdown"].write_text(markdown_table(output.differences))
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "labelling_share": labelling_share,
        "threshold_strategy": config.evaluation.threshold_strategy,
        "bootstrap_resamples": config.evaluation.bootstrap_resamples,
        "labelling_period": {
            k: _json_value(v) for k, v in output.result.labelling.summary.items()
        },
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``feedback-loop`` command."""
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="YAML configuration file (default: %(default)s).",
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=None,
        help="YAML model section, such as best_params.yaml, replacing the config's.",
    )
    parser.add_argument(
        "--labelling-share",
        type=float,
        default=0.4,
        help="Share of the training rows in the labelling period"
        " (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <paths.artifacts>/feedback_loop).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        metavar="N",
        help="Run on N synthetic rows instead of the PaySim file.",
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``feedback-loop`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    output = feedback_loop_from_config(df, config, args.labelling_share)
    target = args.output or config.paths.artifacts / "feedback_loop"
    paths = save_feedback_loop(
        output, config, target, args.labelling_share, args.synthetic_rows is not None
    )
    pr_auc = output.result.table["pr_auc"]
    logger.info(
        "Test PR-AUC: reviewed only %.4g, audit-weighted %.4g, full labels %.4g;"
        " table in %s",
        pr_auc["reviewed_only"],
        pr_auc["reviewed_plus_audit"],
        pr_auc["full_labels"],
        paths["markdown"],
    )
    return 0

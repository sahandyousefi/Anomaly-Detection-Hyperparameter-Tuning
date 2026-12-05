"""Label-delay experiment driven by a configuration file.

Runs :func:`~fraud_detection.evaluation.label_delay.label_delay_experiment`
for the configured model on the configured chronological split. Written to
the output directory: ``label_delay.csv``, the same table as
``label_delay.md``, and ``label_delay_run.json`` with the data source,
treatment, and seed.

Usage::

    fraud-detection label-delay --config configs/default.yaml
    fraud-detection label-delay --delays 0 24 72 168 --treatment as_legitimate
    fraud-detection label-delay --delays 0 48 --treatment pu_weighted
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import get_args

import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.split import time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.label_delay import (
    DelayTreatment,
    label_delay_experiment,
)
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

DEFAULT_DELAYS: tuple[int, ...] = (0, 24, 48, 96)


def label_delay_from_config(
    df: pd.DataFrame,
    config: Config,
    delays: Sequence[int] = DEFAULT_DELAYS,
    treatment: DelayTreatment = "drop",
) -> pd.DataFrame:
    """Build features, split, and run the label-delay experiment.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    delays
        Label delays in steps.
    treatment
        Handling of the unlabelled training rows.

    Returns
    -------
    pandas.DataFrame
        One row per delay.
    """
    seed_everything(config.seed)
    time_column = config.data.time_column
    table = build_features(df, config.features, time_column)
    return label_delay_experiment(
        time_split(table, config.split, time_column),
        feature_columns(config.features),
        config.data.target,
        config.model.name,
        config.model.params,
        config.evaluation,
        config.resampling,
        delays=delays,
        treatment=treatment,
        time_column=time_column,
        seed=config.seed,
    )


def save_label_delay(
    table: pd.DataFrame, config: Config, output_dir: Path, synthetic: bool = False
) -> dict[str, Path]:
    """Write the experiment table as CSV and Markdown, plus run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": output_dir / "label_delay.csv",
        "markdown": output_dir / "label_delay.md",
        "run": output_dir / "label_delay_run.json",
    }
    table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(table))
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "resampling": config.resampling.method,
        "treatment": str(table["treatment"].iloc[0]),
        "delays": [int(d) for d in table.index],
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``label-delay`` command."""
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
        "--delays",
        type=int,
        nargs="+",
        default=list(DEFAULT_DELAYS),
        metavar="STEPS",
        help="Label delays in hourly steps (default: %(default)s).",
    )
    parser.add_argument(
        "--treatment",
        choices=get_args(DelayTreatment),
        default="drop",
        help="Drop the unlabelled rows, keep them as legitimate, or reweight them"
        " by a positive-unlabelled correction (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <paths.artifacts>/label_delay).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        metavar="N",
        help="Run on N synthetic rows instead of the PaySim file.",
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``label-delay`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    table = label_delay_from_config(df, config, args.delays, args.treatment)
    output = args.output or config.paths.artifacts / "label_delay"
    paths = save_label_delay(table, config, output, args.synthetic_rows is not None)
    worst = table["delta_pr_auc"].idxmin()
    logger.info(
        "Largest PR-AUC change %.4f at a delay of %d steps; table in %s",
        table.loc[worst, "delta_pr_auc"],
        worst,
        paths["markdown"],
    )
    return 0

"""Rolling-origin backtest driven by a configuration file.

The configured model is refitted at each forecast origin with the protocol
of :mod:`fraud_detection.evaluation.backtest`. Written to the output
directory: ``backtest.csv`` with one row per window, ``backtest_summary.csv``
with the spread of each metric over windows, both tables as
``backtest.md``, and ``backtest_run.json`` with the window layout and data
source.

Usage::

    fraud-detection backtest --config configs/default.yaml
    fraud-detection backtest --windows 6 --test-steps 24 --validation-steps 48
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.backtest import (
    BacktestSettings,
    run_backtest,
    summarize_backtest,
)
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)


def backtest_from_config(
    df: pd.DataFrame, config: Config, settings: BacktestSettings
) -> pd.DataFrame:
    """Build features and run the backtest for the configured model.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    settings
        Window layout.

    Returns
    -------
    pandas.DataFrame
        Output of :func:`~fraud_detection.evaluation.backtest.run_backtest`.
    """
    seed_everything(config.seed)
    table = build_features(df, config.features, config.data.time_column)
    return run_backtest(
        table,
        feature_columns(config.features),
        config.data.target,
        config.model.name,
        config.model.params,
        config.evaluation,
        config.resampling,
        settings,
        time_column=config.data.time_column,
        seed=config.seed,
    )


def save_backtest(
    results: pd.DataFrame,
    config: Config,
    settings: BacktestSettings,
    output_dir: Path,
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the per-window table, its summary, and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": output_dir / "backtest.csv",
        "summary": output_dir / "backtest_summary.csv",
        "markdown": output_dir / "backtest.md",
        "run": output_dir / "backtest_run.json",
    }
    summary = summarize_backtest(results)
    results.to_csv(paths["csv"])
    summary.to_csv(paths["summary"], index_label="metric")
    paths["markdown"].write_text(
        "## Windows\n\n"
        + markdown_table(results)
        + "\n## Spread over evaluated windows\n\n"
        + markdown_table(summary.rename_axis("metric"))
    )
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "resampling": config.resampling.method,
        "threshold_strategy": config.evaluation.threshold_strategy,
        "windows": asdict(settings),
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``backtest`` command."""
    defaults = BacktestSettings()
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
        "--windows",
        type=int,
        default=defaults.n_windows,
        help="Number of test windows (default: %(default)s).",
    )
    parser.add_argument(
        "--validation-steps",
        type=int,
        default=defaults.validation_steps,
        help="Validation steps before each window (default: %(default)s).",
    )
    parser.add_argument(
        "--test-steps",
        type=int,
        default=defaults.test_steps,
        help="Steps per test window (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <paths.artifacts>/backtest).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        metavar="N",
        help="Backtest on N synthetic rows instead of the PaySim file.",
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``backtest`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    settings = BacktestSettings(
        n_windows=args.windows,
        validation_steps=args.validation_steps,
        test_steps=args.test_steps,
    )
    df = load_dataset(config, args.synthetic_rows)
    results = backtest_from_config(df, config, settings)
    output = args.output or config.paths.artifacts / "backtest"
    paths = save_backtest(
        results, config, settings, output, args.synthetic_rows is not None
    )
    evaluated = int((results["status"] == "evaluated").sum())
    logger.info(
        "Evaluated %d of %d windows; tables in %s",
        evaluated,
        len(results),
        paths["markdown"],
    )
    return 0

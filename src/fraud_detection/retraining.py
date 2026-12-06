"""Retraining-cadence simulation driven by a configuration file.

Runs :func:`~fraud_detection.evaluation.retraining.simulate_retraining` for
the configured model. Written to the output directory: ``retraining.csv``
with one row per policy and window, ``retraining_summary.csv`` with the
pooled results of each policy, both tables as ``retraining.md``, and
``retraining_run.json`` with the settings and data source.

Usage::

    fraud-detection retraining --config configs/default.yaml
    fraud-detection retraining --cadences 0 24 48 --horizon-steps 96
    fraud-detection retraining --cadences 0 24 --label-delay 48
    fraud-detection retraining --cadences 0 24 -1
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
from fraud_detection.evaluation.retraining import (
    DRIFT,
    STATIC,
    RetrainingSettings,
    simulate_retraining,
    summarize_retraining,
)
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)


def retraining_from_config(
    df: pd.DataFrame, config: Config, settings: RetrainingSettings
) -> pd.DataFrame:
    """Build features and simulate every retraining policy.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    settings
        Horizon, windows, and cadences.

    Returns
    -------
    pandas.DataFrame
        Output of
        :func:`~fraud_detection.evaluation.retraining.simulate_retraining`.
    """
    seed_everything(config.seed)
    table = build_features(df, config.features, config.data.time_column)
    return simulate_retraining(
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


def save_retraining(
    results: pd.DataFrame,
    config: Config,
    settings: RetrainingSettings,
    output_dir: Path,
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the per-window table, the policy summary, and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": output_dir / "retraining.csv",
        "summary": output_dir / "retraining_summary.csv",
        "markdown": output_dir / "retraining.md",
        "run": output_dir / "retraining_run.json",
    }
    summary = summarize_retraining(results)
    results.to_csv(paths["csv"], index=False)
    summary.to_csv(paths["summary"])
    paths["markdown"].write_text(
        "## Policies over the horizon\n\n"
        f"Cadence {STATIC} is the static model; cadence {DRIFT} refits after a "
        "Page-Hinkley alarm on the per-step mean score.\n\n"
        + markdown_table(summary)
        + "\n## Windows\n\n"
        + markdown_table(results.set_index(["cadence", "window_start"]))
    )
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "resampling": config.resampling.method,
        "threshold_strategy": config.evaluation.threshold_strategy,
        "settings": asdict(settings),
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``retraining`` command."""
    defaults = RetrainingSettings()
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
        "--cadences",
        type=int,
        nargs="+",
        default=list(defaults.cadences),
        metavar="STEPS",
        help=f"Refit intervals in steps, {STATIC} for a static model and {DRIFT}"
        " for refits triggered by score drift (default: %(default)s).",
    )
    parser.add_argument(
        "--horizon-steps",
        type=int,
        default=defaults.horizon_steps,
        help="Evaluation horizon at the end of the log (default: %(default)s).",
    )
    parser.add_argument(
        "--window-steps",
        type=int,
        default=defaults.window_steps,
        help="Steps per evaluation window (default: %(default)s).",
    )
    parser.add_argument(
        "--validation-steps",
        type=int,
        default=defaults.validation_steps,
        help="Validation steps before each refit (default: %(default)s).",
    )
    parser.add_argument(
        "--label-delay",
        type=int,
        default=defaults.label_delay_steps,
        metavar="STEPS",
        help="Steps before each refit whose labels have not matured"
        " (default: %(default)s).",
    )
    parser.add_argument(
        "--ph-delta",
        type=float,
        default=None,
        help="Page-Hinkley allowance of the drift-triggered policy"
        " (default: monitoring.ph_delta of the config).",
    )
    parser.add_argument(
        "--ph-threshold",
        type=float,
        default=None,
        help="Page-Hinkley alarm threshold of the drift-triggered policy"
        " (default: monitoring.ph_threshold of the config).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <paths.artifacts>/retraining).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        metavar="N",
        help="Simulate on N synthetic rows instead of the PaySim file.",
    )


def _override(value: float | None, configured: float) -> float:
    return configured if value is None else value


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``retraining`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    settings = RetrainingSettings(
        horizon_steps=args.horizon_steps,
        window_steps=args.window_steps,
        validation_steps=args.validation_steps,
        cadences=tuple(dict.fromkeys(args.cadences)),
        label_delay_steps=args.label_delay,
        drift_delta=_override(args.ph_delta, config.monitoring.ph_delta),
        drift_threshold=_override(args.ph_threshold, config.monitoring.ph_threshold),
    )
    df = load_dataset(config, args.synthetic_rows)
    results = retraining_from_config(df, config, settings)
    output = args.output or config.paths.artifacts / "retraining"
    paths = save_retraining(
        results, config, settings, output, args.synthetic_rows is not None
    )
    summary = summarize_retraining(results)
    best = summary["total_cost"].idxmin()
    logger.info(
        "Lowest total cost %.1f with cadence %d; tables in %s",
        summary.loc[best, "total_cost"],
        best,
        paths["markdown"],
    )
    return 0

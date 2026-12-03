"""Cost-weighted training experiment driven by a configuration file.

Runs :func:`~fraud_detection.evaluation.cost_sensitive.compare_cost_handling`
for the configured model on the configured chronological split. Written to
the output directory: ``cost_weighting.csv``, the same table as
``cost_weighting.md``, and ``cost_weighting_run.json`` with the data source,
seed, review cost, and the paired bootstrap interval of the test cost
difference.

Usage::

    fraud-detection cost-weighting --config configs/default.yaml
    fraud-detection cost-weighting --clip-quantile 0.95 --synthetic-rows 50000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.split import time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.cost_sensitive import (
    CostHandlingComparison,
    compare_cost_handling,
)
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)


def cost_weighting_from_config(
    df: pd.DataFrame, config: Config, clip_quantile: float = 0.99
) -> CostHandlingComparison:
    """Build features, split, and compare the two ways of handling cost.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    clip_quantile
        Cap on the fraud weights of the weighted arm.

    Returns
    -------
    CostHandlingComparison
        Test table of both arms and the paired cost difference.
    """
    seed_everything(config.seed)
    time_column = config.data.time_column
    table = build_features(df, config.features, time_column)
    return compare_cost_handling(
        time_split(table, config.split, time_column),
        feature_columns(config.features),
        config.data.target,
        config.evaluation,
        config.resampling,
        model_name=config.model.name,
        params=config.model.params,
        clip_quantile=clip_quantile,
        time_column=time_column,
        seed=config.seed,
    )


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def save_cost_weighting(
    result: CostHandlingComparison,
    config: Config,
    output_dir: Path,
    clip_quantile: float,
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the comparison table as CSV and Markdown, plus run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": output_dir / "cost_weighting.csv",
        "markdown": output_dir / "cost_weighting.md",
        "run": output_dir / "cost_weighting_run.json",
    }
    result.table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(result.table))
    difference: dict[str, Any] | None = None
    if result.cost_difference is not None:
        difference = {
            k: _finite(v) if isinstance(v, float) else v
            for k, v in asdict(result.cost_difference).items()
        }
        difference["share_not_negative"] = result.share_not_negative
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "resampling_threshold_only": config.resampling.method,
        "review_cost": config.evaluation.review_cost,
        "clip_quantile": clip_quantile,
        "cost_difference_weighted_minus_threshold": difference,
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``cost-weighting`` command."""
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
        "--clip-quantile",
        type=float,
        default=0.99,
        help="Quantile of the fraud amounts at which weights are capped"
        " (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <paths.artifacts>/cost_weighting).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        metavar="N",
        help="Run on N synthetic rows instead of the PaySim file.",
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``cost-weighting`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    result = cost_weighting_from_config(df, config, args.clip_quantile)
    output = args.output or config.paths.artifacts / "cost_weighting"
    paths = save_cost_weighting(
        result, config, output, args.clip_quantile, args.synthetic_rows is not None
    )
    costs = result.table["amount_cost"]
    logger.info(
        "Test amount cost: threshold only %.4g, amount weighted %.4g; table in %s",
        costs["threshold_only"],
        costs["amount_weighted"],
        paths["markdown"],
    )
    return 0

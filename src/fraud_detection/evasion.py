"""Evasion stress tests driven by a configuration file.

Fits the configured model on the unedited training fold, chooses the
threshold on the unedited validation fold, then edits the fraudulent rows of
the test fold with one evasion strategy
(:mod:`fraud_detection.evaluation.evasion`), rebuilds the point-in-time
features, and scores the edited test fold at the fixed threshold. Written to
the output directory: ``evasion_<strategy>.csv`` and ``.md`` with one row per
setting, and ``evasion_run.json`` with the data source, seed, threshold, and
strategy settings.

Usage::

    fraud-detection evasion --strategy amount-splitting --parts 1 2 4 8
    fraud-detection evasion --parts 1 2 4 --cap 200000 --synthetic-rows 50000
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.resample import prepare_modeling_folds
from fraud_detection.data.split import time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.evasion import (
    PerturbedLog,
    evaluate_perturbations,
    fraud_events,
    fraud_transfers_in,
    split_transfers,
)
from fraud_detection.evaluation.thresholds import select_threshold
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.models.base import fit_model
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

STRATEGIES: dict[str, str] = {"amount-splitting": "parts"}
DEFAULT_PARTS: tuple[int, ...] = (1, 2, 4, 8)


@dataclass(frozen=True)
class EvasionOutput:
    """Per-setting results of one stress test.

    Attributes
    ----------
    strategy
        Name of the evasion strategy.
    table
        One row per setting, indexed by the strategy parameter.
    threshold
        Threshold chosen on the unedited validation fold.
    edited_rows
        Number of test rows the strategy edits.
    """

    strategy: str
    table: pd.DataFrame
    threshold: float
    edited_rows: int


def evasion_from_config(
    df: pd.DataFrame,
    config: Config,
    parts: tuple[int, ...] = DEFAULT_PARTS,
    cap: float | None = None,
) -> EvasionOutput:
    """Fit the detector and score the test fold under amount splitting.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    parts
        Minimum number of parts per fraudulent test transfer, one setting
        each. A value of 1 without a cap leaves the log unchanged.
    cap
        Largest amount of a part, or ``None``.

    Returns
    -------
    EvasionOutput
        Results indexed by ``parts``.
    """
    seed_everything(config.seed)
    time_column = config.data.time_column
    target = config.data.target
    features = feature_columns(config.features)
    table = build_features(df, config.features, time_column)
    split = time_split(table, config.split, time_column)
    folds = prepare_modeling_folds(
        split, features, target, config.resampling, config.seed
    )
    model = fit_model(
        config.model.name,
        folds.train,
        folds.X_validation,
        folds.y_validation,
        config.model.params,
        seed=config.seed,
    )
    choice = select_threshold(
        folds.y_validation,
        model.predict_scores(folds.X_validation),
        config.evaluation,
        split.validation["amount"],
    )
    rows = fraud_transfers_in(df, split.boundaries, target, time_column)
    logs: dict[int, PerturbedLog] = {
        m: split_transfers(df, rows, m, cap) for m in parts
    }
    result = evaluate_perturbations(
        model,
        choice.threshold,
        logs,
        fraud_events(df, target, time_column),
        split.boundaries,
        lambda log: build_features(log, config.features, time_column),
        features,
        target,
        time_column,
    )
    result.index.name = STRATEGIES["amount-splitting"]
    return EvasionOutput("amount-splitting", result, choice.threshold, len(rows))


def save_evasion(
    output: EvasionOutput,
    config: Config,
    output_dir: Path,
    settings: dict[str, Any],
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the result table and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "evasion_" + output.strategy.replace("-", "_")
    paths = {
        "csv": output_dir / f"{stem}.csv",
        "markdown": output_dir / f"{stem}.md",
        "run": output_dir / "evasion_run.json",
    }
    output.table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(output.table))
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "strategy": output.strategy,
        "settings": settings,
        "threshold_strategy": config.evaluation.threshold_strategy,
        "threshold": output.threshold,
        "edited_test_rows": output.edited_rows,
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``evasion`` command."""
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
        "--strategy",
        choices=sorted(STRATEGIES),
        default="amount-splitting",
        help="Evasion strategy (default: %(default)s).",
    )
    parser.add_argument(
        "--parts",
        type=int,
        nargs="+",
        default=list(DEFAULT_PARTS),
        metavar="M",
        help="Minimum parts per fraudulent transfer (default: %(default)s).",
    )
    parser.add_argument(
        "--cap",
        type=float,
        default=None,
        help="Largest amount of a part; transfers are split further to respect it.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <paths.artifacts>/evasion).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        metavar="N",
        help="Run on N synthetic rows instead of the PaySim file.",
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``evasion`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    parts = tuple(args.parts)
    output = evasion_from_config(df, config, parts, args.cap)
    settings = {"parts": list(parts), "cap": args.cap}
    target = args.output or config.paths.artifacts / "evasion"
    paths = save_evasion(
        output, config, target, settings, args.synthetic_rows is not None
    )
    recall = output.table["event_recall"]
    logger.info(
        "Event recall at threshold %.4g: %s; table in %s",
        output.threshold,
        ", ".join(f"m={m}: {r:.3f}" for m, r in recall.items()),
        paths["markdown"],
    )
    return 0

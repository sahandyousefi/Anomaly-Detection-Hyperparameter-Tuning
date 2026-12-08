"""Evasion stress tests driven by a configuration file.

Fits the configured model on the unedited training fold, chooses the
threshold on the unedited validation fold, then edits the fraudulent rows of
the test fold with one evasion strategy
(:mod:`fraud_detection.evaluation.evasion`), rebuilds the point-in-time
features, and scores the edited test fold at the fixed threshold. Written to
the output directory: ``evasion_<strategy>.csv`` and ``.md`` with one row per
setting, and ``evasion_<strategy>_run.json`` with the data source, seed,
threshold, and strategy settings, so both strategies can share a directory.

Usage::

    fraud-detection evasion --strategy amount-splitting --parts 1 2 4 8
    fraud-detection evasion --parts 1 2 4 --cap 200000 --synthetic-rows 50000
    fraud-detection evasion --strategy delayed-cash-out --delays 0 1 6 24
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.resample import prepare_modeling_folds
from fraud_detection.data.split import TimeSplit, time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.evasion import (
    delay_cash_outs,
    evaluate_perturbations,
    fraud_events,
    fraud_transfers_in,
    paired_cash_outs,
    split_transfers,
)
from fraud_detection.evaluation.thresholds import select_threshold
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.models.base import FraudModel, fit_model
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

STRATEGIES: dict[str, str] = {
    "amount-splitting": "parts",
    "delayed-cash-out": "delay",
}
DEFAULT_VALUES: dict[str, tuple[int, ...]] = {
    "amount-splitting": (1, 2, 4, 8),
    "delayed-cash-out": (0, 1, 6, 24),
}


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
    truncated
        For ``delayed-cash-out``, the number of cash-outs per delay that were
        placed on the last step instead of their full delay; empty otherwise.
    """

    strategy: str
    table: pd.DataFrame
    threshold: float
    edited_rows: int
    truncated: dict[int, int] = field(default_factory=dict)


def _fit_reference(
    table: pd.DataFrame, config: Config, features: list[str]
) -> tuple[FraudModel, float, TimeSplit]:
    split = time_split(table, config.split, config.data.time_column)
    folds = prepare_modeling_folds(
        split, features, config.data.target, config.resampling, config.seed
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
    return model, choice.threshold, split


def evasion_from_config(
    df: pd.DataFrame,
    config: Config,
    strategy: str = "amount-splitting",
    values: tuple[int, ...] | None = None,
    cap: float | None = None,
) -> EvasionOutput:
    """Fit the detector and score the test fold under one evasion strategy.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    strategy
        Key of :data:`STRATEGIES`.
    values
        Settings of the strategy parameter, one row each: the minimum number
        of parts per fraudulent test transfer, or the cash-out delay in
        steps. Defaults to :data:`DEFAULT_VALUES`. One part without a cap,
        and a delay of 0, leave the log unchanged.
    cap
        Largest amount of a part for ``amount-splitting``, or ``None``.

    Returns
    -------
    EvasionOutput
        Results indexed by the strategy parameter.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown evasion strategy: {strategy!r}.")
    values = DEFAULT_VALUES[strategy] if values is None else values
    seed_everything(config.seed)
    time_column = config.data.time_column
    target = config.data.target
    features = feature_columns(config.features)
    table = build_features(df, config.features, time_column)
    model, threshold, split = _fit_reference(table, config, features)
    bounds = split.boundaries
    transfers = fraud_transfers_in(df, bounds, target, time_column)
    truncated: dict[int, int] = {}
    if strategy == "amount-splitting":
        edited = transfers
        logs = {m: split_transfers(df, transfers, m, cap) for m in values}
    else:
        edited = paired_cash_outs(df, transfers, target, time_column)
        steps = df.loc[edited, time_column]
        logs = {
            d: delay_cash_outs(df, edited, d, bounds.test_end, time_column)
            for d in values
        }
        truncated = {d: int((steps + d > bounds.test_end).sum()) for d in values}
    result = evaluate_perturbations(
        model,
        threshold,
        logs,
        fraud_events(df, target, time_column),
        bounds,
        lambda log: build_features(log, config.features, time_column),
        features,
        target,
        time_column,
    )
    result.index.name = STRATEGIES[strategy]
    return EvasionOutput(strategy, result, threshold, len(edited), truncated)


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
        "run": output_dir / f"{stem}_run.json",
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
    if output.truncated:
        run["truncated_delays"] = {str(k): v for k, v in output.truncated.items()}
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
        default=None,
        metavar="M",
        help="Minimum parts per fraudulent transfer, for amount-splitting"
        f" (default: {list(DEFAULT_VALUES['amount-splitting'])}).",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=None,
        metavar="D",
        help="Cash-out delays in steps, for delayed-cash-out"
        f" (default: {list(DEFAULT_VALUES['delayed-cash-out'])}).",
    )
    parser.add_argument(
        "--cap",
        type=float,
        default=None,
        help="Largest amount of a part for amount-splitting; transfers are split"
        " further to respect it.",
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
    given = args.parts if args.strategy == "amount-splitting" else args.delays
    values = DEFAULT_VALUES[args.strategy] if given is None else tuple(given)
    output = evasion_from_config(df, config, args.strategy, values, args.cap)
    settings: dict[str, Any] = {STRATEGIES[args.strategy]: list(values)}
    if args.strategy == "amount-splitting":
        settings["cap"] = args.cap
    target = args.output or config.paths.artifacts / "evasion"
    paths = save_evasion(
        output, config, target, settings, args.synthetic_rows is not None
    )
    name = STRATEGIES[args.strategy]
    recall = output.table["event_recall"]
    logger.info(
        "Event recall at threshold %.4g: %s; table in %s",
        output.threshold,
        ", ".join(f"{name}={v}: {r:.3f}" for v, r in recall.items()),
        paths["markdown"],
    )
    return 0

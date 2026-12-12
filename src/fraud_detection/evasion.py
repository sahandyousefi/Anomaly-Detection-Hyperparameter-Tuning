"""Evasion stress tests driven by a configuration file.

Fits the configured model on the unedited training fold, chooses the
threshold on the unedited validation fold, then edits the fraudulent rows of
the test fold with one evasion strategy
(:mod:`fraud_detection.evaluation.evasion`), rebuilds the point-in-time
features, and scores the edited test fold at the fixed threshold. Written to
the output directory: ``evasion_<strategy>.csv`` and ``.md`` with one row per
setting, and ``evasion_<strategy>_run.json`` with the data source, seed,
threshold, and strategy settings, so all strategies can share a directory.
The ``spread-and-delay`` strategy crosses the parts, steps, and cash-out
delays, with one row per :math:`(m, s, d)`.

The ``best-response`` strategy scores the same grid, with the unedited
setting :math:`(1, 1, 0)` always included, and picks for every test fraud
event the cheapest edit under which none of its rows is flagged
(:func:`fraud_detection.evaluation.evasion.best_response`). Its table adds the
number of events for which each edit is the cheapest, the per-event choice is
written to ``evasion_best_response_events.csv``, and the event recall under
the best response is stored in the run file.

With ``--window-steps``, the stress test is repeated once per window length
of the transfer aggregates (:mod:`fraud_detection.features.window`, 0 for
none), refitting the model and threshold each time, and the results are
written to ``evasion_<strategy>_window_ablation.csv``, ``.md``, and
``_run.json`` with a leading ``window_steps`` index level.

Usage::

    fraud-detection evasion --strategy amount-splitting --parts 1 2 4 8
    fraud-detection evasion --parts 1 2 4 --cap 200000 --synthetic-rows 50000
    fraud-detection evasion --strategy delayed-cash-out --delays 0 1 6 24
    fraud-detection evasion --strategy spread-splitting --parts 4 8 --steps 1 2 4
    fraud-detection evasion --strategy spread-splitting --window-steps 0 6 24
    fraud-detection evasion --strategy spread-and-delay --parts 4 8 --steps 1 4 \
        --delays 0 1 6
    fraud-detection evasion --strategy best-response --parts 2 4 8 --steps 1 4 \
        --delays 0 1 6
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.resample import prepare_modeling_folds, with_row_weights
from fraud_detection.data.split import StepBoundaries, TimeSplit, time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.evasion import (
    PerturbedLog,
    best_response,
    best_response_summary,
    delay_cash_outs,
    evaluate_with_detections,
    fraud_events,
    fraud_transfers_in,
    paired_cash_outs,
    split_transfers,
    spread_and_delay,
    spread_parts,
)
from fraud_detection.evaluation.thresholds import select_threshold
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.models.base import FraudModel, fit_model
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

STRATEGIES: dict[str, tuple[str, ...]] = {
    "amount-splitting": ("parts",),
    "delayed-cash-out": ("delay",),
    "spread-splitting": ("parts", "steps"),
    "spread-and-delay": ("parts", "steps", "delay"),
    "best-response": ("parts", "steps", "delay"),
}
_GRID_STRATEGIES = ("spread-and-delay", "best-response")
DEFAULT_VALUES: dict[str, tuple[int, ...]] = {
    "amount-splitting": (1, 2, 4, 8),
    "delayed-cash-out": (0, 1, 6, 24),
    "spread-splitting": (2, 4, 8),
    "spread-and-delay": (4, 8),
    "best-response": (2, 4, 8),
}
DEFAULT_SPREAD_STEPS: tuple[int, ...] = (1, 2, 4)
DEFAULT_COMBINED_DELAYS: tuple[int, ...] = (0, 1, 6)

Setting = int | tuple[int, ...]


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
        Number of edited events per setting that did not receive the full
        edit because the test fold ended: cash-outs placed on the last test
        step for ``delayed-cash-out``, transfers whose parts were compressed
        at the first test step for ``spread-splitting``, and the sum of both
        for ``spread-and-delay`` and ``best-response``. Empty for
        ``amount-splitting``.
    cheapest
        For ``best-response``, the cheapest evading edit of every test fraud
        event (``None`` when no edit in the budget evades); otherwise
        ``None``.
    """

    strategy: str
    table: pd.DataFrame
    threshold: float
    edited_rows: int
    truncated: dict[Setting, int] = field(default_factory=dict)
    cheapest: pd.Series | None = None


def fit_on_split(
    split: TimeSplit,
    config: Config,
    features: list[str],
    row_weights: pd.Series | None = None,
) -> tuple[FraudModel, float]:
    """Fit the configured model on the training fold and pick its threshold.

    Parameters
    ----------
    split
        Chronological folds of a feature table.
    config
        Experiment configuration (model, resampling, threshold strategy).
    features
        Model input columns.
    row_weights
        Optional training weight per index label of ``split.train``, applied
        to the rows kept by resampling on top of the class weight. SMOTE
        creates rows without a source label, so it cannot be combined with
        row weights.

    Returns
    -------
    tuple
        The fitted model and the threshold chosen on the validation fold.
    """
    folds = prepare_modeling_folds(
        split, features, config.data.target, config.resampling, config.seed
    )
    if row_weights is not None:
        if config.resampling.method == "smote":
            raise ValueError("Row weights cannot be combined with SMOTE.")
        weights = row_weights.reindex(folds.train.X.index)
        if weights.isna().any():
            raise ValueError("Provide a weight for every training row.")
        folds = replace(folds, train=with_row_weights(folds.train, weights))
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
    return model, choice.threshold


def _fit_reference(
    table: pd.DataFrame, config: Config, features: list[str]
) -> tuple[FraudModel, float, TimeSplit]:
    split = time_split(table, config.split, config.data.time_column)
    model, threshold = fit_on_split(split, config, features)
    return model, threshold, split


def _spread_truncations(
    df: pd.DataFrame,
    perturbed: PerturbedLog,
    transfers: pd.Index,
    n_steps: int,
    first_step: int,
    time_column: str,
) -> int:
    parts = perturbed.source.value_counts().reindex(transfers)
    spread = np.minimum(n_steps, parts.to_numpy())
    start = df.loc[transfers, time_column].to_numpy() - spread + 1
    return int((start < first_step).sum())


def _spread_logs(
    df: pd.DataFrame,
    transfers: pd.Index,
    parts: tuple[int, ...],
    steps: tuple[int, ...],
    cap: float | None,
    first_step: int,
    time_column: str,
) -> tuple[dict[Setting, PerturbedLog], dict[Setting, int]]:
    logs: dict[Setting, PerturbedLog] = {}
    truncated: dict[Setting, int] = {}
    for m in parts:
        split = split_transfers(df, transfers, m, cap)
        for s in steps:
            logs[(m, s)] = spread_parts(split, s, first_step, time_column)
            truncated[(m, s)] = _spread_truncations(
                df, split, transfers, s, first_step, time_column
            )
    return logs, truncated


def _combined_logs(
    df: pd.DataFrame,
    transfers: pd.Index,
    parts: tuple[int, ...],
    steps: tuple[int, ...],
    delays: tuple[int, ...],
    cap: float | None,
    bounds: StepBoundaries,
    config: Config,
) -> tuple[dict[Setting, PerturbedLog], dict[Setting, int]]:
    time_column = config.data.time_column
    cash_outs = paired_cash_outs(df, transfers, config.data.target, time_column)
    moved = df.loc[cash_outs, time_column]
    logs: dict[Setting, PerturbedLog] = {}
    truncated: dict[Setting, int] = {}
    for m in parts:
        split = split_transfers(df, transfers, m, cap)
        for s in steps:
            spread = _spread_truncations(
                df, split, transfers, s, bounds.test_start, time_column
            )
            for d in delays:
                logs[(m, s, d)] = spread_and_delay(
                    df,
                    transfers,
                    m,
                    s,
                    d,
                    cap,
                    bounds.test_start,
                    bounds.test_end,
                    config.data.target,
                    time_column,
                )
                late = int((moved + d > bounds.test_end).sum())
                truncated[(m, s, d)] = spread + late
    return logs, truncated


def response_budget(
    parts: tuple[int, ...], steps: tuple[int, ...], delays: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Sorted grid values of a best response, with the unedited setting added."""
    return (
        tuple(sorted({1, *parts})),
        tuple(sorted({1, *steps})),
        tuple(sorted({0, *delays})),
    )


def _with_cheapest_counts(table: pd.DataFrame, cheapest: pd.Series) -> pd.DataFrame:
    counts = best_response_summary(cheapest)["cheapest_edit"]
    return table.assign(
        cheapest_for=[counts.get(key, 0) for key in table.index.tolist()]
    )


def evasion_from_config(
    df: pd.DataFrame,
    config: Config,
    strategy: str = "amount-splitting",
    values: tuple[int, ...] | None = None,
    cap: float | None = None,
    steps: tuple[int, ...] | None = None,
    delays: tuple[int, ...] | None = None,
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
        Largest amount of a part for the splitting strategies, or ``None``.
    steps
        Numbers of consecutive steps the parts occupy, for
        ``spread-splitting`` and ``spread-and-delay``; crossed with
        ``values``. Defaults to :data:`DEFAULT_SPREAD_STEPS`.
    delays
        Cash-out delays of ``spread-and-delay`` and ``best-response``,
        crossed with ``values`` and ``steps``. Defaults to
        :data:`DEFAULT_COMBINED_DELAYS`.

    Returns
    -------
    EvasionOutput
        Results indexed by the strategy parameters.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown evasion strategy: {strategy!r}.")
    values = DEFAULT_VALUES[strategy] if values is None else values
    steps = DEFAULT_SPREAD_STEPS if steps is None else steps
    delays = DEFAULT_COMBINED_DELAYS if delays is None else delays
    if strategy == "best-response":
        values, steps, delays = response_budget(values, steps, delays)
    seed_everything(config.seed)
    time_column = config.data.time_column
    target = config.data.target
    features = feature_columns(config.features)
    table = build_features(df, config.features, time_column)
    model, threshold, split = _fit_reference(table, config, features)
    bounds = split.boundaries
    transfers = fraud_transfers_in(df, bounds, target, time_column)
    truncated: dict[Setting, int] = {}
    logs: dict[Setting, PerturbedLog]
    if strategy == "amount-splitting":
        edited = transfers
        logs = {m: split_transfers(df, transfers, m, cap) for m in values}
    elif strategy == "spread-splitting":
        edited = transfers
        logs, truncated = _spread_logs(
            df, transfers, values, steps, cap, bounds.test_start, time_column
        )
    elif strategy in _GRID_STRATEGIES:
        edited = transfers.append(paired_cash_outs(df, transfers, target, time_column))
        logs, truncated = _combined_logs(
            df, transfers, values, steps, delays, cap, bounds, config
        )
    else:
        edited = paired_cash_outs(df, transfers, target, time_column)
        moved = df.loc[edited, time_column]
        logs = {
            d: delay_cash_outs(df, edited, d, bounds.test_end, time_column)
            for d in values
        }
        truncated = {d: int((moved + d > bounds.test_end).sum()) for d in values}
    result, detected = evaluate_with_detections(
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
    names = STRATEGIES[strategy]
    if len(names) > 1:
        result.index = pd.MultiIndex.from_tuples(result.index, names=names)
    else:
        result.index.name = names[0]
    cheapest = None
    if strategy == "best-response":
        cheapest = best_response(detected)
        result = _with_cheapest_counts(result, cheapest)
    return EvasionOutput(strategy, result, threshold, len(edited), truncated, cheapest)


def window_ablation(
    df: pd.DataFrame,
    config: Config,
    strategy: str,
    windows: tuple[int, ...],
    values: tuple[int, ...] | None = None,
    cap: float | None = None,
    steps: tuple[int, ...] | None = None,
    delays: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Repeat one stress test with and without the windowed transfer features.

    Parameters
    ----------
    df, config, strategy, values, cap, steps, delays
        As for :func:`evasion_from_config`.
    windows
        Window lengths :math:`h` of the transfer aggregates, one refit each;
        0 disables the group.

    Returns
    -------
    pandas.DataFrame
        The tables of :func:`evasion_from_config` stacked under a leading
        ``window_steps`` level, with the validation threshold of each refit
        in a ``threshold`` column.
    """
    if not windows:
        raise ValueError("windows must not be empty.")
    tables = {}
    for h in windows:
        features = replace(config.features, window_steps=h)
        output = evasion_from_config(
            df,
            replace(config, features=features),
            strategy,
            values,
            cap,
            steps,
            delays,
        )
        tables[h] = output.table.assign(threshold=output.threshold)
    return pd.concat(tables, names=["window_steps"])


def save_window_ablation(
    table: pd.DataFrame,
    config: Config,
    strategy: str,
    output_dir: Path,
    settings: dict[str, Any],
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the ablation table and its run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "evasion_" + strategy.replace("-", "_") + "_window_ablation"
    paths = {
        "csv": output_dir / f"{stem}.csv",
        "markdown": output_dir / f"{stem}.md",
        "run": output_dir / f"{stem}_run.json",
    }
    table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(table))
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "strategy": strategy,
        "settings": settings,
        "threshold_strategy": config.evaluation.threshold_strategy,
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


_TRUNCATION_KEYS = {
    "delayed-cash-out": "truncated_delays",
    "spread-splitting": "truncated_spreads",
    "spread-and-delay": "truncated_edits",
    "best-response": "truncated_edits",
}


def _setting_label(key: Setting) -> str:
    return ",".join(map(str, key)) if isinstance(key, tuple) else str(key)


def _cheapest_table(cheapest: pd.Series) -> pd.DataFrame:
    edits = [edit if edit is not None else (pd.NA,) * 3 for edit in cheapest]
    table = pd.DataFrame(
        edits, index=cheapest.index, columns=list(STRATEGIES["best-response"])
    )
    return table.astype("Int64")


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
        key = _TRUNCATION_KEYS[output.strategy]
        run[key] = {_setting_label(k): v for k, v in output.truncated.items()}
    if output.cheapest is not None:
        paths["events"] = output_dir / f"{stem}_events.csv"
        _cheapest_table(output.cheapest).to_csv(paths["events"])
        summary = best_response_summary(output.cheapest)
        summary["cheapest_edit"] = {
            _setting_label(k): v for k, v in summary["cheapest_edit"].items()
        }
        run["best_response"] = summary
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
        help="Minimum parts per fraudulent transfer, for the splitting strategies"
        f" (default: {list(DEFAULT_VALUES['amount-splitting'])}, or"
        f" {list(DEFAULT_VALUES['spread-splitting'])} for spread-splitting and"
        f" {list(DEFAULT_VALUES['spread-and-delay'])} for spread-and-delay,"
        f" {list(DEFAULT_VALUES['best-response'])} for best-response). The"
        " best response always adds the unedited setting (1, 1, 0).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=None,
        metavar="S",
        help="Consecutive steps the parts occupy, for spread-splitting,"
        f" spread-and-delay and best-response (default: {list(DEFAULT_SPREAD_STEPS)}).",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=None,
        metavar="D",
        help="Cash-out delays in steps, for delayed-cash-out"
        f" (default: {list(DEFAULT_VALUES['delayed-cash-out'])}),"
        " spread-and-delay and best-response"
        f" (default: {list(DEFAULT_COMBINED_DELAYS)}).",
    )
    parser.add_argument(
        "--cap",
        type=float,
        default=None,
        help="Largest amount of a part for the splitting strategies; transfers"
        " are split further to respect it.",
    )
    parser.add_argument(
        "--window-steps",
        type=int,
        nargs="+",
        default=None,
        metavar="H",
        help="Repeat the test once per window length of the transfer aggregates"
        " (0 for none) and write the window ablation table instead.",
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


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    delayed = args.strategy == "delayed-cash-out"
    given = args.delays if delayed else args.parts
    values = DEFAULT_VALUES[args.strategy] if given is None else tuple(given)
    settings: dict[str, Any] = {STRATEGIES[args.strategy][0]: list(values)}
    if args.strategy in ("spread-splitting", *_GRID_STRATEGIES):
        steps = DEFAULT_SPREAD_STEPS if args.steps is None else tuple(args.steps)
        settings["steps"] = list(steps)
    if args.strategy in _GRID_STRATEGIES:
        delays = DEFAULT_COMBINED_DELAYS if args.delays is None else args.delays
        settings["delay"] = list(delays)
    if args.strategy == "best-response":
        grid = response_budget(values, tuple(settings["steps"]), tuple(delays))
        settings.update(zip(STRATEGIES[args.strategy], map(list, grid), strict=True))
    if not delayed:
        settings["cap"] = args.cap
    return settings


def _log_ablation(table: pd.DataFrame, markdown: Path) -> None:
    recall = table["event_recall"].groupby(level="window_steps").min()
    logger.info(
        "Lowest event recall per window length: %s; table in %s",
        ", ".join(f"h={h}: {r:.3f}" for h, r in recall.items()),
        markdown,
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``evasion`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    settings = _settings(args)
    names = STRATEGIES[args.strategy]
    values = tuple(settings[names[0]])
    steps = settings.get("steps")
    steps = None if steps is None else tuple(steps)
    delays = None
    if args.strategy in _GRID_STRATEGIES:
        delays = tuple(settings["delay"])
    target = args.output or config.paths.artifacts / "evasion"
    synthetic = args.synthetic_rows is not None
    if args.window_steps is not None:
        windows = tuple(args.window_steps)
        table = window_ablation(
            df, config, args.strategy, windows, values, args.cap, steps, delays
        )
        settings["window_steps"] = list(windows)
        paths = save_window_ablation(
            table, config, args.strategy, target, settings, synthetic
        )
        _log_ablation(table, paths["markdown"])
        return 0
    output = evasion_from_config(
        df, config, args.strategy, values, args.cap, steps, delays
    )
    paths = save_evasion(output, config, target, settings, synthetic)
    if output.cheapest is not None:
        summary = best_response_summary(output.cheapest)
        logger.info(
            "Event recall under the best response at threshold %.4g: %.3f"
            " (%d of %d events); table in %s",
            output.threshold,
            summary["event_recall"],
            summary["detected_events"],
            summary["events"],
            paths["markdown"],
        )
        return 0
    recall = output.table["event_recall"]
    logger.info(
        "Event recall at threshold %.4g: %s; table in %s",
        output.threshold,
        ", ".join(
            f"{'/'.join(names)}={_setting_label(v)}: {r:.3f}" for v, r in recall.items()
        ),
        paths["markdown"],
    )
    return 0

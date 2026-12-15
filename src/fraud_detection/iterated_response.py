"""Iterated best response driven by a configuration file.

Runs :func:`fraud_detection.evaluation.iterated_response.iterated_best_response`
with the configured model: the fraudster's best response on the training fold
and a refit with the evading edits added as copies, for :math:`R` rounds. The
detector of every round is then scored on the test fold under each edit of
the same budget, and every test fraud event takes its cheapest evading edit
against that detector, as in ``fraud-detection evasion --strategy
best-response``.

Written to the output directory (by default the evasion directory, so that
``fraud-detection report --evasion`` picks the table up):
``iterated_response.csv`` and ``.md`` with one row per round, and
``iterated_response_run.json`` with the data source, seed, budget, rounds,
thresholds, and the cheapest-edit counts of the test events per round. Each
round reports the test event recall without an edit and under the best
response, and the difference of the latter from round 0 with a paired block
bootstrap over the steps of the events
(:func:`fraud_detection.evaluation.uncertainty.paired_recall_difference`).
The number of alerts and the precision on the unedited test fold
(``clean_alerts``, ``clean_precision``) show what each round costs on
legitimate traffic.

Two controls address the extra positive weight of the copies:
``--weighted-copies`` gives each of the :math:`k` parts of a copied transfer
weight :math:`1 / k`, and ``--replace-copies`` drops the copies of earlier
rounds instead of accumulating them.

Usage::

    fraud-detection iterated-response --parts 2 4 8 --steps 1 4 --delays 0 1 6
    fraud-detection iterated-response --rounds 5 --blocks 4 --synthetic-rows 50000
    fraud-detection iterated-response --weighted-copies --replace-copies
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.split import TimeSplit, time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.evasion import (
    Edit,
    best_response,
    best_response_summary,
    evaluate_with_detections,
    fraud_events,
    fraud_transfers_in,
    spread_and_delay,
)
from fraud_detection.evaluation.iterated_response import (
    UNEDITED,
    ResponseRound,
    iterated_best_response,
)
from fraud_detection.evaluation.uncertainty import paired_recall_difference
from fraud_detection.evasion import (
    DEFAULT_COMBINED_DELAYS,
    DEFAULT_SPREAD_STEPS,
    DEFAULT_VALUES,
    fit_on_split,
    response_budget,
)
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.models.base import FraudModel
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

DEFAULT_ROUNDS = 3
DEFAULT_BLOCKS = 3
STEM = "iterated_response"


@dataclass(frozen=True)
class IteratedOutput:
    """Test results of every round of the iterated best response.

    Attributes
    ----------
    table
        One row per round, indexed by ``round``.
    budget
        Edits available to the fraudster, unedited setting first.
    thresholds
        Validation threshold of each round's detector.
    cheapest
        Cheapest evading edit of every test fraud event, one column per
        round, ``None`` when no edit evades.
    """

    table: pd.DataFrame
    budget: list[Edit]
    thresholds: dict[int, float]
    cheapest: pd.DataFrame


def edit_budget(
    parts: tuple[int, ...], steps: tuple[int, ...], delays: tuple[int, ...]
) -> list[Edit]:
    """All edits of the grid, unedited first, in the order of the best response."""
    grid = product(*response_budget(parts, steps, delays))
    edits = sorted(grid, key=lambda e: (e[0], e[2], e[1]))
    return [UNEDITED, *(e for e in edits if e != UNEDITED)]


def _difference(
    detected: pd.Series, reference: pd.Series, event_steps: pd.Series, config: Config
) -> dict[str, float]:
    estimate = float(detected.mean() - reference.mean())
    resamples = config.evaluation.bootstrap_resamples
    if resamples == 0 or len(reference) == 0:
        return {"recall_difference": estimate}
    diff = paired_recall_difference(
        detected.to_numpy(),
        reference.to_numpy(),
        event_steps.reindex(reference.index).to_numpy(),
        resamples,
        config.evaluation.confidence_level,
        config.seed,
    )
    return {
        "recall_difference": diff.interval.estimate,
        "lower": diff.interval.lower,
        "upper": diff.interval.upper,
        "share_not_positive": diff.share_not_positive,
    }


def _round_row(
    state: ResponseRound,
    scored: pd.DataFrame,
    detected: pd.DataFrame,
    cheapest: pd.Series,
) -> dict[str, float]:
    summary = best_response_summary(cheapest)
    clean = detected[UNEDITED]
    unedited = scored.loc[UNEDITED]
    return {
        "copies": state.copies,
        "threshold": state.threshold,
        "training_events_evading": int(state.cheapest.notna().sum()),
        "events": summary["events"],
        "clean_alerts": int(unedited["alerts"]),
        "clean_precision": float(unedited["precision"]),
        "clean_event_recall": float(clean.mean()) if len(clean) else math.nan,
        "best_response_recall": summary["event_recall"],
    }


def iterated_response_from_config(
    df: pd.DataFrame,
    config: Config,
    parts: tuple[int, ...] | None = None,
    steps: tuple[int, ...] | None = None,
    delays: tuple[int, ...] | None = None,
    rounds: int = DEFAULT_ROUNDS,
    n_blocks: int = DEFAULT_BLOCKS,
    cap: float | None = None,
    weighted_copies: bool = False,
    accumulate: bool = True,
) -> IteratedOutput:
    """Run the iterated best response and score every round on the test fold.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration; its model is refitted in every round.
    parts, steps, delays
        Grid of the edit budget :math:`(m, s, d)`, with the unedited setting
        added; defaults as for the ``best-response`` strategy of
        ``fraud-detection evasion``.
    rounds
        Number of refits :math:`R`.
    n_blocks
        Number of training blocks of the cross-fitted probe.
    cap
        Largest amount of a part, or ``None``.
    weighted_copies, accumulate
        As for
        :func:`~fraud_detection.evaluation.iterated_response.iterated_best_response`.

    Returns
    -------
    IteratedOutput
        Per-round test results and the cheapest edit of every test event.
    """
    parts = DEFAULT_VALUES["best-response"] if parts is None else parts
    steps = DEFAULT_SPREAD_STEPS if steps is None else steps
    delays = DEFAULT_COMBINED_DELAYS if delays is None else delays
    budget = edit_budget(parts, steps, delays)
    seed_everything(config.seed)
    time_column = config.data.time_column
    target = config.data.target
    features = feature_columns(config.features)

    def build(log: pd.DataFrame) -> pd.DataFrame:
        return build_features(log, config.features, time_column)

    split = time_split(build(df), config.split, time_column)

    def fit(
        fold_split: TimeSplit, row_weights: pd.Series | None = None
    ) -> tuple[FraudModel, float]:
        return fit_on_split(fold_split, config, features, row_weights)

    history = iterated_best_response(
        df,
        split,
        build,
        features,
        fit,
        budget,
        rounds,
        n_blocks,
        cap,
        target,
        time_column,
        weighted_copies,
        accumulate,
    )
    bounds = split.boundaries
    transfers = fraud_transfers_in(df, bounds, target, time_column)
    logs = {
        (m, s, d): spread_and_delay(
            df,
            transfers,
            m,
            s,
            d,
            cap,
            bounds.test_start,
            bounds.test_end,
            target,
            time_column,
        )
        for m, s, d in budget
    }
    events = fraud_events(df, target, time_column)
    fraud = df[target].to_numpy() == 1
    event_steps = df.loc[fraud, time_column].groupby(events[fraud]).min()

    rows: dict[int, dict[str, float]] = {}
    cheapest: dict[int, pd.Series] = {}
    reference: pd.Series | None = None
    for state in history:
        scored, detected = evaluate_with_detections(
            state.model,
            state.threshold,
            logs,
            events,
            bounds,
            build,
            features,
            target,
            time_column,
        )
        choice = best_response(detected)
        caught = choice.isna()
        rows[state.round] = _round_row(state, scored, detected, choice)
        if reference is None:
            reference = caught
        else:
            rows[state.round].update(
                _difference(caught, reference, event_steps, config)
            )
        cheapest[state.round] = choice
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "round"
    thresholds = {state.round: state.threshold for state in history}
    return IteratedOutput(table, budget, thresholds, pd.DataFrame(cheapest))


def _edit_label(edit: Edit) -> str:
    return ",".join(map(str, edit))


def save_iterated_response(
    output: IteratedOutput,
    config: Config,
    output_dir: Path,
    settings: dict[str, Any],
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the round table and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": output_dir / f"{STEM}.csv",
        "markdown": output_dir / f"{STEM}.md",
        "run": output_dir / f"{STEM}_run.json",
    }
    output.table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(output.table))
    cheapest = {}
    for r in output.cheapest.columns:
        counts = best_response_summary(output.cheapest[r])["cheapest_edit"]
        cheapest[str(r)] = {_edit_label(e): n for e, n in counts.items()}
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "settings": settings,
        "budget": [_edit_label(e) for e in output.budget],
        "threshold_strategy": config.evaluation.threshold_strategy,
        "thresholds": {str(r): t for r, t in output.thresholds.items()},
        "bootstrap_resamples": config.evaluation.bootstrap_resamples,
        "confidence_level": config.evaluation.confidence_level,
        "cheapest_edit": cheapest,
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``iterated-response`` command."""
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
    grid = (
        ("--parts", "M", "Parts per transfer", DEFAULT_VALUES["best-response"]),
        ("--steps", "S", "Steps the parts occupy", DEFAULT_SPREAD_STEPS),
        ("--delays", "D", "Cash-out delays in steps", DEFAULT_COMBINED_DELAYS),
    )
    for flag, metavar, text, default in grid:
        parser.add_argument(
            flag,
            type=int,
            nargs="+",
            default=None,
            metavar=metavar,
            help=f"{text} in the edit budget (default: {list(default)}).",
        )
    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ROUNDS,
        help="Number of refits (default: %(default)s).",
    )
    parser.add_argument(
        "--blocks",
        type=int,
        default=DEFAULT_BLOCKS,
        help="Training blocks of the cross-fitted probe (default: %(default)s).",
    )
    parser.add_argument(
        "--weighted-copies",
        action="store_true",
        help="Weight each of the k parts of a copied transfer by 1/k.",
    )
    parser.add_argument(
        "--replace-copies",
        action="store_true",
        help="Train each round on the copies of the latest response only,"
        " instead of accumulating the copies of all rounds.",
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


def _grid_value(given: list[int] | None, default: tuple[int, ...]) -> tuple[int, ...]:
    return default if given is None else tuple(given)


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``iterated-response`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    parts = _grid_value(args.parts, DEFAULT_VALUES["best-response"])
    steps = _grid_value(args.steps, DEFAULT_SPREAD_STEPS)
    delays = _grid_value(args.delays, DEFAULT_COMBINED_DELAYS)
    output = iterated_response_from_config(
        df,
        config,
        parts,
        steps,
        delays,
        args.rounds,
        args.blocks,
        args.cap,
        args.weighted_copies,
        not args.replace_copies,
    )
    settings = {
        "parts": list(parts),
        "steps": list(steps),
        "delay": list(delays),
        "rounds": args.rounds,
        "blocks": args.blocks,
        "cap": args.cap,
        "weighted_copies": args.weighted_copies,
        "replace_copies": args.replace_copies,
    }
    target = args.output or config.paths.artifacts / "evasion"
    paths = save_iterated_response(
        output, config, target, settings, args.synthetic_rows is not None
    )
    recall = output.table["best_response_recall"]
    logger.info(
        "Test event recall under the best response per round: %s; table in %s",
        ", ".join(f"{r}: {v:.3f}" for r, v in recall.items()),
        paths["markdown"],
    )
    return 0

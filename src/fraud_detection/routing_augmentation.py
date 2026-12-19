r"""Training with thefts routed through mule networks.

The mule-network stress test scores models that never saw a routed theft. This
command adds routed copies of the training thefts to the training fold
(:func:`~fraud_detection.evaluation.augmentation.routed_copies`) and fits three
models on the same chronological folds: ``reference`` without copies,
``routed`` with them, and ``routed_weighted`` with the :math:`r (k + 1)` rows of
each theft weighted to add one row. Each model has its own threshold on the
unedited validation fold.

All models are scored on a grid of edited test logs, in which the fraudulent
transfers are routed in groups of :math:`q'` thefts through :math:`r'` chains
of :math:`k'` accounts over :math:`s'` steps. The event recall of each
augmented model is compared with the reference over the same events with a
paired block bootstrap, as in :mod:`fraud_detection.evasion_augmentation`. By
default the grid crosses the training values with :math:`q' = 1`,
:math:`k' = 0`, :math:`s' = 1`, and :math:`r' = 1`, so it holds the unedited test
log, the training setting, and the settings in between. The copies of the
training fold and the edits of the test fold use different intermediate
accounts, so a gain does not come from account names or histories shared by
the two.

Written to the output directory: ``routing_augmentation.csv`` and ``.md`` with
one row per test setting and model, and ``routing_augmentation_run.json``.

Usage::

    fraud-detection routing-augmentation --thefts 4 --hops 2 --steps 3
    fraud-detection routing-augmentation --thefts 4 --hops 1 --chains 2 \
        --grid-hops 0 1 2 --grid-chains 1 2
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.split import TimeSplit
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.augmentation import routed_copies
from fraud_detection.evaluation.evasion import (
    fraud_transfers_in,
    route_through_network,
    spread_parts,
)
from fraud_detection.evasion_augmentation import (
    REFERENCE,
    FeatureBuilder,
    fit_with_copies,
    score_test_log,
)
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

ROUTED_MODELS: tuple[str, str] = ("routed", "routed_weighted")
ROUTING_MODELS: tuple[str, ...] = (REFERENCE, *ROUTED_MODELS)
INDEX_NAMES = ("test_thefts", "test_hops", "test_steps", "test_chains", "model")


@dataclass(frozen=True)
class Routing:
    """Mule network of the training copies.

    Attributes
    ----------
    thefts
        Thefts :math:`q` per network.
    hops
        Intermediate accounts :math:`k` per chain.
    steps
        Consecutive steps :math:`s` the hops of a chain occupy.
    chains
        Parallel chains :math:`r` per network.
    """

    thefts: int = 4
    hops: int = 2
    steps: int = 3
    chains: int = 1


@dataclass(frozen=True)
class RoutingGrid:
    """Values of :math:`q'`, :math:`k'`, :math:`s'`, and :math:`r'` to cross."""

    thefts: tuple[int, ...]
    hops: tuple[int, ...]
    steps: tuple[int, ...]
    chains: tuple[int, ...]

    def __post_init__(self) -> None:
        for name, values in asdict(self).items():
            minimum = 0 if name == "hops" else 1
            if not values or min(values) < minimum:
                raise ValueError(
                    f"Test {name} must be given and be at least {minimum}."
                )


def default_grid(routing: Routing) -> RoutingGrid:
    """Training values crossed with those that leave the test log unedited."""
    return RoutingGrid(
        thefts=tuple(sorted({1, routing.thefts})),
        hops=tuple(sorted({0, routing.hops})),
        steps=tuple(sorted({1, routing.steps})),
        chains=tuple(sorted({1, routing.chains})),
    )


@dataclass(frozen=True)
class RoutingOutput:
    """Comparison of the models fitted with and without routed copies.

    Attributes
    ----------
    table
        One row per test setting and model, indexed by :data:`INDEX_NAMES`.
    thresholds
        Validation threshold of each model.
    copies
        Number of rows added to the training fold.
    """

    table: pd.DataFrame
    thresholds: dict[str, float]
    copies: int


def routing_from_config(
    df: pd.DataFrame,
    config: Config,
    routing: Routing | None = None,
    grid: RoutingGrid | None = None,
) -> RoutingOutput:
    """Fit with and without routed copies and score a grid of routed test logs.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration; ``evaluation.bootstrap_resamples`` and
        ``evaluation.confidence_level`` set the paired bootstrap, which is
        skipped when the number of resamples is zero.
    routing
        Network of the training copies.
    grid
        Test settings; :func:`default_grid` of ``routing`` when ``None``.

    Returns
    -------
    RoutingOutput
        Events, alerts, PR-AUC, and event recall per test setting and model,
        with the recall difference from the reference and its interval for
        the models fitted with copies.
    """
    routing = routing or Routing()
    grid = grid or default_grid(routing)
    target, time_column = config.data.target, config.data.time_column

    def make_copies(
        split: TimeSplit, build: FeatureBuilder
    ) -> dict[tuple[str, str], pd.DataFrame]:
        copies = routed_copies(
            df,
            split,
            build,
            routing.thefts,
            routing.hops,
            routing.steps,
            routing.chains,
            target,
            time_column,
        )
        return {ROUTED_MODELS: copies}

    fitted = fit_with_copies(df, config, make_copies)
    first_step = fitted.bounds.test_start
    transfers = fraud_transfers_in(df, fitted.bounds, target, time_column)
    rows = {}
    for q, k, s, r in product(grid.thefts, grid.hops, grid.steps, grid.chains):
        routed = route_through_network(df, transfers, q, k, target, time_column, r)
        edited = spread_parts(routed, s, first_step, time_column)
        for name, row in score_test_log(df, fitted, edited, config).items():
            rows[(q, k, s, r, name)] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.names = list(INDEX_NAMES)
    return RoutingOutput(table, fitted.thresholds, fitted.copies[ROUTED_MODELS[0]])


def save_routing(
    output: RoutingOutput,
    config: Config,
    output_dir: Path,
    routing: Routing,
    grid: RoutingGrid,
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the comparison table and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "routing_augmentation"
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
        "settings": asdict(routing),
        "grid": {f"test_{name}": list(v) for name, v in asdict(grid).items()},
        "threshold_strategy": config.evaluation.threshold_strategy,
        "thresholds": output.thresholds,
        "training_copies": output.copies,
        "bootstrap_resamples": config.evaluation.bootstrap_resamples,
        "confidence_level": config.evaluation.confidence_level,
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


_OPTIONS: dict[str, tuple[str, str]] = {
    "thefts": ("Q", "thefts per network"),
    "hops": ("K", "intermediate accounts per chain"),
    "steps": ("S", "consecutive steps the hops of a chain occupy"),
    "chains": ("R", "parallel chains per network"),
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``routing-augmentation`` command."""
    defaults = asdict(Routing())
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
    for name, (metavar, text) in _OPTIONS.items():
        parser.add_argument(
            f"--{name}",
            type=int,
            default=defaults[name],
            metavar=metavar,
            help=f"Training copies: {text} (default: %(default)s).",
        )
        neutral = 0 if name == "hops" else 1
        parser.add_argument(
            f"--grid-{name}",
            type=int,
            nargs="+",
            default=None,
            metavar=metavar,
            help=f"Test grid: {text} (default: {neutral} and --{name}).",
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


def _grid(args: argparse.Namespace, routing: Routing) -> RoutingGrid:
    given: dict[str, Sequence[int] | None] = {
        name: getattr(args, f"grid_{name}") for name in _OPTIONS
    }
    chosen = {name: tuple(v) for name, v in given.items() if v is not None}
    return replace(default_grid(routing), **chosen)


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``routing-augmentation`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    routing = Routing(**{name: getattr(args, name) for name in _OPTIONS})
    grid = _grid(args, routing)
    df = load_dataset(config, args.synthetic_rows)
    output = routing_from_config(df, config, routing, grid)
    target = args.output or config.paths.artifacts / "evasion"
    paths = save_routing(
        output, config, target, routing, grid, args.synthetic_rows is not None
    )
    difference = output.table["recall_difference"].dropna()
    logger.info(
        "Event recall difference from the reference: %s; table in %s",
        ", ".join(
            "/".join(map(str, key)) + f" {d:.3f}" for key, d in difference.items()
        ),
        paths["markdown"],
    )
    return 0

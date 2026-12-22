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
log, the training setting, and the settings in between. With a spread
:math:`d`, each chain of the copies draws its number of intermediate accounts
from :math:`k` to :math:`k + d`, and the test grid crosses the spreads
:math:`d'` as a further index level ``test_hop_spread``. The best response
keeps chains of equal length. The copies of the
training fold and the edits of the test fold use different intermediate
accounts, so a gain does not come from account names or histories shared by
the two.

With ``--best-response``, the routings :math:`(k', s', r')` of the grid form
the budget of the organiser of each group of :math:`q'` thefts, and every group
takes the routing that exposes the fewest of its thefts, the cheapest first
(:func:`~fraud_detection.evaluation.evasion.best_routing_response`). The
unrouted setting :math:`k' = 0`, :math:`s' = 1`, :math:`r' = 1` is added to the
grid. The group recall and the event recall under this choice are reported per
:math:`q'` and model, and the event recall of each augmented model is compared
with the reference under their own best responses, with the same paired block
bootstrap. The organiser responds to each model separately, so the comparison
asks whether the copies raise the recall that remains after the adversary has
adapted to the model in use.

Written to the output directory: ``routing_augmentation.csv`` and ``.md`` with
one row per test setting and model, and ``routing_augmentation_run.json``. The
best response adds ``routing_best_response.csv`` and ``.md`` with one row per
:math:`q'` and model, and ``routing_best_response_groups.csv`` with the routing
chosen for every group.

Usage::

    fraud-detection routing-augmentation --thefts 4 --hops 2 --steps 3
    fraud-detection routing-augmentation --thefts 4 --hops 1 --chains 2 \
        --grid-hops 0 1 2 --grid-chains 1 2
    fraud-detection routing-augmentation --thefts 4 --hops 2 --steps 3 \
        --grid-thefts 4 --grid-hops 0 1 2 --grid-steps 1 3 --best-response
    fraud-detection routing-augmentation --thefts 4 --hops 1 --chains 2 \
        --hop-spread 2 --grid-hop-spread 0 2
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
    RoutingResponse,
    best_routing_response,
    fraud_transfers_in,
    route_through_network,
    routing_response_summary,
    spread_parts,
    theft_groups,
)
from fraud_detection.evasion_augmentation import (
    REFERENCE,
    FeatureBuilder,
    FittedModels,
    detect_on_log,
    fit_with_copies,
    recall_difference_row,
)
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

ROUTED_MODELS: tuple[str, str] = ("routed", "routed_weighted")
ROUTING_MODELS: tuple[str, ...] = (REFERENCE, *ROUTED_MODELS)
INDEX_NAMES = ("test_thefts", "test_hops", "test_steps", "test_chains", "model")
RESPONSE_INDEX = ("test_thefts", "model")
RESPONSE_COLUMNS = (
    "groups",
    "hidden_groups",
    "group_recall",
    "events",
    "detected_events",
    "event_recall",
)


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
    hop_spread
        Spread :math:`d` of the chain lengths: each chain draws its number of
        intermediate accounts uniformly from :math:`k` to :math:`k + d`.
    """

    thefts: int = 4
    hops: int = 2
    steps: int = 3
    chains: int = 1
    hop_spread: int = 0


@dataclass(frozen=True)
class RoutingGrid:
    """Values of :math:`q'`, :math:`k'`, :math:`s'`, :math:`r'`, and :math:`d'`.

    The spreads :math:`d'` of the chain lengths add the index level
    ``test_hop_spread`` when they hold a value other than 0.
    """

    thefts: tuple[int, ...]
    hops: tuple[int, ...]
    steps: tuple[int, ...]
    chains: tuple[int, ...]
    hop_spreads: tuple[int, ...] = (0,)

    def __post_init__(self) -> None:
        for name, values in asdict(self).items():
            minimum = 0 if name in ("hops", "hop_spreads") else 1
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
        hop_spreads=tuple(sorted({0, routing.hop_spread})),
    )


def spread_level(grid: RoutingGrid) -> bool:
    """Whether the results carry the ``test_hop_spread`` index level."""
    return grid.hop_spreads != (0,)


def with_unrouted(grid: RoutingGrid) -> RoutingGrid:
    """Grid with :math:`k' = 0`, :math:`s' = 1`, and :math:`r' = 1` added."""
    return replace(
        grid,
        hops=tuple(sorted({0, *grid.hops})),
        steps=tuple(sorted({1, *grid.steps})),
        chains=tuple(sorted({1, *grid.chains})),
    )


@dataclass(frozen=True)
class RoutingOutput:
    """Comparison of the models fitted with and without routed copies.

    Attributes
    ----------
    table
        One row per test setting and model, indexed by :data:`INDEX_NAMES`,
        with ``test_hop_spread`` before ``model`` when the grid has spreads.
    thresholds
        Validation threshold of each model.
    copies
        Number of rows added to the training fold.
    response
        With the best response, one row per :math:`q'` and model with the
        group and event recall under the best routing and, for the augmented
        models, the recall difference from the reference; ``None`` otherwise.
    choices
        With the best response, the routing, events, and detected events of
        every group, indexed by :math:`q'`, model, and group.
    """

    table: pd.DataFrame
    thresholds: dict[str, float]
    copies: int
    response: pd.DataFrame | None = None
    choices: pd.DataFrame | None = None


def routing_from_config(
    df: pd.DataFrame,
    config: Config,
    routing: Routing | None = None,
    grid: RoutingGrid | None = None,
    best_response: bool = False,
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
    best_response
        Also compute the best routing of every group against each model, with
        the grid, extended by :func:`with_unrouted`, as the budget.

    Returns
    -------
    RoutingOutput
        Events, alerts, PR-AUC, and event recall per test setting and model,
        with the recall difference from the reference and its interval for
        the models fitted with copies.
    """
    routing = routing or Routing()
    grid = grid or default_grid(routing)
    if best_response and spread_level(grid):
        raise ValueError("The best-response budget has no spread of chain lengths.")
    if best_response:
        grid = with_unrouted(grid)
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
            routing.hop_spread,
        )
        return {ROUTED_MODELS: copies}

    fitted = fit_with_copies(df, config, make_copies)
    first_step = fitted.bounds.test_start
    transfers = fraud_transfers_in(df, fitted.bounds, target, time_column)
    rows = {}
    detections: dict[tuple[int, str], dict[tuple[int, int, int], pd.Series]] = {}
    with_spread = spread_level(grid)
    settings = product(
        grid.thefts, grid.hops, grid.steps, grid.chains, grid.hop_spreads
    )
    for q, k, s, r, d in settings:
        routed = route_through_network(
            df, transfers, q, k, target, time_column, r, hop_spread=d
        )
        edited = spread_parts(routed, s, first_step, time_column)
        per_model, detected = detect_on_log(df, fitted, edited, config)
        for name, row in per_model.items():
            key = (q, k, s, r, d) if with_spread else (q, k, s, r)
            rows[(*key, name)] = row
            if best_response:
                detections.setdefault((q, name), {})[(k, s, r)] = detected[name]
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.names = list(_index_names(with_spread))
    output = RoutingOutput(table, fitted.thresholds, fitted.copies[ROUTED_MODELS[0]])
    if not best_response:
        return output
    response, choices = _best_responses(
        df, fitted, transfers, grid.thefts, detections, config
    )
    return replace(output, response=response, choices=choices)


def _index_names(with_spread: bool) -> tuple[str, ...]:
    if not with_spread:
        return INDEX_NAMES
    return (*INDEX_NAMES[:-1], "test_hop_spread", INDEX_NAMES[-1])


def _detection_frame(by_routing: dict[tuple[int, int, int], pd.Series]) -> pd.DataFrame:
    ids = pd.Index([], dtype="int64")
    for series in by_routing.values():
        ids = ids.union(series.index)
    frame = pd.DataFrame(
        {key: s.reindex(ids, fill_value=False) for key, s in by_routing.items()}
    )
    frame.columns = pd.Index(list(by_routing), tupleize_cols=False)
    return frame.astype(bool)


def _best_responses(
    df: pd.DataFrame,
    fitted: FittedModels,
    transfers: pd.Index,
    thefts: tuple[int, ...],
    detections: dict[tuple[int, str], dict[tuple[int, int, int], pd.Series]],
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: dict[tuple[int, str], dict[str, float]] = {}
    choices = []
    for q in thefts:
        groups = theft_groups(df, transfers, q, fitted.events, config.data.time_column)
        responses: dict[str, RoutingResponse] = {}
        for name in fitted.models:
            frame = _detection_frame(detections[(q, name)])
            responses[name] = best_routing_response(frame, groups)
            summary = routing_response_summary(responses[name])
            rows[(q, name)] = {c: summary[c] for c in RESPONSE_COLUMNS}
            chosen = responses[name].groups
            k, s, r = zip(*chosen["routing"], strict=True) if len(chosen) else ((),) * 3
            choices.append(
                pd.DataFrame(
                    {
                        "test_thefts": q,
                        "model": name,
                        "group": chosen.index,
                        "hops": k,
                        "steps": s,
                        "chains": r,
                        "events": chosen["events"].to_numpy(),
                        "detected_events": chosen["detected_events"].to_numpy(),
                        "hidden": chosen["hidden"].to_numpy(),
                    }
                )
            )
        reference = responses[REFERENCE].detected
        for name in ROUTED_MODELS:
            rows[(q, name)].update(
                recall_difference_row(
                    responses[name].detected, reference, fitted.event_steps, config
                )
            )
    response = pd.DataFrame.from_dict(rows, orient="index")
    response.index.names = list(RESPONSE_INDEX)
    groups_table = pd.concat(choices, ignore_index=True).set_index(
        ["test_thefts", "model", "group"]
    )
    return response, groups_table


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
    if output.response is not None and output.choices is not None:
        paths["response_csv"] = output_dir / "routing_best_response.csv"
        paths["response_markdown"] = output_dir / "routing_best_response.md"
        paths["groups"] = output_dir / "routing_best_response_groups.csv"
        output.response.to_csv(paths["response_csv"])
        paths["response_markdown"].write_text(markdown_table(output.response))
        output.choices.to_csv(paths["groups"])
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
        "best_response": output.response is not None,
    }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    if output.response is not None:
        response_run = {
            **run,
            "cost_order": "accounts r k, then chains r, then steps s",
        }
        (output_dir / "routing_best_response_run.json").write_text(
            json.dumps(response_run, indent=2) + "\n"
        )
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
        "--hop-spread",
        type=int,
        default=0,
        metavar="D",
        help="Training copies: spread of the chain lengths, each chain drawing"
        " from K to K + D intermediate accounts (default: %(default)s).",
    )
    parser.add_argument(
        "--grid-hop-spread",
        type=int,
        nargs="+",
        default=None,
        metavar="D",
        help="Test grid: spreads of the chain lengths (default: 0 and --hop-spread).",
    )
    parser.add_argument(
        "--best-response",
        action="store_true",
        help="Also give every group of test thefts the routing of the grid that"
        " exposes the fewest thefts, against each model.",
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
    if args.grid_hop_spread is not None:
        chosen["hop_spreads"] = tuple(args.grid_hop_spread)
    return replace(default_grid(routing), **chosen)


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``routing-augmentation`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    routing = Routing(
        **{name: getattr(args, name) for name in _OPTIONS},
        hop_spread=args.hop_spread,
    )
    grid = _grid(args, routing)
    if args.best_response:
        grid = with_unrouted(grid)
    df = load_dataset(config, args.synthetic_rows)
    output = routing_from_config(df, config, routing, grid, args.best_response)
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
    if output.response is not None:
        logger.info(
            "Event recall under the best routing: %s; table in %s",
            ", ".join(
                "/".join(map(str, key)) + f" {v:.3f}"
                for key, v in output.response["event_recall"].items()
            ),
            paths["response_markdown"],
        )
    return 0

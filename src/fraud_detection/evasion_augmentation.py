r"""Evasion-augmented training driven by a configuration file.

Fits the configured model at least three times on the same chronological
folds: on the training fold as observed (``reference``), on the training fold
augmented with split and spread copies of its fraudulent transfers
(``augmented``, :mod:`fraud_detection.evaluation.augmentation`), and on the
same augmented fold with each of the :math:`k` parts of a transfer weighted
:math:`1 / k` (``augmented_weighted``), so that the copies add the weight of
one row per transfer. With ``--random-parts``, two further models are fitted
on copies whose parts and steps are drawn per training transfer from given
sets
(:func:`~fraud_detection.evaluation.augmentation.random_evasion_copies`),
unweighted and weighted, so a mixture of edits can be compared with the fixed
edit on the same test logs or grid. Each model gets its own threshold on the
unedited validation fold. All are then scored on two versions of the test
fold: the clean log, and the log in which every fraudulent test transfer is
split and spread with the test settings
(:mod:`fraud_detection.evaluation.evasion`).

With ``--delay``, the cash-out paired with each training transfer is also
moved :math:`d` steps later in the edited log, and the moved cash-outs join
the copies; with ``--random-delays``, the delay of the drawn copies is drawn
per transfer as well. ``--test-delay`` applies the same edit to the cash-outs
of the evasion test log, which then matches the ``spread-and-delay`` stress
test.

For each version, the event recall of each augmented model is compared with
the reference over the same fraud events with a paired block bootstrap
(:func:`~fraud_detection.evaluation.uncertainty.paired_recall_difference`),
each event assigned to the step of its transfer in the unedited log. A
positive difference on the evasion log with a difference near zero on the
clean log means the copies teach the evasion without costing detection of
the observed pattern; the alert counts show what the gain costs in review
work. A gain that remains under the weighted copies is due to the pattern
rather than to the extra positive weight.

Written to the output directory: ``evasion_augmentation.csv`` and ``.md``
with one row per test log and model, and ``evasion_augmentation_run.json``
with the data source, seed, thresholds, number of copies, and settings.

With ``--grid-parts``, ``--grid-steps``, or ``--grid-delays``, the models
fitted with one training edit :math:`(m, s, d)` are scored on every test edit
:math:`(m', s', d')` of a grid instead (:func:`generalisation_grid`), with the
recall difference and its paired interval per cell, and the results are
written to ``evasion_augmentation_grid.csv``, ``.md``, and ``_run.json``.
Cells with :math:`(m', s', d') \ne (m, s, d)` measure how far the
augmentation generalises to edits it was not trained on.

Usage::

    fraud-detection evasion-augmentation --parts 4 --steps 2
    fraud-detection evasion-augmentation --parts 4 --test-parts 8 --test-steps 4
    fraud-detection evasion-augmentation --parts 4 --steps 2 --delay 6
    fraud-detection evasion-augmentation --parts 4 --steps 2 \
        --random-parts 2 4 8 --random-delays 0 1 6 --test-delay 6
    fraud-detection evasion-augmentation --parts 4 --steps 2 --delay 6 \
        --grid-parts 1 4 --grid-steps 1 2 --grid-delays 0 1 6
    fraud-detection evasion-augmentation --parts 4 --steps 2 \
        --grid-parts 1 2 4 8 --grid-steps 1 2 4
    fraud-detection evasion-augmentation --parts 4 --steps 2 \
        --random-parts 2 4 8 --random-steps 1 2 4 \
        --grid-parts 1 2 4 8 --grid-steps 1 2 4
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.split import StepBoundaries, TimeSplit, time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.augmentation import (
    augment_training_fold,
    copy_row_weights,
    evasion_copies,
    random_evasion_copies,
)
from fraud_detection.evaluation.evasion import (
    PerturbedLog,
    fraud_transfers_in,
    spread_and_delay,
)
from fraud_detection.evaluation.events import NO_EVENT, detected_events, fraud_events
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.thresholds import apply_threshold
from fraud_detection.evaluation.uncertainty import paired_recall_difference
from fraud_detection.evasion import fit_on_split
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.models.base import FraudModel
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

REFERENCE = "reference"
FIXED_MODELS: tuple[str, str] = ("augmented", "augmented_weighted")
MODELS: tuple[str, ...] = (REFERENCE, *FIXED_MODELS)
RANDOM_MODELS: tuple[str, str] = ("augmented_random", "augmented_random_weighted")


@dataclass(frozen=True)
class AugmentationSettings:
    """Edits applied to the training copies and to the evasion test log.

    Attributes
    ----------
    parts, steps
        Minimum parts per training transfer and steps they occupy.
    delay
        Steps by which the cash-out paired with each training transfer is
        moved; 0 leaves the cash-outs in place.
    test_parts, test_steps, test_delay
        The same for the fraud events of the evasion test log.
    cap
        Largest amount of a part, for both edits, or ``None``.
    random_parts, random_steps, random_delays
        Sets from which the parts, steps, and cash-out delay of each training
        transfer are drawn for the models of :data:`RANDOM_MODELS`. Those
        models are fitted only when ``random_parts`` is not empty; an empty
        ``random_steps`` then means ``(steps,)`` and an empty
        ``random_delays`` means ``(delay,)``.
    """

    parts: int = 4
    steps: int = 1
    test_parts: int = 4
    test_steps: int = 1
    cap: float | None = None
    random_parts: tuple[int, ...] = ()
    random_steps: tuple[int, ...] = ()
    delay: int = 0
    test_delay: int = 0
    random_delays: tuple[int, ...] = ()


@dataclass(frozen=True)
class AugmentationOutput:
    """Comparison of the reference and augmented models.

    Attributes
    ----------
    table
        One row per test log (``clean``, ``evasion``) and model of
        :data:`MODELS`, followed by :data:`RANDOM_MODELS` when fitted.
    thresholds
        Validation threshold of each model.
    copies
        Number of rows added to the training fold by the fixed edit.
    random_copies
        The same for the drawn edits, 0 when they are not used.
    """

    table: pd.DataFrame
    thresholds: dict[str, float]
    copies: int
    random_copies: int = 0


def _test_rows(
    table: pd.DataFrame, source: pd.Index, bounds: StepBoundaries, time_column: str
) -> tuple[pd.DataFrame, pd.Index]:
    steps = table[time_column].to_numpy()
    test = (steps >= bounds.test_start) & (steps <= bounds.test_end)
    return table.loc[test], source[test]


def recall_difference_row(
    detected: pd.Series, reference: pd.Series, event_steps: pd.Series, config: Config
) -> dict[str, float]:
    """Event recall difference from the reference, with its bootstrap interval.

    The two detection series must hold the same events in the same order. The
    interval is a paired block bootstrap over the steps of the events, skipped
    when ``evaluation.bootstrap_resamples`` is zero.
    """
    resamples = config.evaluation.bootstrap_resamples
    if resamples == 0:
        return {"recall_difference": float(detected.mean() - reference.mean())}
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


def _compare_on_log(
    fold: pd.DataFrame,
    events: np.ndarray,
    event_steps: pd.Series,
    models: dict[str, tuple[FraudModel, float]],
    features: list[str],
    target: str,
    config: Config,
) -> tuple[dict[str, dict[str, float]], dict[str, pd.Series]]:
    y = fold[target].to_numpy()
    rows: dict[str, dict[str, float]] = {}
    detected = {}
    for name, (model, threshold) in models.items():
        scores = np.asarray(model.predict_scores(fold[features]))
        decisions = apply_threshold(scores, threshold)
        detected[name] = detected_events(events, decisions)
        rows[name] = {
            "events": len(detected[name]),
            "alerts": int(decisions.sum()),
            "pr_auc": pr_auc(y, scores) if 0 < y.sum() < len(y) else math.nan,
            "event_recall": float(detected[name].mean()),
        }
    for name in models:
        if name != REFERENCE:
            rows[name].update(
                recall_difference_row(
                    detected[name], detected[REFERENCE], event_steps, config
                )
            )
    return rows, detected


FeatureBuilder = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class FittedModels:
    """Reference and augmented models with what is needed to score a test log.

    Attributes
    ----------
    table
        Feature table of the unedited log.
    bounds
        Step boundaries of the folds.
    models
        Fitted model and validation threshold by name, the reference first.
    copies
        Number of training rows added for each unweighted augmented model.
    events, event_steps
        Event id of every row of the unedited log, and the step of each event.
    """

    table: pd.DataFrame
    bounds: StepBoundaries
    models: dict[str, tuple[FraudModel, float]]
    copies: dict[str, int]
    events: pd.Series
    event_steps: pd.Series

    @property
    def thresholds(self) -> dict[str, float]:
        """Validation threshold of each model."""
        return {name: threshold for name, (_, threshold) in self.models.items()}


def _build(config: Config) -> FeatureBuilder:
    def build(log: pd.DataFrame) -> pd.DataFrame:
        return build_features(log, config.features, config.data.time_column)

    return build


def fit_with_copies(
    df: pd.DataFrame,
    config: Config,
    make_copies: Callable[
        [TimeSplit, FeatureBuilder], Mapping[tuple[str, str], pd.DataFrame]
    ],
) -> FittedModels:
    """Fit the reference model and one pair of models per set of copies.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    make_copies
        Function of the unedited folds and the feature construction that
        returns the training copies, in the layout of
        :func:`~fraud_detection.evaluation.augmentation.evasion_copies`, keyed
        by the names of the unweighted and the weighted model fitted on them.

    Returns
    -------
    FittedModels
        Each model with its own threshold on the unedited validation fold.
    """
    seed_everything(config.seed)
    time_column = config.data.time_column
    features = feature_columns(config.features)
    build = _build(config)
    table = build(df)
    split = time_split(table, config.split, time_column)
    models = {REFERENCE: fit_on_split(split, config, features)}
    sizes = {}
    for (unweighted, weighted), copies in make_copies(split, build).items():
        augmented = augment_training_fold(split, copies, time_column)
        weights = copy_row_weights(split, copies)
        models[unweighted] = fit_on_split(augmented, config, features)
        models[weighted] = fit_on_split(augmented, config, features, weights)
        sizes[unweighted] = len(copies)
    events = fraud_events(df, config.data.target, time_column)
    fraud = events != NO_EVENT
    event_steps = df.loc[fraud, time_column].groupby(events[fraud]).min()
    return FittedModels(table, split.boundaries, models, sizes, events, event_steps)


def _fit_models(
    df: pd.DataFrame, config: Config, settings: AugmentationSettings
) -> FittedModels:
    target, time_column = config.data.target, config.data.time_column

    def make_copies(
        split: TimeSplit, build: FeatureBuilder
    ) -> dict[tuple[str, str], pd.DataFrame]:
        copies = {
            FIXED_MODELS: evasion_copies(
                df,
                split,
                build,
                settings.parts,
                settings.steps,
                settings.cap,
                target,
                time_column,
                delay=settings.delay,
            )
        }
        if settings.random_parts:
            copies[RANDOM_MODELS] = random_evasion_copies(
                df,
                split,
                build,
                settings.random_parts,
                settings.random_steps or (settings.steps,),
                config.seed,
                settings.cap,
                target,
                time_column,
                delay_choices=settings.random_delays or (settings.delay,),
            )
        return copies

    return fit_with_copies(df, config, make_copies)


def _evasion_log(
    df: pd.DataFrame,
    fitted: FittedModels,
    parts: int,
    steps: int,
    cap: float | None,
    config: Config,
    delay: int = 0,
) -> PerturbedLog:
    time_column = config.data.time_column
    target = config.data.target
    transfers = fraud_transfers_in(df, fitted.bounds, target, time_column)
    return spread_and_delay(
        df,
        transfers,
        parts,
        steps,
        delay,
        cap,
        fitted.bounds.test_start,
        fitted.bounds.test_end,
        target,
        time_column,
    )


def score_test_log(
    df: pd.DataFrame,
    fitted: FittedModels,
    perturbed: PerturbedLog | None,
    config: Config,
) -> dict[str, dict[str, float]]:
    """Compare the fitted models on the test fold of one log.

    Parameters
    ----------
    df
        Unedited transactions on which the models were fitted.
    fitted
        Output of :func:`fit_with_copies`.
    perturbed
        Edited log, or ``None`` for the unedited one.
    config
        Experiment configuration, which sets the paired bootstrap.

    Returns
    -------
    dict
        Events, alerts, PR-AUC, and event recall per model, with the recall
        difference from the reference for the augmented ones.
    """
    rows, _ = detect_on_log(df, fitted, perturbed, config)
    return rows


def detect_on_log(
    df: pd.DataFrame,
    fitted: FittedModels,
    perturbed: PerturbedLog | None,
    config: Config,
) -> tuple[dict[str, dict[str, float]], dict[str, pd.Series]]:
    """Rows of :func:`score_test_log` and the detection of every event per model.

    The detections are those of
    :func:`~fraud_detection.evaluation.events.detected_events`, indexed by the
    events with a row in the test fold of the log.
    """
    time_column = config.data.time_column
    if perturbed is None:
        features_table, source = fitted.table, df.index
    else:
        features_table, source = _build(config)(perturbed.log), perturbed.source
    fold, fold_source = _test_rows(features_table, source, fitted.bounds, time_column)
    return _compare_on_log(
        fold,
        fitted.events.reindex(fold_source).to_numpy(),
        fitted.event_steps,
        fitted.models,
        feature_columns(config.features),
        config.data.target,
        config,
    )


def _output(table: pd.DataFrame, fitted: FittedModels) -> AugmentationOutput:
    return AugmentationOutput(
        table,
        fitted.thresholds,
        fitted.copies[FIXED_MODELS[0]],
        fitted.copies.get(RANDOM_MODELS[0], 0),
    )


def augmentation_from_config(
    df: pd.DataFrame,
    config: Config,
    settings: AugmentationSettings | None = None,
) -> AugmentationOutput:
    """Compare the model fitted with and without evasion copies.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration; ``evaluation.bootstrap_resamples`` and
        ``evaluation.confidence_level`` set the paired bootstrap, which is
        skipped when the number of resamples is zero.
    settings
        Edits of the training copies and of the evasion test log.

    Returns
    -------
    AugmentationOutput
        One row per test log and model with the events, alerts, PR-AUC, and
        event recall, and for the augmented models the recall difference
        from the reference with its interval and the share of replicates in
        which the augmented model is not better.
    """
    settings = settings or AugmentationSettings()
    fitted = _fit_models(df, config, settings)
    evasion = _evasion_log(
        df,
        fitted,
        settings.test_parts,
        settings.test_steps,
        settings.cap,
        config,
        settings.test_delay,
    )
    rows = {}
    for key, perturbed in (("clean", None), ("evasion", evasion)):
        per_model = score_test_log(df, fitted, perturbed, config)
        rows.update({(key, name): row for name, row in per_model.items()})
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.names = ["test_log", "model"]
    return _output(result, fitted)


def generalisation_grid(
    df: pd.DataFrame,
    config: Config,
    settings: AugmentationSettings,
    test_parts: Sequence[int],
    test_steps: Sequence[int],
    test_delays: Sequence[int] = (0,),
) -> AugmentationOutput:
    """Score the models of one training edit on a grid of test edits.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration, as for :func:`augmentation_from_config`.
    settings
        Training edit and cap; the test fields are ignored.
    test_parts, test_steps, test_delays
        Minimum parts :math:`m'`, steps :math:`s'`, and cash-out delays
        :math:`d'` of the test edits, crossed. Without a cap,
        :math:`m' = 1` with :math:`d' = 0` leaves the test log unedited.

    Returns
    -------
    AugmentationOutput
        One row per test edit and model, indexed by ``test_parts``,
        ``test_steps``, ``test_delay``, and ``model``, with the columns of
        :func:`augmentation_from_config`.
    """
    if not test_parts or not test_steps or not test_delays:
        raise ValueError("test_parts, test_steps, and test_delays must not be empty.")
    if min(test_parts) < 1 or min(test_steps) < 1:
        raise ValueError("Test parts and steps must be at least 1.")
    if min(test_delays) < 0:
        raise ValueError("Test delays must be non-negative.")
    fitted = _fit_models(df, config, settings)
    rows = {}
    for m in test_parts:
        for s in test_steps:
            for d in test_delays:
                perturbed = _evasion_log(df, fitted, m, s, settings.cap, config, d)
                per_model = score_test_log(df, fitted, perturbed, config)
                rows.update({(m, s, d, name): row for name, row in per_model.items()})
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.names = ["test_parts", "test_steps", "test_delay", "model"]
    return _output(result, fitted)


def save_augmentation(
    output: AugmentationOutput,
    config: Config,
    output_dir: Path,
    settings: AugmentationSettings,
    synthetic: bool = False,
    grid: dict[str, list[int]] | None = None,
) -> dict[str, Path]:
    """Write the comparison table and run metadata.

    With ``grid`` (the ``test_parts``, ``test_steps``, and ``test_delays``
    of :func:`generalisation_grid`), the files are named
    ``evasion_augmentation_grid`` and the grid is recorded in the metadata.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "evasion_augmentation" if grid is None else "evasion_augmentation_grid"
    paths = {
        "csv": output_dir / f"{stem}.csv",
        "markdown": output_dir / f"{stem}.md",
        "run": output_dir / f"{stem}_run.json",
    }
    output.table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(output.table))
    run: dict[str, Any] = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "settings": vars(settings).copy(),
        "threshold_strategy": config.evaluation.threshold_strategy,
        "thresholds": output.thresholds,
        "training_copies": output.copies,
        "random_training_copies": output.random_copies,
        "bootstrap_resamples": config.evaluation.bootstrap_resamples,
        "confidence_level": config.evaluation.confidence_level,
    }
    for key in ("random_parts", "random_steps", "random_delays"):
        run["settings"][key] = list(run["settings"][key])
    if grid is not None:
        for key in ("test_parts", "test_steps", "test_delay"):
            run["settings"].pop(key)
        run["grid"] = grid
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``evasion-augmentation`` command."""
    defaults = AugmentationSettings()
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
        "--parts",
        type=int,
        default=defaults.parts,
        help="Minimum parts per training fraud transfer (default: %(default)s).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=defaults.steps,
        help="Consecutive steps the training parts occupy (default: %(default)s).",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=defaults.delay,
        help="Steps by which the cash-out of each training fraud transfer is"
        " moved in the copies (default: %(default)s).",
    )
    parser.add_argument(
        "--test-parts",
        type=int,
        default=None,
        help="Minimum parts per fraudulent test transfer (default: --parts).",
    )
    parser.add_argument(
        "--test-steps",
        type=int,
        default=None,
        help="Consecutive steps the test parts occupy (default: --steps).",
    )
    parser.add_argument(
        "--test-delay",
        type=int,
        default=None,
        help="Cash-out delay of the evasion test log (default: --delay).",
    )
    parser.add_argument(
        "--cap",
        type=float,
        default=None,
        help="Largest amount of a part, for both edits.",
    )
    parser.add_argument(
        "--random-parts",
        type=int,
        nargs="+",
        default=(),
        metavar="M",
        help="Also fit on copies whose parts are drawn per training transfer"
        " from these values.",
    )
    parser.add_argument(
        "--random-steps",
        type=int,
        nargs="+",
        default=(),
        metavar="S",
        help="Values from which the steps of the drawn copies are taken"
        " (default: --steps).",
    )
    parser.add_argument(
        "--random-delays",
        type=int,
        nargs="+",
        default=(),
        metavar="D",
        help="Values from which the cash-out delay of the drawn copies is taken"
        " (default: --delay).",
    )
    parser.add_argument(
        "--grid-parts",
        type=int,
        nargs="+",
        default=None,
        metavar="M",
        help="Score a grid of test edits with these minimum parts, crossed with"
        " --grid-steps, and write the generalisation grid instead.",
    )
    parser.add_argument(
        "--grid-steps",
        type=int,
        nargs="+",
        default=None,
        metavar="S",
        help="Consecutive steps of the test edits of the grid (default: --steps).",
    )
    parser.add_argument(
        "--grid-delays",
        type=int,
        nargs="+",
        default=None,
        metavar="D",
        help="Cash-out delays of the test edits of the grid (default: --delay).",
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


def _settings(args: argparse.Namespace) -> AugmentationSettings:
    return AugmentationSettings(
        parts=args.parts,
        steps=args.steps,
        test_parts=args.parts if args.test_parts is None else args.test_parts,
        test_steps=args.steps if args.test_steps is None else args.test_steps,
        cap=args.cap,
        random_parts=tuple(args.random_parts),
        random_steps=tuple(args.random_steps),
        delay=args.delay,
        test_delay=args.delay if args.test_delay is None else args.test_delay,
        random_delays=tuple(args.random_delays),
    )


def _grid(args: argparse.Namespace) -> dict[str, list[int]] | None:
    given = (args.grid_parts, args.grid_steps, args.grid_delays)
    if all(values is None for values in given):
        return None
    parts = [args.parts] if args.grid_parts is None else list(args.grid_parts)
    steps = [args.steps] if args.grid_steps is None else list(args.grid_steps)
    delays = [args.delay] if args.grid_delays is None else list(args.grid_delays)
    return {"test_parts": parts, "test_steps": steps, "test_delays": delays}


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``evasion-augmentation`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    settings = _settings(args)
    grid = _grid(args)
    if grid is None:
        output = augmentation_from_config(df, config, settings)
    else:
        output = generalisation_grid(
            df,
            config,
            settings,
            grid["test_parts"],
            grid["test_steps"],
            grid["test_delays"],
        )
    target = args.output or config.paths.artifacts / "evasion"
    paths = save_augmentation(
        output, config, target, settings, args.synthetic_rows is not None, grid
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

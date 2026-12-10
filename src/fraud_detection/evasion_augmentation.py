r"""Evasion-augmented training driven by a configuration file.

Fits the configured model three times on the same chronological folds: on
the training fold as observed (``reference``), on the training fold augmented
with split and spread copies of its fraudulent transfers (``augmented``,
:mod:`fraud_detection.evaluation.augmentation`), and on the same augmented
fold with each of the :math:`k` parts of a transfer weighted :math:`1 / k`
(``augmented_weighted``), so that the copies add the weight of one row per
transfer. Each model gets its own threshold on the unedited validation fold.
All are then scored on two versions of the test fold: the clean log, and the
log in which every fraudulent test transfer is split and spread with the test
settings (:mod:`fraud_detection.evaluation.evasion`).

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

Usage::

    fraud-detection evasion-augmentation --parts 4 --steps 2
    fraud-detection evasion-augmentation --parts 4 --test-parts 8 --test-steps 4
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import Config, load_config, load_model_override
from fraud_detection.data.split import StepBoundaries, time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.augmentation import (
    augment_training_fold,
    copy_row_weights,
    evasion_copies,
)
from fraud_detection.evaluation.evasion import (
    PerturbedLog,
    fraud_transfers_in,
    split_transfers,
    spread_parts,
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
MODELS: tuple[str, ...] = (REFERENCE, "augmented", "augmented_weighted")


@dataclass(frozen=True)
class AugmentationSettings:
    """Edits applied to the training copies and to the evasion test log.

    Attributes
    ----------
    parts, steps
        Minimum parts per training transfer and steps they occupy.
    test_parts, test_steps
        The same for the fraudulent test transfers of the evasion log.
    cap
        Largest amount of a part, for both edits, or ``None``.
    """

    parts: int = 4
    steps: int = 1
    test_parts: int = 4
    test_steps: int = 1
    cap: float | None = None


@dataclass(frozen=True)
class AugmentationOutput:
    """Comparison of the reference and augmented models.

    Attributes
    ----------
    table
        One row per test log (``clean``, ``evasion``) and model of
        :data:`MODELS`.
    thresholds
        Validation threshold of each model.
    copies
        Number of rows added to the training fold.
    """

    table: pd.DataFrame
    thresholds: dict[str, float]
    copies: int


def _test_rows(
    table: pd.DataFrame, source: pd.Index, bounds: StepBoundaries, time_column: str
) -> tuple[pd.DataFrame, pd.Index]:
    steps = table[time_column].to_numpy()
    test = (steps >= bounds.test_start) & (steps <= bounds.test_end)
    return table.loc[test], source[test]


def _recall_difference(
    detected: pd.Series, reference: pd.Series, event_steps: pd.Series, config: Config
) -> dict[str, float]:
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
) -> dict[str, dict[str, float]]:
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
                _recall_difference(
                    detected[name], detected[REFERENCE], event_steps, config
                )
            )
    return rows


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
    seed_everything(config.seed)
    time_column = config.data.time_column
    target = config.data.target
    features = feature_columns(config.features)

    def build(log: pd.DataFrame) -> pd.DataFrame:
        return build_features(log, config.features, time_column)

    table = build(df)
    split = time_split(table, config.split, time_column)
    copies = evasion_copies(
        df,
        split,
        build,
        settings.parts,
        settings.steps,
        settings.cap,
        target,
        time_column,
    )
    augmented = augment_training_fold(split, copies, time_column)
    weights = copy_row_weights(split, copies)
    models = {
        REFERENCE: fit_on_split(split, config, features),
        "augmented": fit_on_split(augmented, config, features),
        "augmented_weighted": fit_on_split(augmented, config, features, weights),
    }

    bounds = split.boundaries
    events = fraud_events(df, target, time_column)
    fraud = events != NO_EVENT
    event_steps = df.loc[fraud, time_column].groupby(events[fraud]).min()
    transfers = fraud_transfers_in(df, bounds, target, time_column)
    evasion = spread_parts(
        split_transfers(df, transfers, settings.test_parts, settings.cap),
        settings.test_steps,
        bounds.test_start,
        time_column,
    )
    logs: dict[str, tuple[pd.DataFrame, PerturbedLog | None]] = {
        "clean": (table, None),
        "evasion": (build(evasion.log), evasion),
    }
    rows = {}
    for key, (features_table, perturbed) in logs.items():
        source = df.index if perturbed is None else perturbed.source
        fold, fold_source = _test_rows(features_table, source, bounds, time_column)
        per_model = _compare_on_log(
            fold,
            events.reindex(fold_source).to_numpy(),
            event_steps,
            models,
            features,
            target,
            config,
        )
        rows.update({(key, name): row for name, row in per_model.items()})
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.names = ["test_log", "model"]
    thresholds = {name: models[name][1] for name in MODELS}
    return AugmentationOutput(result, thresholds, len(copies))


def save_augmentation(
    output: AugmentationOutput,
    config: Config,
    output_dir: Path,
    settings: AugmentationSettings,
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the comparison table and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "evasion_augmentation"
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
        "bootstrap_resamples": config.evaluation.bootstrap_resamples,
        "confidence_level": config.evaluation.confidence_level,
    }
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
        "--cap",
        type=float,
        default=None,
        help="Largest amount of a part, for both edits.",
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
    )


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``evasion-augmentation`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    df = load_dataset(config, args.synthetic_rows)
    settings = _settings(args)
    output = augmentation_from_config(df, config, settings)
    target = args.output or config.paths.artifacts / "evasion"
    paths = save_augmentation(
        output, config, target, settings, args.synthetic_rows is not None
    )
    difference = output.table["recall_difference"].dropna()
    logger.info(
        "Event recall difference from the reference: %s; table in %s",
        ", ".join(f"{log}/{model} {d:.3f}" for (log, model), d in difference.items()),
        paths["markdown"],
    )
    return 0

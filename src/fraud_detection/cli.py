"""Command-line interface, installed as ``fraud-detection``."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from fraud_detection import (
    __version__,
    backtest,
    compare_runs,
    cost_weighting,
    evaluate,
    evasion,
    evasion_augmentation,
    feedback_loop,
    iterated_response,
    label_delay,
    report,
    retraining,
    routing_augmentation,
    train,
    tune,
)
from fraud_detection.data import versioning
from fraud_detection.monitoring import drift
from fraud_detection.serving import batch


def build_parser() -> argparse.ArgumentParser:
    """Top-level parser with one subcommand per pipeline stage."""
    parser = argparse.ArgumentParser(
        prog="fraud-detection",
        description="Fraud detection on the PaySim mobile money dataset.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Log debug messages."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    data_parser = commands.add_parser(
        "data", help="Pin or verify the content hash of the raw PaySim file."
    )
    versioning.add_arguments(data_parser)
    data_parser.set_defaults(handler=versioning.run_from_args)

    train_parser = commands.add_parser(
        "train", help="Train and evaluate the configured model."
    )
    train.add_arguments(train_parser)
    train_parser.set_defaults(handler=train.run_from_args)

    tune_parser = commands.add_parser(
        "tune", help="Search hyperparameters on the training and validation periods."
    )
    tune.add_arguments(tune_parser)
    tune_parser.set_defaults(handler=tune.run_from_args)

    evaluate_parser = commands.add_parser(
        "evaluate", help="Compare model families on the same chronological folds."
    )
    evaluate.add_arguments(evaluate_parser)
    evaluate_parser.set_defaults(handler=evaluate.run_from_args)

    backtest_parser = commands.add_parser(
        "backtest", help="Refit and evaluate at successive rolling origins."
    )
    backtest.add_arguments(backtest_parser)
    backtest_parser.set_defaults(handler=backtest.run_from_args)

    delay_parser = commands.add_parser(
        "label-delay", help="Measure the effect of delayed fraud labels."
    )
    label_delay.add_arguments(delay_parser)
    delay_parser.set_defaults(handler=label_delay.run_from_args)

    cost_parser = commands.add_parser(
        "cost-weighting",
        help="Compare amount-weighted training with cost handling at the threshold.",
    )
    cost_weighting.add_arguments(cost_parser)
    cost_parser.set_defaults(handler=cost_weighting.run_from_args)

    feedback_parser = commands.add_parser(
        "feedback-loop",
        help="Refit on reviewed, audited, and full labels of a labelling period.",
    )
    feedback_loop.add_arguments(feedback_parser)
    feedback_parser.set_defaults(handler=feedback_loop.run_from_args)

    evasion_parser = commands.add_parser(
        "evasion",
        help="Score the test fold after editing fraudulent rows to evade detection.",
    )
    evasion.add_arguments(evasion_parser)
    evasion_parser.set_defaults(handler=evasion.run_from_args)

    augmentation_parser = commands.add_parser(
        "evasion-augmentation",
        help="Compare training with and without split copies of fraud transfers.",
    )
    evasion_augmentation.add_arguments(augmentation_parser)
    augmentation_parser.set_defaults(handler=evasion_augmentation.run_from_args)

    routing_parser = commands.add_parser(
        "routing-augmentation",
        help="Compare training with and without copies routed through mules.",
    )
    routing_augmentation.add_arguments(routing_parser)
    routing_parser.set_defaults(handler=routing_augmentation.run_from_args)

    response_parser = commands.add_parser(
        "iterated-response",
        help="Alternate the fraudster's best response and refits of the detector.",
    )
    iterated_response.add_arguments(response_parser)
    response_parser.set_defaults(handler=iterated_response.run_from_args)

    retraining_parser = commands.add_parser(
        "retraining",
        help="Compare retraining cadences with a static model over a horizon.",
    )
    retraining.add_arguments(retraining_parser)
    retraining_parser.set_defaults(handler=retraining.run_from_args)

    compare_parser = commands.add_parser(
        "compare-runs",
        help="Champion-challenger comparison of two training runs on one test fold.",
    )
    compare_runs.add_arguments(compare_parser)
    compare_parser.set_defaults(handler=compare_runs.run_from_args)

    report_parser = commands.add_parser(
        "report", help="Assemble the outputs of a training run into Markdown."
    )
    report.add_arguments(report_parser)
    report_parser.set_defaults(handler=report.run_from_args)

    drift_parser = commands.add_parser(
        "drift",
        help="Feature and score drift (PSI, KS) and change detection between periods.",
    )
    drift.add_arguments(drift_parser)
    drift_parser.set_defaults(handler=drift.run_from_args)

    score_parser = commands.add_parser(
        "score", help="Score a transaction file offline with a model artifact."
    )
    batch.add_arguments(score_parser)
    score_parser.set_defaults(handler=batch.run_from_args)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the selected command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

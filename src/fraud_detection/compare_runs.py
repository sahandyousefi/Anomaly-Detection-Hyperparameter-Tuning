r"""Champion-challenger comparison of two training runs.

Reads ``test_scores.csv`` and ``metrics.json`` from the output directories of
two ``fraud-detection train`` runs, checks that both were evaluated on the
same data and test rows, and runs
:func:`~fraud_detection.evaluation.champion_challenger.compare_runs`. Written
to the output directory: ``champion_challenger.json`` and
``champion_challenger.md``.

Usage::

    fraud-detection compare-runs --champion artifacts/model \
        --challenger artifacts/model_tuned
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection import __version__
from fraud_detection.evaluation.champion_challenger import align_runs, compare_runs

logger = logging.getLogger(__name__)


def load_run(run_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Metrics and per-row test scores of a training run.

    Parameters
    ----------
    run_dir
        Output directory of ``fraud-detection train``.

    Returns
    -------
    tuple
        Parsed ``metrics.json`` and ``test_scores.csv`` indexed by row.
    """
    metrics_path = run_dir / "metrics.json"
    scores_path = run_dir / "test_scores.csv"
    for path in (metrics_path, scores_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found; rerun `fraud-detection train` for {run_dir}"
            )
    return json.loads(metrics_path.read_text()), pd.read_csv(
        scores_path, index_col="row"
    )


def check_same_data(champion: dict[str, Any], challenger: dict[str, Any]) -> None:
    """Refuse runs whose metrics record different data sources or digests."""
    if bool(champion.get("synthetic_data")) != bool(challenger.get("synthetic_data")):
        raise ValueError("One run used synthetic data and the other did not.")
    digests = (champion.get("data_sha256"), challenger.get("data_sha256"))
    if None not in digests and digests[0] != digests[1]:
        raise ValueError("The runs were trained on files with different digests.")


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    """Summary tables of the comparison as Markdown."""
    runs = result["runs"]
    metrics = list(runs["champion"])
    lines = [
        f"Test rows: {result['rows']}; frauds: {result['frauds']}.",
        "",
        "| metric | champion | challenger |",
        "|---|---|---|",
        *(
            f"| {m} | {_fmt(runs['champion'][m])} | {_fmt(runs['challenger'][m])} |"
            for m in metrics
        ),
        "",
        "| discordant rows | count |",
        "|---|---|",
        *(f"| {k} | {v} |" for k, v in result["discordant"].items()),
        "",
    ]
    test = result["mcnemar"]
    lines.append(
        "Exact McNemar test on correctness: champion only correct on "
        f"{test['correct_champion_only']} rows, challenger only on "
        f"{test['correct_challenger_only']}, p = {_fmt(test['p_value'])}."
    )
    diff = result["pr_auc_difference"]
    if diff is not None:
        lines.append(
            f"PR-AUC difference (challenger minus champion): {_fmt(diff['estimate'])}"
            f", block bootstrap interval [{_fmt(diff['lower'])}, "
            f"{_fmt(diff['upper'])}]; share of replicates without improvement "
            f"{_fmt(diff['share_not_positive'])}."
        )
    return "\n".join(lines) + "\n"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``compare-runs`` command."""
    parser.add_argument(
        "--champion", type=Path, required=True, help="Output directory of run A."
    )
    parser.add_argument(
        "--challenger", type=Path, required=True, help="Output directory of run B."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <challenger>/champion_challenger).",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=1000,
        help="Block bootstrap replicates; 0 skips the bootstrap"
        " (default: %(default)s).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Coverage of the interval (default: %(default)s).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed.")
    parser.add_argument("--target", default="isFraud", help="Label column.")
    parser.add_argument("--time-column", default="step", help="Step column.")


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``compare-runs`` command from parsed arguments."""
    champion_metrics, champion = load_run(args.champion)
    challenger_metrics, challenger = load_run(args.challenger)
    check_same_data(champion_metrics, challenger_metrics)
    joined = align_runs(champion, challenger, args.target, args.time_column)
    result = compare_runs(
        joined,
        args.target,
        args.time_column,
        n_resamples=args.resamples,
        confidence=args.confidence,
        seed=args.seed,
    )
    output = args.output or args.challenger / "champion_challenger"
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "package_version": __version__,
        "synthetic_data": bool(champion_metrics.get("synthetic_data")),
        "champion": str(args.champion),
        "challenger": str(args.challenger),
        "champion_model": champion_metrics.get("model"),
        "challenger_model": challenger_metrics.get("model"),
        **result,
    }
    (output / "champion_challenger.json").write_text(
        json.dumps(_clean(record), indent=2) + "\n"
    )
    (output / "champion_challenger.md").write_text(render_markdown(result))
    logger.info(
        "McNemar p = %.4g; comparison written to %s",
        result["mcnemar"]["p_value"],
        output,
    )
    return 0

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.evaluation.queue_sensitivity import (
    JOINT_SENSITIVITY_COLUMNS,
    SENSITIVITY_COLUMNS,
)
from fraud_detection.evaluation.queue_threshold import QUEUE_COST_METRICS
from fraud_detection.report import (
    REVIEW_ORDER_ROWS,
    REVIEW_TIME_ROWS,
    TEAM_ROWS,
    build_report,
    drift_section,
    new_accounts_section,
    policy_label,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["paths"] = {
        "raw_data": "data/missing.csv",
        "artifacts": "artifacts",
        "figures": "figures",
    }
    raw["model"]["params"] = {
        "n_estimators": 40,
        "learning_rate": 0.3,
        "max_depth": 3,
        "n_jobs": 1,
    }
    raw["resampling"] = {"method": "class_weight", "sampling_strategy": 0.1}
    raw["evaluation"]["bootstrap_resamples"] = 50
    path = tmp_path_factory.mktemp("configs") / "experiment.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.fixture(scope="module")
def outputs(config_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("artifacts")
    common = ["--config", str(config_path), "--synthetic-rows", "12000"]
    assert cli.main(["train", *common, "--output", str(root / "model")]) == 0
    delay = ["--delays", "0", "24", "--output", str(root / "label_delay")]
    assert cli.main(["label-delay", *common, *delay]) == 0
    return root


def test_report_covers_training_outputs(outputs: Path) -> None:
    report = build_report(outputs / "model")
    for heading in (
        "## Provenance",
        "## Folds",
        "## Metrics at the validation threshold",
        "## Block bootstrap intervals of the test metrics",
        "## Uncertainty of the threshold choice",
        "## Test metrics by segment",
        "## Validation-to-test drift",
        "## Test fraud rate estimated without labels",
        "## Threshold adapted to the estimated fraud rate",
        "## Recall estimated from an audit of unflagged rows",
        "## Detection per fraud event",
        "## Accounts absent from the training fold",
        "## Ranking of receiving accounts",
        "## Cost curves",
    ):
        assert heading in report
    assert "| Aggregation | PR-AUC | Interval | R-precision |" in report
    assert "| Decay | PR-AUC | R-precision |" in report
    assert "| Decay | Cold PR-AUC | Warm PR-AUC | Difference |" in report
    assert "## Label delay" not in report
    assert "## Rolling-origin backtest" not in report


def test_synthetic_run_is_labelled(outputs: Path) -> None:
    report = build_report(outputs / "model")
    assert "synthetic generator" in report.splitlines()[2]


def test_report_restates_recorded_numbers(outputs: Path) -> None:
    metrics = json.loads((outputs / "model" / "metrics.json").read_text())
    report = build_report(outputs / "model")
    line = next(r for r in report.splitlines() if r.startswith("| pr_auc |"))
    validation, test = line.strip("|").split("|")[1:3]
    assert float(validation) == pytest.approx(metrics["validation"]["pr_auc"], 1e-3)
    assert float(test) == pytest.approx(metrics["test"]["pr_auc"], 1e-3)


def test_optional_sections_included(outputs: Path) -> None:
    report = build_report(
        outputs / "model", outputs / "missing_backtest", outputs / "label_delay"
    )
    assert "## Label delay" in report
    assert "| delay_steps |" in report
    assert "## Rolling-origin backtest" not in report


def test_backtest_section(outputs: Path, tmp_path: Path) -> None:
    windows = pd.DataFrame(
        {"window": [1, 2], "pr_auc": [0.4, 0.6], "status": ["evaluated"] * 2}
    )
    summary = pd.DataFrame(
        {"metric": ["pr_auc"], "mean": [0.5], "std": [0.14], "windows": [2]}
    )
    windows.to_csv(tmp_path / "backtest.csv", index=False)
    summary.to_csv(tmp_path / "backtest_summary.csv", index=False)
    report = build_report(outputs / "model", backtest_dir=tmp_path)
    assert "### Windows" in report
    assert "### Spread over evaluated windows" in report
    assert "| 2 | 0.6 | evaluated |" in report


def test_drift_section_puts_score_first_and_ranks_by_psi() -> None:
    drift = pd.DataFrame(
        {
            "psi": [0.02, 0.3, 0.12, 0.01],
            "ks_statistic": [0.1, 0.4, 0.2, 0.05],
            "missing_reference": 0.0,
            "missing_current": 0.0,
            "status": ["stable", "significant", "moderate", "stable"],
        },
        index=pd.Index(["score", "a", "b", "c"], name="variable"),
    )
    text = drift_section(drift, n_rows=2)
    rows = [r.split("|")[1].strip() for r in text.splitlines() if r.startswith("| ")]
    assert rows[1:] == ["score", "a", "b"]
    assert "1 significant, 1 moderate, 2 stable" in text


def test_figure_links_are_relative_to_the_report(outputs: Path) -> None:
    report = build_report(outputs / "model")
    link = "![Precision-recall curve of the test fold](figures/precision_recall.png)"
    assert link in report
    elsewhere = build_report(outputs / "model", link_base=outputs / "reports")
    assert "(../model/figures/reliability.png)" in elsewhere
    assert "![Cost curves of the test fold](figures/cost_curve.png)" in report


def test_capacity_section_rendered_when_recorded(outputs: Path, tmp_path: Path) -> None:
    metrics = json.loads((outputs / "model" / "metrics.json").read_text())
    assert "capacity" not in metrics
    assert "## Alert-capacity policy" not in build_report(outputs / "model")
    fold = {"alerts_per_step": 1.5, "tp": 2.0, "fp": 1.0, "fn": 0.0}
    metrics["capacity"] = {"budget": 4, "k": 2, "validation": fold, "test": fold}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "## Alert-capacity policy" in report
    assert "Budget of 4 alerts per step; the validation fold selects k = 2." in report
    assert "| alerts_per_step | 1.5 | 1.5 |" in report
    assert "## Alert-capacity policy" in report
    assert "first-in, first-out" not in report
    metrics["capacity"]["queue"] = {"capacity": 4.0, "alerts": 10.0, "max_delay": 3.0}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "first-in, first-out queue and 4 are reviewed per step" in report
    assert "| Maximum delay | 3 |" in report
    assert "hour-of-day" not in report.lower()
    row = {
        "min_hourly_capacity": 4.0,
        "max_hourly_capacity": 4.0,
        "recall": 0.5,
        "precision": 0.8,
        "normalized_cost": 0.6,
        "mean_backlog": 3.0,
        "max_backlog": 9.0,
        "mean_delay": 1.25,
        "p90_delay": 3.0,
        "unreviewed": 2.0,
    }
    metrics["capacity"]["profiles"] = [
        {"profile": "flat", **row},
        {"profile": "alert_matched", **row, "mean_backlog": 1.5},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "allocation of reviews over the hours of the day" in report
    assert "| alert_matched | 4 | 4 | 0.5 |" in report
    assert "orders of the waiting alerts" not in report
    values = dict.fromkeys(REVIEW_ORDER_ROWS, 3.0)
    metrics["capacity"]["review_orders"] = [
        {"order": "arrival", **values},
        {"order": "expected_loss", **values, "mean_fraud_delay": 1.5},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "orders of the waiting alerts, with the same alerts and budget" in report
    assert "| expected_loss | 1.5 | 3 |" in report
    assert "with a maximum wait" not in report
    metrics["capacity"]["waiting_bounds"] = [
        {"order": "arrival", **values},
        {"order": "max_wait_6", **values, "mean_fraud_delay": 2.5},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "by expected loss with a maximum wait" in report
    assert "| max_wait_6 | 2.5 | 3 |" in report
    assert "unequal review times" not in report
    times = dict.fromkeys(REVIEW_TIME_ROWS, 2.0)
    bounds = [name for name in times if name.endswith(("_lower", "_upper"))]
    metrics["capacity"]["review_times"] = [
        {"review_time": "equal", **times, **dict.fromkeys(bounds)},
        {"review_time": "random", **times, "mean_backlog": 2.5},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "unequal review times and the same expected work" in report
    assert "| random | 2.5 | 2 |" in report
    assert "number of reviewers" not in report
    team = dict.fromkeys(TEAM_ROWS, 1.0)
    metrics["capacity"]["team_sizes"] = [
        {"reviewers": 1, **team, "delay_vs_single": 0.0},
        {"reviewers": 4, **team, "delay_vs_single": -0.5},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "number of reviewers, who share the budget equally" in report
    assert "| 4 | 1 | 1 | 1 | 1 | 1 | 1 | -0.5 |" in report
    assert "waiting for review" not in report
    cost = dict.fromkeys(QUEUE_COST_METRICS, 2.0)
    metrics["capacity"]["queue_thresholds"] = [
        {"order": "arrival", "rule": "queue_aware", "fold": "test", **cost},
        # An infinite threshold is stored as null
        {
            "order": "arrival",
            "rule": "unconstrained",
            "fold": "test",
            **cost,
            "threshold": None,
        },
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "fraud amount waiting for review (`queue_aware`)" in report
    assert "| arrival, queue_aware, test | 2 | 2 |" in report
    assert "for each budget" not in report
    cell = dict.fromkeys(SENSITIVITY_COLUMNS, 3.0)
    metrics["capacity"]["queue_sensitivity"] = [
        {**cell, "order": "arrival", "amount_step_cost": 0.5}
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "recomputed for each budget `capacity`" in report
    assert "| arrival | 3 | 0.5 | 3 |" in report
    assert "chosen together" not in report
    metrics["capacity"]["joint_policy"] = {
        "candidates": [
            {
                "order": "score",
                "max_wait": 6,
                "threshold": 0.4,
                "validation_total_cost": 5.0,
                "test_total_cost": 6.0,
            }
        ],
        "policies": [
            {
                "policy": "joint",
                "fold": "test",
                "order": "score",
                "max_wait": 6,
                **cost,
            }
        ],
        "test_difference": {
            "estimate": -2.0,
            "lower": -3.0,
            "upper": 1.0,
            "n_valid": 9,
        },
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "The chosen order is score (max wait 6)" in report
    assert "changes by -2, with a block bootstrap interval of [-3, 1]" in report
    assert "| score (max wait 6) | 0.4 | 5 | 6 |" in report
    assert "for each budget `capacity` and delay cost" not in report
    interval = {"estimate": -2.0, "lower": -5.0, "upper": 1.0, "std_error": 1.5}
    metrics["capacity"]["joint_choice"] = {
        "replicates": 40,
        "choices": [
            {"order": "score", "max_wait": 6, "share": 0.75, "observed": True},
            {"order": "arrival", "max_wait": None, "share": 0.25, "observed": False},
        ],
        "test_difference": {
            "validation": {**interval, "n_valid": 40},
            "both": {**interval, "lower": -8.0, "n_valid": 40},
        },
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "chosen again on 40 block bootstrap resamples" in report
    assert "| both | -2 | -8 | 1 | 1.5 | 40 |" in report
    assert "| score, wait 6 (observed) | 0.75 |" in report
    assert "| arrival | 0.25 |" in report
    cell = dict.fromkeys(JOINT_SENSITIVITY_COLUMNS, 1.0)
    metrics["capacity"]["joint_sensitivity"] = [
        {**cell, "order": "score", "max_wait": None, "test_difference": -4.0},
        {**cell, "order": "expected_loss", "max_wait": 6, "capacity": 5.0},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(tmp_path)
    assert "for each budget `capacity` and delay cost" in report
    assert "| score | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | -4 |" in report
    assert "| expected_loss, wait 6 | 5 |" in report


def _retraining_outputs(directory: Path) -> Path:
    directory.mkdir()
    summary = pd.DataFrame(
        {
            "cadence": [0, 24, -1],
            "refits": [1, 6, 2],
            "total_cost": [120.0, 90.0, 95.0],
            "cost_vs_static": [0.0, -30.0, -25.0],
        }
    )
    summary.to_csv(directory / "retraining_summary.csv", index=False)
    settings = {
        "horizon_steps": 144,
        "window_steps": 24,
        "validation_steps": 48,
        "label_delay_steps": 12,
        "drift_delta": 0.5,
        "drift_threshold": 5.0,
    }
    run = {"synthetic_data": True, "settings": settings}
    (directory / "retraining_run.json").write_text(json.dumps(run))
    return directory


def test_policy_labels() -> None:
    assert policy_label(0) == "static"
    assert policy_label(-1) == "drift-triggered"
    assert policy_label(72) == "every 72 steps"


def test_retraining_section(outputs: Path, tmp_path: Path) -> None:
    directory = _retraining_outputs(tmp_path / "retraining")
    report = build_report(outputs / "model", retraining_dir=directory)
    section = report.split("## Retraining policies\n", 1)[1].lstrip()
    assert section.startswith("Simulated on synthetic data. Horizon of 144 steps")
    assert "label delay of 12 steps" in section
    assert "| every 24 steps | 6 | 90 | -30 |" in section
    assert "| drift-triggered | 2 | 95 | -25 |" in section
    assert "share_not_cheaper" not in section
    path = directory / "retraining_summary.csv"
    bounds = {
        "cost_vs_static_lower": [None, -50.0, -40.0],
        "cost_vs_static_upper": [None, -5.0, 10.0],
        "share_not_cheaper": [None, 0.01, 0.2],
    }
    pd.read_csv(path).assign(**bounds).to_csv(path, index=False)
    report = build_report(outputs / "model", retraining_dir=directory)
    assert "paired block bootstrap over the steps of the horizon" in report
    assert "| every 24 steps | 6 | 90 | -30 | -50 | -5 | 0.01 |" in report
    missing = build_report(outputs / "model", retraining_dir=tmp_path / "none")
    assert "## Retraining policies" not in missing


def test_cli_report_with_retraining(outputs: Path, tmp_path: Path) -> None:
    directory = _retraining_outputs(tmp_path / "retraining")
    target = tmp_path / "run.md"
    args = ["report", "--run", str(outputs / "model"), "--output", str(target)]
    assert cli.main([*args, "--retraining", str(directory)]) == 0
    assert "## Retraining policies" in target.read_text()


def test_missing_metrics_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="fraud-detection train"):
        build_report(tmp_path)


def test_cli_report_writes_file(outputs: Path, tmp_path: Path) -> None:
    target = tmp_path / "reports" / "run.md"
    code = cli.main(
        [
            "report",
            "--run",
            str(outputs / "model"),
            "--label-delay",
            str(outputs / "label_delay"),
            "--output",
            str(target),
        ]
    )
    assert code == 0
    assert target.read_text().startswith("# Training run report\n")


@pytest.fixture(scope="module")
def evasion_dir(config_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("evasion")
    common = ["--config", str(config_path), "--synthetic-rows", "12000"]
    common += ["--output", str(out)]
    assert cli.main(["evasion", "--parts", "1", "2", *common]) == 0
    response = ["--strategy", "best-response", "--parts", "2", "--steps", "1"]
    assert cli.main(["evasion", *response, "--delays", "1", *common]) == 0
    assert cli.main(["evasion", "--parts", "2", "--ablate", "balance", *common]) == 0
    # The paired bootstrap of the augmentation needs test events on several steps
    augmentation = ["--parts", "2", "--grid-parts", "1", "2", "--output", str(out)]
    augmentation += ["--config", str(config_path), "--synthetic-rows", "30000"]
    assert cli.main(["evasion-augmentation", *augmentation]) == 0
    return out


def test_evasion_section(outputs: Path, evasion_dir: Path) -> None:
    report = build_report(outputs / "model", evasion_dir=evasion_dir)
    section = report.split("## Robustness to evasion\n", 1)[1]
    headings = [
        "### Amount splitting\n",
        "### Amount splitting: feature-group ablation\n",
        "### Best response\n",
        "### Generalisation grid of the augmentation\n",
    ]
    positions = [section.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "### Evasion-augmented training" not in section
    assert "Run on synthetic data." in section
    assert "Settings: parts = 1, 2; cap = none." in section
    assert "| parts | events | alerts | event_recall |" in section
    assert "| features | parts | events |" in section
    assert "| test_parts | test_steps | test_delay | model |" in section
    run = json.loads((evasion_dir / "evasion_best_response_run.json").read_text())
    summary = run["best_response"]
    assert (
        f"({summary['detected_events']} of {summary['events']} events detected"
        in section
    )
    assert "| Cheapest edit (m, s, d) | Events |" in section
    for edit, count in summary["cheapest_edit"].items():
        assert f"| {edit.replace(',', ', ')} | {count} |" in section
    # Row-level columns stay in the CSV files
    assert "max_fraud_transfer" not in section


def test_evasion_section_skipped_without_outputs(outputs: Path, tmp_path: Path) -> None:
    report = build_report(outputs / "model", evasion_dir=tmp_path)
    assert "## Robustness to evasion" not in report


def test_cli_report_with_evasion(
    outputs: Path, evasion_dir: Path, tmp_path: Path
) -> None:
    target = tmp_path / "run.md"
    args = ["report", "--run", str(outputs / "model"), "--output", str(target)]
    assert cli.main([*args, "--evasion", str(evasion_dir)]) == 0
    assert "### Best response" in target.read_text()


def test_new_accounts_section_omits_undefined_differences() -> None:
    group = {"rows": 10, "frauds": 2, "recall": 0.5, "precision": None}
    interval = {"estimate": -0.25, "lower": -0.5, "upper": 0.1, "n_valid": 100}
    undefined = {"estimate": None, "lower": None, "upper": None, "n_valid": 0}
    text = new_accounts_section(
        {
            "new": group,
            "seen": group,
            "recall_difference": interval,
            "event_recall_difference": undefined,
        }
    )
    assert "| Recall | 0.5 | 0.5 |" in text
    assert "recall -0.25 [-0.5, 0.1]." in text
    assert "event recall" not in text

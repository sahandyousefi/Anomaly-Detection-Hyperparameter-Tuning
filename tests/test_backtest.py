import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import EvaluationConfig, ResamplingConfig
from fraud_detection.data.split import split_by_boundaries
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.backtest import (
    SUMMARY_METRICS,
    BacktestSettings,
    rolling_origin_boundaries,
    run_backtest,
    summarize_backtest,
)
from fraud_detection.features.build import build_features, feature_columns

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}


def test_windows_tile_the_end_of_the_range() -> None:
    settings = BacktestSettings(n_windows=3, validation_steps=10, test_steps=20)
    windows = rolling_origin_boundaries(1, 100, settings)

    assert [(w.test_start, w.test_end) for w in windows] == [
        (41, 60),
        (61, 80),
        (81, 100),
    ]
    for w in windows:
        assert w.train_start == 1
        assert w.validation_end == w.test_start - 1
        assert w.validation_start == w.test_start - 10
        assert w.train_end == w.validation_start - 1
    # The training period expands with each origin
    assert [w.train_end for w in windows] == [30, 50, 70]


def test_too_short_range_is_rejected() -> None:
    settings = BacktestSettings(
        n_windows=4, validation_steps=10, test_steps=20, min_train_steps=15
    )
    with pytest.raises(ValueError, match="training steps"):
        rolling_origin_boundaries(1, 100, settings)


def test_invalid_settings_rejected() -> None:
    with pytest.raises(ValueError):
        BacktestSettings(n_windows=0)


def test_split_by_boundaries_keeps_fold_rows() -> None:
    df = pd.DataFrame({"step": np.arange(1, 11), "isFraud": 0})
    bounds = rolling_origin_boundaries(
        1, 10, BacktestSettings(1, 2, 3, min_train_steps=1)
    )[0]
    split = split_by_boundaries(df, bounds)
    assert split.train["step"].tolist() == [1, 2, 3, 4, 5]
    assert split.validation["step"].tolist() == [6, 7]
    assert split.test["step"].tolist() == [8, 9, 10]


@pytest.fixture(scope="module")
def feature_table() -> pd.DataFrame:
    df = generate_paysim_like(n_rows=8_000, fraud_rate=0.02, n_steps=120, seed=4)
    return build_features(df)


def test_backtest_on_synthetic_log(feature_table: pd.DataFrame) -> None:
    settings = BacktestSettings(n_windows=3, validation_steps=15, test_steps=15)
    results = run_backtest(
        feature_table,
        feature_columns(),
        "isFraud",
        "xgboost",
        PARAMS,
        EvaluationConfig(cost_false_negative=25.0),
        ResamplingConfig(method="class_weight"),
        settings,
        seed=1,
    )

    assert list(results.index) == [1, 2, 3]
    assert (results["status"] == "evaluated").all()
    assert results["test_end"].iloc[-1] == feature_table["step"].max()
    for row in results.itertuples():
        in_window = feature_table["step"].between(row.test_start, row.test_end)
        assert row.test_rows == in_window.sum()
        assert row.test_positives == feature_table.loc[in_window, "isFraud"].sum()
        assert 0 <= row.pr_auc <= 1
    assert results["train_rows"].is_monotonic_increasing

    summary = summarize_backtest(results)
    assert list(summary.index) == list(SUMMARY_METRICS)
    assert summary.loc["pr_auc", "windows"] == 3
    assert summary.loc["pr_auc", "min"] <= summary.loc["pr_auc", "mean"]


def test_conformal_backtest_reports_the_guarantee(feature_table) -> None:
    settings = BacktestSettings(n_windows=2, validation_steps=15, test_steps=15)
    evaluation = EvaluationConfig(
        threshold_strategy="conformal_recall", target_recall=0.9
    )
    results = run_backtest(
        feature_table,
        feature_columns(),
        "isFraud",
        "logistic_regression",
        {},
        evaluation,
        ResamplingConfig(method="none"),
        settings,
    )
    for row in results.itertuples():
        n = row.validation_positives
        k = int(np.floor(0.1 * (n + 1) + 1e-9))
        assert row.expected_recall == pytest.approx(1 - k / (n + 1) if k else 1.0)
        assert row.recall_q05 <= row.expected_recall
        assert 0 <= row.recall <= 1


def test_window_without_validation_fraud_is_skipped(
    feature_table: pd.DataFrame,
) -> None:
    table = feature_table.copy()
    # Remove every fraud from the validation period of the only window
    table.loc[table["step"].between(91, 105), "isFraud"] = 0
    settings = BacktestSettings(n_windows=1, validation_steps=15, test_steps=15)
    results = run_backtest(
        table,
        feature_columns(),
        "isFraud",
        "logistic_regression",
        {},
        EvaluationConfig(),
        ResamplingConfig(method="none"),
        settings,
    )
    assert results.loc[1, "status"] == "validation period lacks one class"
    assert summarize_backtest(results).loc["pr_auc", "windows"] == 0


def test_cli_backtest_with_synthetic_rows(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["resampling"] = {"method": "class_weight", "sampling_strategy": 0.1}
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    out = tmp_path / "backtest"

    code = cli.main(
        [
            "backtest",
            "--config",
            str(config_path),
            "--output",
            str(out),
            "--synthetic-rows",
            "20000",
            "--windows",
            "2",
            "--validation-steps",
            "96",
            "--test-steps",
            "96",
        ]
    )
    assert code == 0
    results = pd.read_csv(out / "backtest.csv", index_col="window")
    assert len(results) == 2
    run = json.loads((out / "backtest_run.json").read_text())
    assert run["synthetic_data"] is True
    assert run["windows"]["n_windows"] == 2
    assert "## Spread over evaluated windows" in (out / "backtest.md").read_text()

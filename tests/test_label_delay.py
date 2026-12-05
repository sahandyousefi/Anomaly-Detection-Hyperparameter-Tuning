import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import EvaluationConfig, ResamplingConfig, SplitConfig
from fraud_detection.data.split import time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.label_delay import (
    MIN_LABEL_FREQUENCY,
    estimate_label_frequency,
    label_delay_experiment,
    pending_label_weights,
    pu_weighted_folds,
    withhold_recent_labels,
)
from fraud_detection.features.build import build_features, feature_columns

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}


@pytest.fixture
def train_fold() -> pd.DataFrame:
    return pd.DataFrame(
        {"step": [1, 2, 3, 4, 5, 5], "isFraud": [0, 1, 0, 1, 1, 0], "x": range(6)}
    )


def test_drop_removes_the_recent_steps(train_fold: pd.DataFrame) -> None:
    delayed = withhold_recent_labels(train_fold, 2, "isFraud", "drop")
    assert delayed["step"].tolist() == [1, 2, 3]
    assert len(train_fold) == 6


def test_as_legitimate_relabels_the_recent_steps(train_fold: pd.DataFrame) -> None:
    delayed = withhold_recent_labels(train_fold, 2, "isFraud", "as_legitimate")
    assert delayed["isFraud"].tolist() == [0, 1, 0, 0, 0, 0]
    assert delayed["x"].tolist() == train_fold["x"].tolist()
    assert train_fold["isFraud"].sum() == 3


def test_pu_weighted_starts_from_relabelled_rows(train_fold: pd.DataFrame) -> None:
    delayed = withhold_recent_labels(train_fold, 2, "isFraud", "pu_weighted")
    assert delayed["isFraud"].tolist() == [0, 1, 0, 0, 0, 0]


def test_zero_delay_changes_nothing(train_fold: pd.DataFrame) -> None:
    for treatment in ("drop", "as_legitimate", "pu_weighted"):
        delayed = withhold_recent_labels(train_fold, 0, "isFraud", treatment)
        pd.testing.assert_frame_equal(delayed, train_fold)


def test_invalid_arguments_rejected(train_fold: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        withhold_recent_labels(train_fold, -1, "isFraud")
    with pytest.raises(ValueError, match="treatment"):
        withhold_recent_labels(train_fold, 1, "isFraud", "impute")


def test_label_frequency_is_the_mean_held_out_score() -> None:
    assert estimate_label_frequency([0.2, 0.4, 0.6]) == pytest.approx(0.4)
    assert estimate_label_frequency([0.0, 0.0]) == MIN_LABEL_FREQUENCY
    with pytest.raises(ValueError, match="held-out positive"):
        estimate_label_frequency([])


def test_pending_label_weights_scale_and_clip() -> None:
    weights = pending_label_weights([0.0, 0.1, 0.3, 0.9], 0.5)
    np.testing.assert_allclose(weights, [0.0, 0.2, 0.6, 1.0])
    with pytest.raises(ValueError, match="label_frequency"):
        pending_label_weights([0.1], 0.0)


@pytest.fixture(scope="module")
def split():
    df = generate_paysim_like(n_rows=8_000, fraud_rate=0.02, n_steps=120, seed=6)
    return time_split(build_features(df), SplitConfig(0.7, 0.15, 0.15))


def test_pu_weighted_folds_duplicate_pending_rows(split) -> None:
    folds, c = pu_weighted_folds(
        split,
        24,
        feature_columns(),
        "isFraud",
        "xgboost",
        PARAMS,
        ResamplingConfig(method="class_weight", sampling_strategy=0.1),
        seed=2,
    )
    pending = split.train["step"] > split.train["step"].max() - 24
    n_pending, n_matured = int(pending.sum()), int((~pending).sum())
    train = folds.train
    assert MIN_LABEL_FREQUENCY <= c <= 1
    assert len(train.X) == n_matured + 2 * n_pending
    assert train.row_weight is not None
    w_positive = train.row_weight[n_matured : n_matured + n_pending]
    w_negative = train.row_weight[n_matured + n_pending :]
    np.testing.assert_allclose(w_positive + w_negative, 1.0)
    assert train.y.iloc[n_matured : n_matured + n_pending].eq(1).all()
    assert train.y.iloc[n_matured + n_pending :].eq(0).all()
    labels = train.y.to_numpy()
    weighted_positive = train.row_weight[labels == 1].sum()
    weighted_negative = train.row_weight[labels == 0].sum()
    assert train.scale_pos_weight == pytest.approx(
        0.1 * weighted_negative / weighted_positive
    )
    pd.testing.assert_frame_equal(folds.X_test, split.test[feature_columns()])


def test_pu_weighting_recovers_part_of_the_relabelling_loss(split) -> None:
    def pr_auc_at(treatment: str) -> float:
        table = label_delay_experiment(
            split,
            feature_columns(),
            "isFraud",
            "xgboost",
            PARAMS,
            EvaluationConfig(cost_false_negative=25.0),
            ResamplingConfig(method="class_weight"),
            delays=(48,),
            treatment=treatment,
            seed=2,
        )
        return float(table.loc[48, "test_pr_auc"])

    assert pr_auc_at("pu_weighted") > pr_auc_at("as_legitimate")


@pytest.mark.parametrize("treatment", ["drop", "as_legitimate", "pu_weighted"])
def test_experiment_on_synthetic_log(split, treatment: str) -> None:
    table = label_delay_experiment(
        split,
        feature_columns(),
        "isFraud",
        "xgboost",
        PARAMS,
        EvaluationConfig(cost_false_negative=25.0, bootstrap_resamples=50),
        ResamplingConfig(method="class_weight"),
        delays=(24, 48),
        treatment=treatment,
        seed=2,
    )

    assert list(table.index) == [0, 24, 48]
    assert table.loc[0, "delta_pr_auc"] == 0.0
    assert table.loc[0, "hidden_frauds"] == 0
    assert table["hidden_frauds"].is_monotonic_increasing
    assert (
        table["train_frauds"] + table["hidden_frauds"] == split.train["isFraud"].sum()
    ).all()
    if treatment == "drop":
        assert table["train_rows"].is_monotonic_decreasing
    else:
        assert (table["train_rows"] == len(split.train)).all()
    if treatment == "pu_weighted":
        assert np.isnan(table.loc[0, "label_frequency"])
        assert table.loc[[24, 48], "label_frequency"].between(0, 1).all()
    else:
        assert table["label_frequency"].isna().all()
    assert np.allclose(
        table["delta_pr_auc"], table["test_pr_auc"] - table.loc[0, "test_pr_auc"]
    )
    for delay in (24, 48):
        assert table.loc[delay, "delta_lower"] <= table.loc[delay, "delta_upper"]
        assert 0 <= table.loc[delay, "share_delayed_better"] <= 1


def test_delay_must_leave_training_steps(split) -> None:
    with pytest.raises(ValueError, match="Delays must lie"):
        label_delay_experiment(
            split,
            feature_columns(),
            "isFraud",
            "logistic_regression",
            {},
            EvaluationConfig(),
            ResamplingConfig(method="none"),
            delays=(10_000,),
        )


def test_cli_label_delay_with_synthetic_rows(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["resampling"] = {"method": "class_weight", "sampling_strategy": 0.1}
    raw["evaluation"]["bootstrap_resamples"] = 0
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    out = tmp_path / "delay"

    code = cli.main(
        [
            "label-delay",
            "--config",
            str(config_path),
            "--output",
            str(out),
            "--synthetic-rows",
            "20000",
            "--delays",
            "48",
            "--treatment",
            "as_legitimate",
        ]
    )
    assert code == 0
    table = pd.read_csv(out / "label_delay.csv", index_col="delay_steps")
    assert list(table.index) == [0, 48]
    run = json.loads((out / "label_delay_run.json").read_text())
    assert run["treatment"] == "as_legitimate"
    assert run["synthetic_data"] is True

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import EvaluationConfig, SplitConfig
from fraud_detection.data.split import time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.selective_labels import (
    REFERENCE,
    TREATMENTS,
    compare_selective_labels,
    labelling_cutoff,
    paired_differences,
    simulate_labelling,
    treatment_rows,
    unit_row_costs,
)
from fraud_detection.features.build import build_features, feature_columns

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}
EVALUATION = EvaluationConfig(
    cost_false_negative=25.0, audit_sample_size=300, audit_strata=3
)


@pytest.fixture(scope="module")
def split():
    df = generate_paysim_like(n_rows=10_000, fraud_rate=0.03, n_steps=150, seed=11)
    return time_split(build_features(df), SplitConfig(0.7, 0.15, 0.15))


@pytest.fixture(scope="module")
def labelling(split):
    return simulate_labelling(
        split, feature_columns(), "isFraud", EVALUATION, params=PARAMS, seed=2
    )


def test_cutoff_keeps_whole_steps():
    steps = pd.Series(np.repeat(np.arange(10), 5))
    cutoff = labelling_cutoff(steps, 0.4)
    assert cutoff == 6
    assert (steps >= cutoff).mean() == pytest.approx(0.4)
    with pytest.raises(ValueError, match="labelling_share"):
        labelling_cutoff(steps, 1.0)
    with pytest.raises(ValueError, match="two steps"):
        labelling_cutoff(pd.Series([3, 3, 3]), 0.5)


def test_labelling_period_follows_the_historic_period(split, labelling):
    summary = labelling.summary
    period = split.train.loc[labelling.rows]
    assert period["step"].min() == summary["cutoff_step"]
    assert summary["historic_rows"] + summary["labelling_rows"] == len(split.train)
    assert summary["alerts"] == labelling.alerted.sum()
    assert summary["frauds"] == period["isFraud"].sum()


def test_audit_draws_only_unflagged_rows(labelling):
    assert labelling.audited.sum() == 300
    assert not (labelling.audited & labelling.alerted).any()
    unlabelled = ~(labelling.alerted | labelling.audited)
    assert (labelling.design_weight[unlabelled] == 0).all()
    assert (labelling.design_weight[labelling.alerted] == 1).all()
    # Inverse inclusion probabilities restore the number of unflagged rows
    unflagged = (~labelling.alerted).sum()
    weights = labelling.design_weight[labelling.audited]
    assert weights.sum() == pytest.approx(unflagged)
    assert (weights >= 1).all()


def test_treatment_rows(split, labelling):
    features = feature_columns()
    historic = labelling.summary["historic_rows"]
    alerts = labelling.summary["alerts"]

    X, y, w = treatment_rows("reviewed_only", split, labelling, features, "isFraud")
    assert len(X) == len(y) == len(w) == historic + alerts
    assert list(X.columns) == features

    _, y, w = treatment_rows(
        "unreviewed_negative", split, labelling, features, "isFraud"
    )
    assert len(y) == len(split.train)
    historic_frauds = split.train["isFraud"].sum() - labelling.summary["frauds"]
    assert y.sum() == historic_frauds + labelling.summary["frauds_alerted"]
    assert (w == 1).all()

    _, y, w = treatment_rows(
        "reviewed_plus_audit", split, labelling, features, "isFraud"
    )
    assert len(y) == historic + alerts + 300
    assert w.sum() == pytest.approx(len(split.train))

    _, y, _ = treatment_rows("full_labels", split, labelling, features, "isFraud")
    assert y.sum() == split.train["isFraud"].sum()

    with pytest.raises(ValueError, match="Unknown treatment"):
        treatment_rows("oracle", split, labelling, features, "isFraud")


def test_compare_selective_labels(split):
    result = compare_selective_labels(
        split, feature_columns(), "isFraud", EVALUATION, params=PARAMS, seed=2
    )
    table = result.table
    assert list(table.index) == list(TREATMENTS)
    assert table.loc["full_labels", "train_rows"] == len(split.train)
    assert table["pr_auc"].between(0, 1).all()
    assert table["recall"].between(0, 1).all()
    assert table.loc["reviewed_plus_audit", "weighted_rows"] == pytest.approx(
        len(split.train)
    )
    for treatment in TREATMENTS:
        assert len(result.test_scores[treatment]) == len(split.test)
    # The labelling period is simulated once and shared by every treatment
    assert (
        result.labelling.summary["alerts"]
        == table.loc["reviewed_only", "train_rows"]
        - (result.labelling.summary["historic_rows"])
    )


def test_simulation_is_reproducible(split, labelling):
    again = simulate_labelling(
        split, feature_columns(), "isFraud", EVALUATION, params=PARAMS, seed=2
    )
    np.testing.assert_array_equal(again.audited, labelling.audited)
    np.testing.assert_array_equal(again.alerted, labelling.alerted)


def test_unit_row_costs_sum_to_the_rule_cost():
    y = np.array([1, 1, 0, 0])
    flagged = np.array([1, 0, 1, 0])
    np.testing.assert_allclose(unit_row_costs(y, flagged, 1.0, 25.0), [0, 25, 1, 0])
    with pytest.raises(ValueError, match="equal length"):
        unit_row_costs(y, flagged[:2], 1.0, 25.0)


def test_paired_differences_against_full_labels(split):
    evaluation = replace(EVALUATION, bootstrap_resamples=60)
    result = compare_selective_labels(
        split, feature_columns(), "isFraud", evaluation, params=PARAMS, seed=2
    )
    table = paired_differences(
        result, split.test["isFraud"], split.test["step"], evaluation, seed=3
    )
    assert list(table.index) == [t for t in TREATMENTS if t != REFERENCE]
    pr_auc = result.table["pr_auc"]
    for treatment in table.index:
        row = table.loc[treatment]
        assert row["pr_auc_difference"] == pytest.approx(
            pr_auc[treatment] - pr_auc[REFERENCE], abs=1e-9
        )
        assert row["cost_difference"] == pytest.approx(
            result.table.loc[treatment, "cost"] - result.table.loc[REFERENCE, "cost"]
        )
        assert row["pr_auc_lower"] <= row["pr_auc_upper"]
        assert row["cost_lower"] <= row["cost_upper"]
    with pytest.raises(ValueError, match="at least one"):
        paired_differences(
            result, split.test["isFraud"], split.test["step"], EVALUATION
        )


def test_cli_writes_outputs(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["evaluation"]["bootstrap_resamples"] = 30
    raw["evaluation"]["audit_sample_size"] = 200
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "feedback"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    assert cli.main(["feedback-loop", *args]) == 0
    run = json.loads((out / "feedback_loop_run.json").read_text())
    assert run["synthetic_data"] is True
    assert run["labelling_period"]["audited"] == 200
    table = pd.read_csv(out / "feedback_loop.csv", index_col="treatment")
    assert list(table.index) == list(TREATMENTS)
    differences = pd.read_csv(
        out / "feedback_loop_differences.csv", index_col="treatment"
    )
    assert REFERENCE not in differences.index
    assert (out / "feedback_loop.md").read_text().startswith("| treatment |")

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import load_config
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.features.build import build_features
from fraud_detection.models.base import FraudModel
from fraud_detection.serving.artifact import load_artifact
from fraud_detection.train import load_dataset, run_training, save_artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["paths"] = {
        "raw_data": "data/missing.csv",
        "artifacts": "artifacts",
        "figures": "figures",
    }
    raw["model"]["params"] = {
        "n_estimators": 60,
        "learning_rate": 0.3,
        "max_depth": 3,
        "n_jobs": 1,
        "early_stopping_rounds": 10,
    }
    raw["resampling"] = {"method": "class_weight", "sampling_strategy": 0.1}
    (tmp_path / "configs").mkdir()
    path = tmp_path / "configs" / "experiment.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_run_training_on_synthetic_log(config_path: Path) -> None:
    config = load_config(config_path)
    df = generate_paysim_like(n_rows=6_000, fraud_rate=0.02, n_steps=120, seed=3)
    result = run_training(df, config)

    assert isinstance(result.model, FraudModel)
    assert list(result.splits.index) == ["train", "validation", "test"]
    assert result.splits["rows"].sum() == len(df)
    for report in (result.validation, result.test):
        assert 0 <= report["pr_auc"] <= 1
        assert report["decision_threshold"] == result.threshold.threshold
        assert "calibration_brier" in report
    # The threshold is fitted on validation, so its cost there is reproduced
    assert result.validation["decision_cost"] == pytest.approx(result.threshold.cost)
    overall = result.segments.iloc[0]
    assert overall["n"] == result.splits.loc["test", "rows"]
    assert overall["pr_auc"] == pytest.approx(result.test["pr_auc"])
    assert set(result.segments["dimension"]) == {
        "all",
        "type",
        "amount_band",
        "account_history",
        "training_overlap",
    }
    assert set(result.drift.index) == {*result.features, "score"}
    assert result.drift["psi"].ge(0).all()
    # The default config asks for bootstrap intervals of the test metrics
    intervals = result.intervals
    assert intervals.loc["pr_auc", "estimate"] == pytest.approx(result.test["pr_auc"])
    assert (intervals["lower"] <= intervals["upper"]).all()
    # Resampling the test steps alone repeats the fixed-threshold intervals
    choice = result.threshold_uncertainty
    fixed = choice[choice["source"] == "test"].set_index("quantity")
    for metric in ("recall", "precision", "normalized_cost"):
        assert fixed.loc[metric, "lower"] == intervals.loc[metric, "lower"]
        assert fixed.loc[metric, "upper"] == intervals.loc[metric, "upper"]
    shift = result.prior_shift
    assert shift["observed_rate"] == pytest.approx(result.test["prevalence"])
    assert 0 < shift["em_prior"] < 1
    assert shift["em_converged"]
    adaptation = result.threshold_adaptation
    assert adaptation.loc["validation_threshold", "cost_change"] == 0
    assert adaptation.loc["bayes_em_prior", "assumed_prior"] == pytest.approx(
        shift["em_prior"]
    )
    # The default config audits unflagged test rows to estimate recall
    audit = result.audit
    assert audit["allocation"] == "neyman"
    assert audit["observed_recall"] == pytest.approx(result.test["decision_recall"])
    assert audit["recall_lower"] <= audit["recall_estimate"] <= audit["recall_upper"]
    # Synthetic events have two rows, so event recall lies between row recall
    # and twice row recall
    events = result.event_level
    row_recall = result.test["decision_recall"]
    assert events["events"] == result.splits.loc["test", "positives"] // 2
    assert row_recall <= events["event_recall"] <= min(1.0, 2 * row_recall)
    assert 0 <= events["amount_recall"] <= 1
    ranking = result.account_ranking
    assert 0 < ranking["mule_accounts"] < ranking["accounts"]
    for aggregation in ("max", "mean", "noisy_or", "propagated"):
        # No ranking does worse than the worst order, which sits near the share
        values = ranking[aggregation]
        assert 0 < values["pr_auc"] <= 1
        assert values["pr_auc_lower"] <= values["pr_auc"] <= values["pr_auc_upper"]
    assert "difference_from_max" not in ranking["max"]
    # The default configuration evaluates the propagated score at two more decays
    assert list(ranking["decay_grid"]) == ["0", "0.5", "0.8", "0.95"]
    assert ranking["decay_grid"]["0"]["pr_auc"] == pytest.approx(
        ranking["max"]["pr_auc"]
    )
    warm = ranking["warm_start"]
    assert list(warm) == list(ranking["decay_grid"])
    # Nothing is carried at a decay of 0, so both starts give the maximum
    assert warm["0"]["warm_pr_auc"] == pytest.approx(ranking["max"]["pr_auc"])
    assert warm["0"]["carried_accounts"] == 0
    assert warm["0.8"]["cold_pr_auc"] == pytest.approx(ranking["propagated"]["pr_auc"])
    assert ranking["mean"]["difference_lower"] <= ranking["mean"]["difference_upper"]
    groups = result.new_accounts
    cells = result.segments.set_index(["dimension", "segment"])
    overlap = cells.loc["training_overlap"]
    unseen = overlap.reindex(["none", "orig_only"])
    assert groups["new"]["rows"] == unseen["n"].sum()
    assert groups["new"]["frauds"] == unseen["positives"].sum()
    totals = {k: groups["new"][k] + groups["seen"][k] for k in ("rows", "events")}
    assert totals == {"rows": overall["n"], "events": events["events"]}
    difference = groups["recall_difference"]
    assert difference["lower"] <= difference["upper"]


def test_audit_of_a_small_sample(config_path: Path, tmp_path: Path) -> None:
    raw = yaml.safe_load(config_path.read_text())
    raw["evaluation"]["audit_sample_size"] = 40
    raw["evaluation"]["audit_strata"] = 2
    raw["evaluation"]["audit_target_half_width"] = 0.1
    path = tmp_path / "audit.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_config(path)
    df = generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=100, seed=5)
    result = run_training(df, config)
    assert result.audit["audit_size"] == 40
    assert result.audit["strata"] == 2
    assert result.audit["audit_frauds"] <= result.audit["observed_missed_frauds"]
    paths = save_artifacts(result, config, tmp_path / "out", synthetic=True)
    metrics = json.loads(paths["metrics"].read_text())
    assert metrics["audit"]["audit_size"] == 40
    assert metrics["audit"]["target_half_width"] == 0.1
    planned = metrics["audit"]["planned_audit_size"]
    assert np.isnan(planned) or 4 <= planned <= result.audit["unflagged"]

    raw["evaluation"]["audit_sample_size"] = None
    path.write_text(yaml.safe_dump(raw))
    assert run_training(df, load_config(path)).audit is None


def test_save_artifacts(config_path: Path, tmp_path: Path) -> None:
    config = load_config(config_path)
    df = generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=100, seed=5)
    result = run_training(df, config)
    paths = save_artifacts(result, config, tmp_path / "out", synthetic=True)

    metrics = json.loads(paths["metrics"].read_text())
    assert metrics["synthetic_data"] is True
    assert metrics["model"] == "xgboost"
    assert metrics["test"]["pr_auc"] == pytest.approx(result.test["pr_auc"])
    assert metrics["prior_shift"]["em_prior"] == pytest.approx(
        result.prior_shift["em_prior"]
    )
    assert json.loads(paths["features"].read_text()) == result.features
    segments = pd.read_csv(paths["segments"])
    assert len(segments) == len(result.segments)
    drift = pd.read_csv(paths["drift"], index_col="variable")
    assert list(drift.index) == list(result.drift.index)
    intervals = pd.read_csv(paths["intervals"], index_col="metric")
    assert list(intervals.index) == list(result.intervals.index)
    assert paths["threshold_uncertainty"].is_file()
    adaptation = pd.read_csv(paths["threshold_adaptation"], index_col="policy")
    pd.testing.assert_frame_equal(adaptation, result.threshold_adaptation)
    figures = sorted(f.name for f in paths["figures"].iterdir())
    assert figures == ["cost_curve.png", "precision_recall.png", "reliability.png"]
    curve = metrics["cost_curve"]
    assert curve["threshold_nec"] == pytest.approx(result.cost_curve["threshold_nec"])
    assert curve["envelope_nec"] <= curve["threshold_nec"]

    with paths["model"].open("rb") as fh:
        model = pickle.load(fh)
    X = build_features(df.head(200), config.features)[result.features]
    np.testing.assert_allclose(model.predict_scores(X), result.model.predict_scores(X))

    artifact = load_artifact(paths["artifact"])
    assert artifact.schema.names == result.features
    assert artifact.threshold == pytest.approx(result.threshold.threshold)
    assert artifact.metadata["synthetic_data"] is True
    np.testing.assert_allclose(artifact.score(X), result.model.predict_scores(X))


def test_capacity_policy_recorded(config_path: Path, tmp_path: Path) -> None:
    raw = yaml.safe_load(config_path.read_text())
    raw["evaluation"]["review_capacity"] = 3
    raw["evaluation"]["joint_choice_resamples"] = 20
    path = tmp_path / "capacity.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_config(path)
    df = generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=100, seed=5)
    result = run_training(df, config)
    capacity = result.capacity
    assert capacity["budget"] == 3
    assert 0 <= capacity["k"] <= 3
    assert capacity["test"]["alerts_per_step"] <= capacity["k"]
    queue = capacity["queue"]
    assert queue["capacity"] == 3
    assert queue["reviewed"] + queue["unreviewed"] == queue["alerts"]
    paths = save_artifacts(result, config, tmp_path / "out", synthetic=True)
    metrics = json.loads(paths["metrics"].read_text())
    assert metrics["capacity"]["k"] == capacity["k"]
    # The default config compares the flat budget with an alert-matched profile
    profiles = {row["profile"]: row for row in metrics["capacity"]["profiles"]}
    assert set(profiles) <= {"flat", "alert_matched"}
    assert profiles["flat"]["mean_backlog"] == pytest.approx(queue["mean_backlog"])
    assert {row["daily_budget"] for row in profiles.values()} == {72}
    orders = {row["order"]: row for row in metrics["capacity"]["review_orders"]}
    assert set(orders) == {"arrival", "score", "expected_loss"}
    assert orders["arrival"]["mean_delay"] == pytest.approx(queue["mean_delay"])
    bounds = {row["order"]: row for row in metrics["capacity"]["waiting_bounds"]}
    assert set(bounds) == {"arrival", "max_wait_6", "max_wait_24", "expected_loss"}
    assert bounds["expected_loss"] == orders["expected_loss"]
    # The default config draws random review times without type dependence
    times = {row["review_time"]: row for row in metrics["capacity"]["review_times"]}
    assert set(times) == {"equal", "random"}
    assert times["equal"]["mean_delay"] == pytest.approx(queue["mean_delay"])
    assert times["equal"]["mean_delay_lower"] is None
    teams = {row["reviewers"]: row for row in metrics["capacity"]["team_sizes"]}
    assert set(teams) == {1, 2, 4}
    assert teams[1]["delay_vs_single"] == 0
    assert teams[1]["mean_delay"] == pytest.approx(times["random"]["mean_delay"])
    chosen = {
        (row["order"], row["rule"], row["fold"]): row
        for row in metrics["capacity"]["queue_thresholds"]
    }
    assert len(chosen) == 8
    reference = chosen["arrival", "unconstrained", "test"]
    assert reference["threshold"] == pytest.approx(result.threshold.threshold)
    assert reference["misclassification_cost"] == pytest.approx(
        result.test["decision_cost"]
    )
    grid = metrics["capacity"]["queue_sensitivity"]
    assert len(grid) == 2 * 3
    cell = next(row for row in grid if row["amount_step_cost"] == 1e-6)
    aware = chosen["arrival", "queue_aware", "test"]
    assert cell["test_total_cost"] == pytest.approx(aware["total_cost"])
    joint_grid = metrics["capacity"]["joint_sensitivity"]
    assert len(joint_grid) == 3
    for row in joint_grid:
        assert row["validation_total_cost"] <= row["reference_validation_total_cost"]
    joint = metrics["capacity"]["joint_policy"]
    # Arrival order, then score and expected loss with no bound, 24, and 6 steps
    assert len(joint["candidates"]) == 7
    assert joint["policies"][0]["total_cost"] == pytest.approx(
        chosen["arrival", "unconstrained", "validation"]["total_cost"]
    )
    # The test fold spans fewer than two days
    assert joint["test_difference"]["n_valid"] == 0
    choice = metrics["capacity"]["joint_choice"]
    assert 0 < choice["replicates"] <= 20
    assert sum(row["share"] for row in choice["choices"]) == pytest.approx(1.0)
    assert choice["test_difference"]["validation"]["estimate"] == pytest.approx(
        joint["test_difference"]["estimate"]
    )
    configured = next(row for row in joint_grid if row["amount_step_cost"] == 1e-6)
    assert configured["test_difference"] == pytest.approx(
        joint["test_difference"]["estimate"]
    )

    raw["evaluation"]["review_capacity_profile"] = [1.0] * 12 + [3.0] * 12
    path.write_text(yaml.safe_dump(raw))
    raw["evaluation"]["review_time_by_type"] = {"TRANSFER": 2.0}
    path.write_text(yaml.safe_dump(raw))
    capacity = run_training(df, load_config(path)).capacity
    assert [row["profile"] for row in capacity["profiles"]] == ["flat", "operator"]
    assert [row["order"] for row in capacity["review_orders"]] == [
        "arrival",
        "score",
        "expected_loss",
        "loss_rate",
    ]


def test_missing_data_file_reports_instructions(config_path: Path) -> None:
    config = load_config(config_path)
    with pytest.raises(FileNotFoundError, match=r"data/README\.md"):
        load_dataset(config)


def test_cli_train_with_synthetic_rows(config_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "cli_out"
    code = cli.main(
        [
            "train",
            "--config",
            str(config_path),
            "--output",
            str(out),
            "--synthetic-rows",
            "20000",
        ]
    )
    assert code == 0
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["synthetic_data"] is True
    assert np.isfinite(metrics["validation"]["pr_auc"])
    assert (out / "model.pkl").stat().st_size > 0


def test_cli_train_stores_account_state(config_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "cli_state"
    args = ["train", "--config", str(config_path), "--output", str(out)]
    assert cli.main([*args, "--synthetic-rows", "20000", "--account-state"]) == 0
    artifact = load_artifact(out / "artifact")
    assert artifact.state is not None
    assert artifact.state.n_accounts > 0
    assert artifact.state.config == artifact.schema.feature_config


def test_cli_requires_command() -> None:
    with pytest.raises(SystemExit):
        cli.main([])

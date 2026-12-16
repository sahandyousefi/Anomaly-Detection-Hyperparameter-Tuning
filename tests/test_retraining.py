import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import EvaluationConfig, ResamplingConfig
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.retraining import (
    DRIFT,
    STATIC,
    RetrainingResult,
    RetrainingSettings,
    policy_cost_intervals,
    retraining_origins,
    simulate_retraining,
    summarize_retraining,
)
from fraud_detection.features.build import build_features, feature_columns

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}
SETTINGS = RetrainingSettings(
    horizon_steps=48, window_steps=12, validation_steps=24, cadences=(0, 12, 24)
)


@pytest.fixture(scope="module")
def feature_table() -> pd.DataFrame:
    df = generate_paysim_like(n_rows=8_000, fraud_rate=0.02, n_steps=120, seed=6)
    return build_features(df)


def _run(
    table: pd.DataFrame, settings: RetrainingSettings = SETTINGS
) -> RetrainingResult:
    return simulate_retraining(
        table,
        feature_columns(),
        "isFraud",
        "xgboost",
        PARAMS,
        EvaluationConfig(cost_false_negative=25.0),
        ResamplingConfig(method="class_weight"),
        settings,
        seed=2,
    )


def _simulate(
    table: pd.DataFrame, settings: RetrainingSettings = SETTINGS
) -> pd.DataFrame:
    return _run(table, settings).windows


@pytest.fixture(scope="module")
def result(feature_table: pd.DataFrame) -> RetrainingResult:
    return _run(feature_table)


@pytest.fixture(scope="module")
def results(result: RetrainingResult) -> pd.DataFrame:
    return result.windows


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"horizon_steps": 0}, "positive"),
        ({"horizon_steps": 50, "window_steps": 12}, "divide"),
        ({"cadences": ()}, "At least one"),
        ({"cadences": (0, 18)}, "Cadence 18"),
        ({"cadences": (-24,)}, "Cadence -24"),
        ({"drift_threshold": 0.0}, "drift_threshold"),
        ({"drift_delta": -1.0}, "drift_delta"),
        ({"label_delay_steps": -1}, "label_delay_steps"),
    ],
)
def test_invalid_settings_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RetrainingSettings(**kwargs)


def test_retraining_origins() -> None:
    assert retraining_origins(73, 120, STATIC) == [73]
    assert retraining_origins(73, 120, 12) == [73, 85, 97, 109]
    assert retraining_origins(73, 120, 24) == [73, 97]


def test_policies_cover_every_window(results: pd.DataFrame) -> None:
    assert len(results) == 3 * 4
    for _, policy in results.groupby("cadence"):
        assert policy["window_start"].tolist() == [73, 85, 97, 109]
        assert policy["window_end"].tolist() == [84, 96, 108, 120]
    static = results[results["cadence"] == STATIC]
    assert static["model_origin"].eq(73).all()
    assert static["model_age"].tolist() == [0, 12, 24, 36]
    assert results.loc[results["cadence"] == 12, "model_age"].eq(0).all()
    assert results.loc[results["cadence"] == 24, "model_age"].tolist() == [0, 12, 0, 12]


def test_same_model_gives_same_window_result(results: pd.DataFrame) -> None:
    keyed = results.set_index(["cadence", "window_start"])
    columns = ["threshold", "pr_auc", "cost", "tp", "fp", "fn"]
    pd.testing.assert_series_equal(
        keyed.loc[(STATIC, 85), columns],
        keyed.loc[(24, 85), columns],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        keyed.loc[(12, 97), columns],
        keyed.loc[(24, 97), columns],
        check_names=False,
    )


def test_window_counts_match_the_log(
    feature_table: pd.DataFrame, results: pd.DataFrame
) -> None:
    horizon = feature_table[feature_table["step"] >= 73]
    for _, policy in results.groupby("cadence"):
        assert policy["test_rows"].sum() == len(horizon)
        assert policy["test_positives"].sum() == horizon["isFraud"].sum()
        assert (policy["tp"] + policy["fn"] == policy["test_positives"]).all()
    expected = 25.0 * results["fn"] + results["fp"]
    np.testing.assert_allclose(results["cost"], expected)


def test_summary_pools_the_windows(results: pd.DataFrame) -> None:
    summary = summarize_retraining(results)
    assert summary["refits"].to_dict() == {0: 1, 12: 4, 24: 2}
    assert summary.loc[STATIC, "cost_vs_static"] == 0.0
    for cadence, policy in results.groupby("cadence"):
        row = summary.loc[cadence]
        assert row["total_cost"] == pytest.approx(policy["cost"].sum())
        assert row["cost_vs_static"] == pytest.approx(
            row["total_cost"] - summary.loc[STATIC, "total_cost"]
        )
        assert row["recall"] == pytest.approx(
            policy["tp"].sum() / policy["test_positives"].sum()
        )


def test_step_costs_add_up_to_the_window_costs(result: RetrainingResult) -> None:
    costs = result.step_costs
    assert costs.index.tolist() == list(range(73, 121))
    for row in result.windows.itertuples():
        window = costs.loc[row.window_start : row.window_end, row.cadence]
        assert window.sum() == pytest.approx(row.cost)


def test_cost_intervals_resample_steps_in_pairs() -> None:
    rng = np.random.default_rng(0)
    static = rng.poisson(5, 60).astype(float)
    costs = pd.DataFrame(
        {STATIC: static, 24: static - 1.0, 48: rng.permutation(static)},
        index=range(60),
    )
    table = policy_cost_intervals(costs, n_resamples=400, seed=1)
    assert table.index.tolist() == [24, 48]
    # A constant saving per step has no sampling variation once paired
    constant = table.loc[24]
    assert constant["cost_vs_static"] == -60.0
    assert constant["cost_vs_static_lower"] == constant["cost_vs_static_upper"] == -60.0
    assert constant["share_not_cheaper"] == 0.0
    # Reordering the same costs leaves the total unchanged
    assert table.loc[48, "cost_vs_static"] == 0.0
    assert table.loc[48, "cost_vs_static_lower"] < 0
    assert table.loc[48, "cost_vs_static_upper"] > 0


def test_cost_interval_width_matches_the_standard_error() -> None:
    rng = np.random.default_rng(3)
    gain = rng.normal(-0.2, 1.0, 400)
    costs = pd.DataFrame({STATIC: np.zeros(400), 24: gain})
    row = policy_cost_intervals(costs, n_resamples=4_000, seed=2).loc[24]
    half_width = (row["cost_vs_static_upper"] - row["cost_vs_static_lower"]) / 2
    assert half_width == pytest.approx(1.96 * gain.std() * np.sqrt(400), rel=0.06)


def test_cost_intervals_need_the_static_policy(result: RetrainingResult) -> None:
    with pytest.raises(ValueError, match="static"):
        policy_cost_intervals(result.step_costs.drop(columns=STATIC))
    with pytest.raises(ValueError, match="confidence"):
        policy_cost_intervals(result.step_costs, confidence=0.0)


def test_summary_carries_the_intervals(result: RetrainingResult) -> None:
    intervals = policy_cost_intervals(result.step_costs, n_resamples=50)
    summary = summarize_retraining(result.windows, intervals)
    assert np.isnan(summary.loc[STATIC, "cost_vs_static_lower"])
    for cadence in (12, 24):
        row = summary.loc[cadence]
        assert row["cost_vs_static"] == pytest.approx(
            intervals.loc[cadence, "cost_vs_static"]
        )
        assert row["cost_vs_static_lower"] <= row["cost_vs_static_upper"]


def test_summary_without_static_policy(results: pd.DataFrame) -> None:
    summary = summarize_retraining(results[results["cadence"] != STATIC])
    assert summary["cost_vs_static"].isna().all()


def _drift_policy(table: pd.DataFrame, delta: float, threshold: float) -> pd.DataFrame:
    settings = RetrainingSettings(
        horizon_steps=48,
        window_steps=12,
        validation_steps=24,
        cadences=(STATIC, DRIFT),
        drift_delta=delta,
        drift_threshold=threshold,
    )
    return _simulate(table, settings)


def test_scheduled_policies_never_alarm(results: pd.DataFrame) -> None:
    assert not results["drift_alarm"].any()


def test_drift_policy_without_alarm_matches_static(
    feature_table: pd.DataFrame,
) -> None:
    results = _drift_policy(feature_table, delta=0.5, threshold=1e9)
    drift = results[results["cadence"] == DRIFT].set_index("window_start")
    static = results[results["cadence"] == STATIC].set_index("window_start")
    assert not drift["drift_alarm"].any()
    columns = ["model_origin", "threshold", "pr_auc", "cost", "tp", "fp", "fn"]
    pd.testing.assert_frame_equal(drift[columns], static[columns])


def test_drift_policy_refits_only_after_an_alarm(
    feature_table: pd.DataFrame,
) -> None:
    table = feature_table.copy()
    # Inflate amounts in the second half of the horizon to move the scores
    late = table["step"] >= 97
    table.loc[late, "amount"] *= 20.0
    drift = _drift_policy(table, delta=0.0, threshold=0.5)
    drift = drift[drift["cadence"] == DRIFT].reset_index(drop=True)
    assert drift["drift_alarm"].any()
    assert drift["model_origin"].nunique() > 1
    origins = drift["model_origin"].to_numpy()
    for i in range(1, len(drift)):
        if origins[i] != origins[i - 1]:
            assert drift.loc[i - 1, "drift_alarm"]
            assert origins[i] == drift.loc[i, "window_start"]


def test_failed_refit_keeps_the_model_in_force(feature_table: pd.DataFrame) -> None:
    table = feature_table.copy()
    # No fraud in the validation period of the refit at step 97
    table.loc[table["step"].between(73, 96), "isFraud"] = 0
    results = _simulate(
        table,
        RetrainingSettings(
            horizon_steps=36, window_steps=12, validation_steps=24, cadences=(12,)
        ),
    )
    assert results["model_origin"].tolist() == [85, 85, 109]


def test_empty_window_has_zero_cost(feature_table: pd.DataFrame) -> None:
    table = feature_table[~feature_table["step"].between(97, 108)]
    results = _simulate(table)
    empty = results[results["window_start"] == 97]
    assert empty["test_rows"].eq(0).all()
    assert empty["cost"].eq(0).all()
    assert empty["pr_auc"].isna().all()


def test_short_history_rejected(feature_table: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="training steps before the horizon"):
        _simulate(
            feature_table,
            RetrainingSettings(horizon_steps=96, window_steps=12, validation_steps=24),
        )


def test_delayed_refit_uses_matured_labels_only(
    feature_table: pd.DataFrame, results: pd.DataFrame
) -> None:
    delayed = _simulate(
        feature_table,
        RetrainingSettings(
            horizon_steps=36,
            window_steps=12,
            validation_steps=24,
            cadences=(12,),
            label_delay_steps=12,
        ),
    ).set_index("window_start")
    current = results[results["cadence"] == STATIC].set_index("window_start")
    # A refit at step 85 with 12 steps of delay sees the data of a refit at 73
    columns = ["threshold", "pr_auc", "cost", "tp", "fp", "fn"]
    pd.testing.assert_series_equal(
        delayed.loc[85, columns], current.loc[85, columns], check_names=False
    )
    assert delayed.loc[85, "model_origin"] == 85


def test_label_delay_shortens_the_history(feature_table: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="leave 12 training steps"):
        _simulate(
            feature_table,
            RetrainingSettings(
                horizon_steps=48,
                window_steps=12,
                validation_steps=24,
                label_delay_steps=36,
            ),
        )


def test_unfittable_start_rejected(feature_table: pd.DataFrame) -> None:
    table = feature_table.assign(isFraud=0)
    with pytest.raises(ValueError, match="cannot be fitted"):
        _simulate(table)


def test_cli_retraining_with_synthetic_rows(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["resampling"] = {"method": "class_weight", "sampling_strategy": 0.1}
    raw["monitoring"] = {"ph_delta": 0.25, "ph_threshold": 7.0}
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    out = tmp_path / "retraining"

    code = cli.main(
        [
            "retraining",
            "--config",
            str(config_path),
            "--output",
            str(out),
            "--synthetic-rows",
            "20000",
            "--cadences",
            "0",
            "96",
            "--horizon-steps",
            "192",
            "--window-steps",
            "96",
            "--validation-steps",
            "192",
            "--label-delay",
            "24",
            "--ph-threshold",
            "6.0",
        ]
    )
    assert code == 0
    results = pd.read_csv(out / "retraining.csv")
    assert len(results) == 4
    summary = pd.read_csv(out / "retraining_summary.csv", index_col="cadence")
    assert summary.loc[0, "refits"] == 1
    assert summary.loc[96, "cost_vs_static_lower"] <= summary.loc[96, "cost_vs_static"]
    step_costs = pd.read_csv(out / "retraining_step_costs.csv", index_col="step")
    assert len(step_costs) == 192
    assert (out / "retraining.md").read_text().startswith("## Policies")
    run = json.loads((out / "retraining_run.json").read_text())
    assert run["synthetic_data"] is True
    assert run["settings"]["cadences"] == [0, 96]
    assert run["settings"]["label_delay_steps"] == 24
    assert run["settings"]["drift_delta"] == 0.25
    assert run["settings"]["drift_threshold"] == 6.0

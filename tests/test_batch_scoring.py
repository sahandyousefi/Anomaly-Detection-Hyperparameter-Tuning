import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection import cli
from fraud_detection.config import (
    EvaluationConfig,
    ModelConfig,
    ResamplingConfig,
    load_config,
)
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.serving.artifact import ModelArtifact, save_artifact
from fraud_detection.serving.batch import (
    batch_summary,
    offline_metrics,
    score_log,
    window_mask,
)
from fraud_detection.train import run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def artifact() -> ModelArtifact:
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(
        config,
        model=ModelConfig("xgboost", {"n_estimators": 30, "max_depth": 3, "n_jobs": 1}),
        resampling=ResamplingConfig(method="class_weight"),
    )
    df = generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=100, seed=5)
    result = run_training(df, config)
    return ModelArtifact(
        result.model,
        result.schema,
        result.threshold.threshold,
        {"model": "xgboost"},
    )


@pytest.fixture(scope="module")
def log() -> pd.DataFrame:
    return generate_paysim_like(n_rows=2_000, fraud_rate=0.03, n_steps=60, seed=11)


def test_window_mask_is_closed_interval() -> None:
    steps = pd.Series([1, 2, 3, 4, 5])
    assert window_mask(steps, 2, 4).tolist() == [False, True, True, True, False]
    assert window_mask(steps).all()
    with pytest.raises(ValueError, match="start_step"):
        window_mask(steps, 4, 2)


def test_scores_match_direct_model_call(artifact, log) -> None:
    scored = score_log(artifact, log)
    expected = artifact.model.predict_scores(artifact.build_features(log))
    assert len(scored) == len(log)
    assert scored.index.equals(log.index)
    np.testing.assert_allclose(scored["score"].to_numpy(), expected)
    assert (scored["flagged"] == (scored["score"] >= artifact.threshold)).all()
    assert "isFraud" in scored.columns


def test_window_keeps_history_for_account_features(artifact, log) -> None:
    start = 31
    full = score_log(artifact, log)
    window = score_log(artifact, log, start_step=start)
    assert window["step"].min() >= start
    # Rows before the window still feed the point-in-time aggregates
    np.testing.assert_allclose(
        window["score"].to_numpy(), full.loc[window.index, "score"].to_numpy()
    )


def test_reasons_only_for_flagged_rows(artifact, log) -> None:
    lowered = replace(
        artifact, threshold=float(np.quantile(score_log(artifact, log)["score"], 0.95))
    )
    scored = score_log(lowered, log, max_reasons=2)
    assert {"reason_1_code", "reason_2", "reason_2_contribution"} <= set(scored)
    flagged = scored["flagged"]
    assert flagged.any()
    assert scored.loc[flagged, "reason_1_code"].notna().all()
    assert scored.loc[~flagged, "reason_1_code"].isna().all()


def test_offline_metrics_use_configured_costs(artifact, log) -> None:
    scored = score_log(artifact, log)
    costs = EvaluationConfig(cost_false_positive=2.0, cost_false_negative=10.0)
    metrics = offline_metrics(scored, costs)
    assert 0 <= metrics["pr_auc"] <= 1
    expected = 10.0 * metrics["decision_fn"] + 2.0 * metrics["decision_fp"]
    assert metrics["decision_cost"] == pytest.approx(expected)


def test_single_class_batch_skips_ranking_metrics(artifact, log) -> None:
    scored = score_log(artifact, log)
    scored = scored[scored["isFraud"] == 0]
    metrics = offline_metrics(scored, EvaluationConfig())
    assert "pr_auc" not in metrics
    assert metrics["decision_tp"] == 0


def test_summary_counts_alerts(artifact, log) -> None:
    scored = score_log(artifact, log, start_step=10, end_step=20)
    summary = batch_summary(artifact, scored)
    assert summary["transactions"] == len(scored)
    assert summary["alerts"] == int(scored["flagged"].sum())
    assert 10 <= summary["first_step"] <= summary["last_step"] <= 20
    assert summary["labelled"] is True


def test_score_command(tmp_path: Path, artifact, log) -> None:
    save_artifact(artifact, tmp_path / "artifact")
    log.to_csv(tmp_path / "log.csv", index=False)
    output = tmp_path / "scoring"
    code = cli.main(
        [
            "score",
            "--artifact",
            str(tmp_path / "artifact"),
            "--input",
            str(tmp_path / "log.csv"),
            "--output",
            str(output),
            "--config",
            str(REPO_ROOT / "configs" / "default.yaml"),
            "--start-step",
            "40",
        ]
    )
    assert code == 0
    scores = pd.read_csv(output / "scores.csv")
    assert scores["step"].min() >= 40
    assert len(scores) == int((log["step"] >= 40).sum())
    summary = json.loads((output / "summary.json").read_text())
    assert summary["transactions"] == len(scores)
    metrics = json.loads((output / "metrics.json").read_text())
    assert "decision_cost" in metrics


def test_unlabelled_input_writes_no_metrics(tmp_path: Path, artifact, log) -> None:
    save_artifact(artifact, tmp_path / "artifact")
    log.drop(columns=["isFraud", "isFlaggedFraud"]).to_csv(
        tmp_path / "log.csv", index=False
    )
    code = cli.main(
        [
            "score",
            "--artifact",
            str(tmp_path / "artifact"),
            "--input",
            str(tmp_path / "log.csv"),
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    assert not (tmp_path / "out" / "metrics.json").exists()
    assert "isFraud" not in pd.read_csv(tmp_path / "out" / "scores.csv").columns

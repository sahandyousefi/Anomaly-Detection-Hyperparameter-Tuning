import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import EvaluationConfig, ResamplingConfig, SplitConfig
from fraud_detection.data.split import time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.cost_sensitive import (
    ARMS,
    compare_cost_handling,
    paired_cost_difference,
    row_costs,
)
from fraud_detection.evaluation.metrics import amount_cost_report
from fraud_detection.features.build import build_features, feature_columns

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}


def test_row_costs_sum_to_the_amount_cost():
    y = np.array([1, 1, 0, 0, 1])
    flagged = np.array([1, 0, 1, 0, 0])
    amounts = np.array([500.0, 300.0, 20.0, 40.0, 70.0])
    costs = row_costs(y, flagged, amounts, review_cost=10.0)
    np.testing.assert_allclose(costs, [10.0, 300.0, 10.0, 0.0, 70.0])
    report = amount_cost_report(y, flagged, amounts, review_cost=10.0)
    assert costs.sum() == pytest.approx(report["amount_cost"])


def test_paired_difference_of_identical_rules_is_zero():
    costs = np.array([1.0, 5.0, 0.0, 2.0])
    interval, share = paired_cost_difference(costs, costs, [1, 1, 2, 3], 200)
    assert interval.estimate == 0.0
    assert interval.lower == interval.upper == 0.0
    assert share == 1.0


def test_paired_difference_resamples_whole_steps():
    a = np.array([3.0, 1.0, 4.0, 0.0])
    b = np.array([1.0, 1.0, 1.0, 1.0])
    interval, _ = paired_cost_difference(a, b, [1, 1, 2, 2], 500, seed=3)
    assert interval.estimate == pytest.approx(4.0)
    # Step differences are 2 and 2, so every replicate equals the estimate
    assert interval.lower == pytest.approx(4.0)
    assert interval.upper == pytest.approx(4.0)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        row_costs([1, 0], [1], [1.0, 2.0], 1.0)
    with pytest.raises(ValueError):
        paired_cost_difference([1.0, 2.0], [1.0, 2.0], [1, 2, 3])


@pytest.fixture(scope="module")
def split():
    df = generate_paysim_like(n_rows=8_000, fraud_rate=0.02, n_steps=120, seed=8)
    return time_split(build_features(df), SplitConfig(0.7, 0.15, 0.15))


def test_compare_cost_handling(split):
    evaluation = EvaluationConfig(review_cost=100.0, bootstrap_resamples=100)
    result = compare_cost_handling(
        split,
        feature_columns(),
        "isFraud",
        evaluation,
        ResamplingConfig("undersample", 0.1),
        params=PARAMS,
        seed=1,
    )
    table = result.table
    assert list(table.index) == list(ARMS)
    assert table.loc["amount_weighted", "train_rows"] == len(split.train)
    assert table.loc["threshold_only", "train_rows"] < len(split.train)
    assert table["row_weights"].tolist() == [False, True]
    assert ((table["amount_recall"] >= 0) & (table["amount_recall"] <= 1)).all()
    observed = (
        table.loc["amount_weighted", "amount_cost"]
        - table.loc["threshold_only", "amount_cost"]
    )
    assert result.cost_difference.estimate == pytest.approx(observed)
    assert result.cost_difference.lower <= result.cost_difference.upper
    assert 0 <= result.share_not_negative <= 1


def test_bootstrap_can_be_disabled(split):
    result = compare_cost_handling(
        split,
        feature_columns(),
        "isFraud",
        EvaluationConfig(review_cost=100.0),
        ResamplingConfig("class_weight", 0.1),
        params=PARAMS,
    )
    assert result.cost_difference is None
    assert result.share_not_negative is None


def test_cli_writes_outputs(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["evaluation"]["bootstrap_resamples"] = 50
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "cost"
    args = ["--config", str(config), "--synthetic-rows", "8000", "--output", str(out)]
    assert cli.main(["cost-weighting", *args]) == 0
    run = json.loads((out / "cost_weighting_run.json").read_text())
    assert run["synthetic_data"] is True
    assert run["cost_difference_weighted_minus_threshold"]["n_valid"] > 0
    assert (out / "cost_weighting.md").read_text().startswith("| arm |")

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection import iterated_response as command
from fraud_detection.config import load_config
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.evasion import best_response_summary
from fraud_detection.evaluation.iterated_response import UNEDITED
from fraud_detection.evasion import evasion_from_config
from fraud_detection.iterated_response import (
    edit_budget,
    iterated_response_from_config,
)
from fraud_detection.report import evasion_section

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}
GRID = ((2, 8), (1,), (0,))


@pytest.fixture(scope="module")
def log() -> pd.DataFrame:
    return generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=60, seed=5)


@pytest.fixture(scope="module")
def config():
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    evaluation = replace(config.evaluation, bootstrap_resamples=200)
    return replace(
        config, model=replace(config.model, params=PARAMS), evaluation=evaluation
    )


@dataclass(frozen=True)
class LogAmountRule:
    """Flags transfers above the median log amount of the training frauds."""

    cutoff: float

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        large = X["log_amount"].to_numpy() >= self.cutoff
        return (large & (X["is_transfer"].to_numpy() == 1)).astype("float64")


def fit_rule(split, config, features, row_weights=None):
    train = split.train
    fraud = (train["isFraud"] == 1) & (train["is_transfer"] == 1)
    return LogAmountRule(float(train.loc[fraud, "log_amount"].median())), 0.5


def test_budget_starts_unedited_in_cost_order():
    budget = edit_budget((2, 4), (1, 2), (0, 3))
    assert budget[0] == UNEDITED
    assert len(budget) == len(set(budget)) == 3 * 2 * 2
    costs = [(m, d, s) for m, s, d in budget]
    assert costs == sorted(costs)


def test_round_zero_matches_the_best_response_strategy(log, config):
    output = iterated_response_from_config(log, config, *GRID, rounds=1)
    parts, steps, delays = GRID
    reference = evasion_from_config(
        log, config, "best-response", parts, steps=steps, delays=delays
    )
    expected = best_response_summary(reference.cheapest)["event_recall"]
    assert output.table.loc[0, "best_response_recall"] == pytest.approx(expected)
    assert output.thresholds[0] == reference.threshold
    assert output.table.loc[0, "copies"] == 0
    unedited = reference.table.loc[UNEDITED]
    assert output.table.loc[0, "clean_alerts"] == unedited["alerts"]
    assert output.table.loc[0, "clean_precision"] == pytest.approx(
        unedited["precision"]
    )


def test_rounds_report_the_difference_from_round_zero(log, config, monkeypatch):
    monkeypatch.setattr(command, "fit_on_split", fit_rule)
    output = iterated_response_from_config(log, config, *GRID, rounds=2)
    table = output.table
    assert list(table.index) == [0, 1, 2]
    assert table["copies"].is_monotonic_increasing
    assert table.loc[0, "training_events_evading"] > 0
    assert math.isnan(table.loc[0, "recall_difference"])
    later = table.loc[[1, 2]]
    assert (later["lower"] <= later["recall_difference"]).all()
    assert (later["recall_difference"] <= later["upper"]).all()
    observed = later["best_response_recall"] - table.loc[0, "best_response_recall"]
    np.testing.assert_allclose(later["recall_difference"], observed)
    assert list(output.cheapest.columns) == [0, 1, 2]


def test_controls_reach_the_refits(log, config, monkeypatch):
    weighted = []

    def fit(split, config, features, row_weights=None):
        weighted.append(row_weights is not None)
        return fit_rule(split, config, features)

    monkeypatch.setattr(command, "fit_on_split", fit)
    plain = iterated_response_from_config(log, config, *GRID, rounds=2)
    assert not any(weighted)
    weighted.clear()
    control = iterated_response_from_config(
        log, config, *GRID, rounds=2, weighted_copies=True, accumulate=False
    )
    # Round 0 has no copies to weight
    assert weighted == [False] * 4 + [True] * 8
    assert control.table.loc[2, "copies"] < plain.table.loc[2, "copies"]
    assert (control.table["clean_alerts"] >= 0).all()


def test_cli_writes_the_round_table(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["evaluation"]["bootstrap_resamples"] = 100
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "20000", "--output", str(out)]
    grid = ["--parts", "4", "--steps", "1", "--delays", "0", "--rounds", "1"]
    controls = ["--weighted-copies", "--replace-copies"]
    assert cli.main(["iterated-response", *grid, *controls, *args]) == 0
    run = json.loads((out / "iterated_response_run.json").read_text())
    assert run["settings"]["rounds"] == 1 and run["settings"]["blocks"] == 3
    assert run["settings"]["weighted_copies"] and run["settings"]["replace_copies"]
    assert run["budget"] == ["1,1,0", "4,1,0"]
    assert set(run["thresholds"]) <= {"0", "1"}
    table = pd.read_csv(out / "iterated_response.csv", index_col="round")
    assert table.index[0] == 0
    section = evasion_section(out)
    assert section is not None and "### Iterated best response" in section

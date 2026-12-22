import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import load_config
from fraud_detection.data.split import time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.augmentation import (
    COPY_PARTS,
    augment_training_fold,
    copy_row_weights,
    routed_copies,
)
from fraud_detection.evaluation.evasion import MULE_PREFIX, fraud_transfers_between
from fraud_detection.evasion import evasion_from_config
from fraud_detection.features.build import build_features
from fraud_detection.report import evasion_section
from fraud_detection.routing_augmentation import (
    INDEX_NAMES,
    RESPONSE_INDEX,
    ROUTING_MODELS,
    Routing,
    RoutingGrid,
    _grid,
    default_grid,
    routing_from_config,
    with_unrouted,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}


@pytest.fixture(scope="module")
def config():
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    return replace(
        config,
        model=replace(config.model, params=PARAMS),
        evaluation=replace(config.evaluation, bootstrap_resamples=100),
    )


@pytest.fixture(scope="module")
def log() -> pd.DataFrame:
    return generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=60, seed=5)


@pytest.fixture(scope="module")
def setup(log, config):
    def build(frame: pd.DataFrame) -> pd.DataFrame:
        return build_features(frame, config.features, config.data.time_column)

    split = time_split(build(log), config.split, config.data.time_column)
    bounds = split.boundaries
    transfers = fraud_transfers_between(log, bounds.train_start, bounds.train_end)
    return split, build, transfers


def test_copies_hold_every_hop_with_the_weight_of_one_row(log, setup):
    split, build, transfers = setup
    copies = routed_copies(log, split, build, 3, 1, 2, n_chains=2)
    hops = copies[copies["type"].astype(str) == "TRANSFER"]
    assert len(hops) == 4 * len(transfers)
    assert (hops[COPY_PARTS] == 4).all()
    assert (copies["isFraud"] == 1).all()
    # Every theft sends its amount over two hops, split between the chains
    stolen = log.loc[transfers, "amount"].sum()
    assert hops["amount"].sum() == pytest.approx(2 * stolen)
    augmented = augment_training_fold(split, copies)
    weights = copy_row_weights(split, copies)
    added = weights.loc[weights.index.difference(split.train.index)]
    assert added.sum() == pytest.approx(len(transfers) + len(copies) - len(hops))
    assert augmented.validation is split.validation
    steps = copies["step"]
    assert steps.min() >= split.boundaries.train_start
    assert steps.max() <= split.boundaries.train_end


def test_cash_outs_are_copied_only_when_their_account_changes(log, setup):
    split, build, _ = setup

    def cash_outs(n_thefts: int) -> pd.DataFrame:
        copies = routed_copies(log, split, build, n_thefts, 1)
        return copies[copies["type"].astype(str) == "CASH_OUT"]

    assert cash_outs(1).empty
    shared = cash_outs(3)
    assert len(shared) > 0
    assert (shared[COPY_PARTS] == 1).all()
    assert (shared["orig_prior_transfer_inflows"] > 0).any()


def test_unrouted_transfers_are_not_copied(log, setup):
    split, build, transfers = setup
    shared = routed_copies(log, split, build, 2, 0)
    copied = shared[shared["type"].astype(str) == "TRANSFER"]
    # The first theft of each group keeps its receiving account
    assert 0 < len(copied) <= len(transfers) // 2
    assert not copied["nameDest"].astype(str).str.startswith(MULE_PREFIX).any()
    with pytest.raises(ValueError, match="change the transfers"):
        routed_copies(log, split, build, 1, 0, n_steps=3)


@pytest.fixture(scope="module")
def output(log, config):
    return routing_from_config(log, config, Routing(thefts=3, hops=1, steps=2))


def test_grid_holds_every_setting_and_model(output):
    table = output.table
    assert tuple(table.index.names) == INDEX_NAMES
    assert len(table) == 8 * len(ROUTING_MODELS)
    assert set(output.thresholds) == set(ROUTING_MODELS)
    assert output.copies > 0
    assert table["events"].nunique() == 1
    reference = table.xs("reference", level="model")
    assert reference["recall_difference"].isna().all()
    for model in ("routed", "routed_weighted"):
        rows = table.xs(model, level="model")
        gap = rows["event_recall"] - reference["event_recall"]
        pd.testing.assert_series_equal(
            rows["recall_difference"], gap, check_names=False
        )
        assert (rows["lower"] <= rows["upper"]).all()


def test_reference_matches_the_stress_test(log, config, output):
    stress = evasion_from_config(
        log, config, "mule-network", (1, 3), steps=(1, 2), hops=(0, 1)
    )
    assert output.thresholds["reference"] == pytest.approx(stress.threshold)
    reference = output.table.xs("reference", level="model")
    for column in ("event_recall", "alerts", "pr_auc"):
        pd.testing.assert_series_equal(
            reference[column],
            stress.table[column],
            check_names=False,
            check_index=False,
            check_dtype=False,
        )


def test_default_grid_and_validation():
    grid = default_grid(Routing(thefts=4, hops=0, steps=3, chains=2))
    assert grid == RoutingGrid((1, 4), (0,), (1, 3), (1, 2))
    with pytest.raises(ValueError, match="hops"):
        RoutingGrid((1,), (-1,), (1,), (1,))
    with pytest.raises(ValueError, match="thefts"):
        RoutingGrid((), (0,), (1,), (1,))
    with pytest.raises(ValueError, match="hop_spreads"):
        RoutingGrid((1,), (0,), (1,), (1,), (-1,))
    spread = default_grid(Routing(thefts=4, hops=1, hop_spread=2))
    assert spread.hop_spreads == (0, 2)


def test_cli_writes_outputs_for_the_report(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["evaluation"]["bootstrap_resamples"] = 0
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(path), "--synthetic-rows", "30000", "--output", str(out)]
    options = ["--thefts", "4", "--hops", "1", "--steps", "2", "--grid-steps", "2"]
    options += ["--grid-chains", "1", "2"]
    assert cli.main(["routing-augmentation", *options, *args]) == 0
    run = json.loads((out / "routing_augmentation_run.json").read_text())
    assert run["synthetic_data"] is True
    assert run["settings"] == {
        "thefts": 4,
        "hops": 1,
        "steps": 2,
        "chains": 1,
        "hop_spread": 0,
    }
    assert run["grid"] == {
        "test_thefts": [1, 4],
        "test_hops": [0, 1],
        "test_steps": [2],
        "test_chains": [1, 2],
        "test_hop_spreads": [0],
    }
    table = pd.read_csv(out / "routing_augmentation.csv", index_col=[0, 1, 2, 3, 4])
    assert len(table) == 8 * len(ROUTING_MODELS)
    section = evasion_section(out)
    assert section is not None and "### Training with routed copies" in section
    assert "| test_thefts | test_hops | test_steps | test_chains | model |" in section


@pytest.fixture(scope="module")
def response_output(log, config):
    grid = RoutingGrid(thefts=(1, 3), hops=(1,), steps=(2,), chains=(1,))
    return routing_from_config(
        log, config, Routing(thefts=3, hops=1, steps=2), grid, best_response=True
    )


def test_best_response_budget_includes_the_unrouted_log(response_output):
    assert with_unrouted(RoutingGrid((3,), (2,), (3,), (2,))) == RoutingGrid(
        (3,), (0, 2), (1, 3), (1, 2)
    )
    table = response_output.table
    assert len(table) == 2 * 4 * len(ROUTING_MODELS)
    assert set(table.index.get_level_values("test_hops")) == {0, 1}


def test_best_response_is_at_most_any_single_routing(response_output):
    response, choices = response_output.response, response_output.choices
    assert tuple(response.index.names) == RESPONSE_INDEX
    assert len(response) == 2 * len(ROUTING_MODELS)
    totals = choices.groupby(level=["test_thefts", "model"])[
        ["events", "detected_events"]
    ].sum()
    pd.testing.assert_series_equal(
        totals["detected_events"],
        response["detected_events"],
        check_names=False,
        check_dtype=False,
    )
    assert (choices.loc[choices["hidden"], "detected_events"] == 0).all()
    hidden = choices.groupby(level=["test_thefts", "model"])["hidden"].sum()
    assert (hidden == response["hidden_groups"]).all()
    # Every routing of the budget is one candidate of each group
    for (q, model), row in response.iterrows():
        rows = response_output.table.xs((q, model), level=["test_thefts", "model"])
        assert row["event_recall"] <= rows["event_recall"].max() + 1e-12
    single = response.xs(1, level="test_thefts")
    assert (single["groups"] == single["events"]).all()


def test_best_response_differences_follow_the_reference(response_output):
    response = response_output.response
    for q in (1, 3):
        rows = response.xs(q, level="test_thefts")
        assert np.isnan(rows.loc["reference", "recall_difference"])
        for model in ("routed", "routed_weighted"):
            gap = (
                rows.loc[model, "event_recall"] - rows.loc["reference", "event_recall"]
            )
            assert rows.loc[model, "recall_difference"] == pytest.approx(gap)
            assert rows.loc[model, "lower"] <= rows.loc[model, "upper"]


def test_cli_writes_the_best_response(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["evaluation"]["bootstrap_resamples"] = 0
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(path), "--synthetic-rows", "30000", "--output", str(out)]
    options = ["--thefts", "4", "--hops", "1", "--grid-thefts", "4"]
    options += ["--grid-hops", "1", "--grid-steps", "1", "--best-response"]
    assert cli.main(["routing-augmentation", *options, *args]) == 0
    run = json.loads((out / "routing_best_response_run.json").read_text())
    assert run["best_response"] is True
    assert run["grid"]["test_hops"] == [0, 1]
    response = pd.read_csv(out / "routing_best_response.csv", index_col=[0, 1])
    assert len(response) == len(ROUTING_MODELS)
    groups = pd.read_csv(out / "routing_best_response_groups.csv")
    assert set(groups["hops"]) <= {0, 1}
    section = evasion_section(out)
    assert section is not None and "### Best response over routings" in section


def test_copies_with_unequal_chains_keep_the_weight_of_one_row(log, setup):
    split, build, transfers = setup
    copies = routed_copies(log, split, build, 3, 1, 2, n_chains=2, hop_spread=2)
    hops = copies[copies["type"].astype(str) == "TRANSFER"]
    weights = copy_row_weights(split, copies)
    added = weights.loc[weights.index.difference(split.train.index)]
    cash_outs = len(copies) - len(hops)
    # Hop rows add one theft each, whatever the lengths of its chains
    assert added.sum() == pytest.approx(len(transfers) + cash_outs)
    assert hops[COPY_PARTS].between(4, 8).all()
    assert hops[COPY_PARTS].nunique() > 1


def test_grid_with_spreads_adds_a_level(log, config, output):
    grid = RoutingGrid((3,), (1,), (2,), (1,), (0, 2))
    spread = routing_from_config(log, config, Routing(thefts=3, hops=1, steps=2), grid)
    table = spread.table
    assert "test_hop_spread" in table.index.names
    assert len(table) == 2 * len(ROUTING_MODELS)
    # Without a spread the test log and the reference model are those of the
    # grid without the level
    equal = table.xs(0, level="test_hop_spread").xs("reference", level="model")
    before = output.table.xs("reference", level="model").loc[(3, 1, 2, 1)]
    assert equal["event_recall"].iloc[0] == pytest.approx(before["event_recall"])
    with pytest.raises(ValueError, match="best-response"):
        routing_from_config(log, config, Routing(), grid, best_response=True)


def test_cli_parses_the_spreads():
    args = cli.build_parser().parse_args(
        ["routing-augmentation", "--hops", "1", "--hop-spread", "2"]
    )
    routing = Routing(hops=1, hop_spread=args.hop_spread)
    assert _grid(args, routing).hop_spreads == (0, 2)
    args = cli.build_parser().parse_args(
        ["routing-augmentation", "--grid-hop-spread", "1", "3"]
    )
    assert _grid(args, Routing()).hop_spreads == (1, 3)

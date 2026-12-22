import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import FeaturesConfig, SplitConfig, load_config
from fraud_detection.data.split import compute_step_boundaries, time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.account_ranking import DECAY_COLUMN_PREFIX
from fraud_detection.evaluation.evasion import (
    MULE_PREFIX,
    best_response,
    best_response_summary,
    cash_out_delays,
    chain_lengths,
    delay_cash_outs,
    dirichlet_shares,
    evaluate_with_detections,
    fraud_transfers_in,
    mule_account,
    paired_cash_outs,
    route_and_spread,
    route_through_mules,
    route_through_network,
    sequence_lengths,
    share_receiving_accounts,
    split_transfers,
    spread_and_delay,
    spread_parts,
    unchanged,
)
from fraud_detection.evaluation.events import NO_EVENT, event_detection, fraud_events
from fraud_detection.evasion import (
    FEATURE_GROUPS,
    evasion_from_config,
    feature_ablation,
    fit_on_split,
    group_settings,
    response_budget,
    window_ablation,
    without_group,
)
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.report import evasion_section

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}


@pytest.fixture(scope="module")
def log() -> pd.DataFrame:
    return generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=60, seed=5)


def _row(**overrides) -> dict:
    row = {
        "step": 1,
        "type": "TRANSFER",
        "amount": 100.0,
        "nameOrig": "C1",
        "oldbalanceOrg": 100.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C2",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "isFraud": 1,
        "isFlaggedFraud": 0,
    }
    row.update(overrides)
    return row


def test_events_pair_transfers_with_same_step_cash_outs():
    df = pd.DataFrame(
        [
            _row(),
            _row(type="CASH_OUT", nameOrig="C2", nameDest="C9"),
            _row(step=2, nameOrig="C3", nameDest="C4"),
            _row(step=3, type="CASH_OUT", nameOrig="C4", nameDest="C9"),
            _row(type="PAYMENT", nameDest="M1", isFraud=0),
        ],
        index=[10, 11, 12, 13, 14],
    )
    events = fraud_events(df)
    assert events[10] == events[11]
    # The cash-out of C4 is one step later, so it is an event of its own
    assert events[12] != events[13]
    assert events[14] == NO_EVENT
    assert sorted(events[events != NO_EVENT].unique()) == [0, 1, 2]


def test_synthetic_events_hold_one_transfer_and_one_cash_out(log):
    events = fraud_events(log)
    fraud = log[log["isFraud"] == 1]
    counts = pd.crosstab(events[fraud.index], fraud["type"])
    assert list(counts.columns) == ["CASH_OUT", "TRANSFER"]
    assert (counts == 1).all().all()
    assert len(counts) == int(log["isFraud"].sum()) // 2


def test_split_preserves_amount_and_chains_balances():
    df = pd.DataFrame(
        [
            _row(amount=1000.0, oldbalanceOrg=1500.0, newbalanceOrig=500.0),
            _row(type="PAYMENT", nameDest="M1", isFraud=0, amount=7.0),
        ]
    )
    perturbed = split_transfers(df, [0], 3)
    parts = perturbed.log[perturbed.source == 0]
    assert len(perturbed.log) == 4
    assert parts["amount"].tolist() == [333.33, 333.33, 333.34]
    assert parts["oldbalanceOrg"].tolist() == [1500.0, 1166.67, 833.34]
    assert parts["newbalanceOrig"].tolist() == [1166.67, 833.34, 500.0]
    assert (parts[["oldbalanceDest", "newbalanceDest"]] == 0).all().all()
    pd.testing.assert_series_equal(perturbed.log.iloc[3], df.iloc[1], check_names=False)


def test_cap_bounds_every_part(log):
    rows = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    perturbed = split_transfers(log, rows, 1, cap=50_000.0)
    parts = perturbed.log[perturbed.source.isin(rows)]
    assert parts["amount"].max() <= 50_000.0
    totals = parts.groupby(perturbed.source[perturbed.source.isin(rows)])["amount"]
    np.testing.assert_allclose(
        totals.sum().sort_index(), log.loc[rows, "amount"].sort_index(), atol=0.01
    )


def test_single_part_without_cap_is_unchanged(log):
    rows = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    perturbed = split_transfers(log, rows, 1)
    pd.testing.assert_frame_equal(perturbed.log, unchanged(log).log)


def test_split_rejects_invalid_requests(log):
    payment = log.index[log["type"] == "PAYMENT"][:1]
    with pytest.raises(ValueError, match="TRANSFER"):
        split_transfers(log, payment, 2)
    with pytest.raises(ValueError, match="n_parts"):
        split_transfers(log, [], 0)
    with pytest.raises(ValueError, match="cap"):
        split_transfers(log, [], 2, cap=0.0)


def test_parts_can_differ_per_transfer():
    df = pd.DataFrame(
        [
            _row(step=1, amount=600.0, oldbalanceOrg=600.0),
            _row(step=1, type="PAYMENT", nameDest="M1", isFraud=0),
            _row(step=2, amount=900.0, oldbalanceOrg=900.0),
        ]
    )
    perturbed = split_transfers(df, [0, 2], pd.Series({0: 2, 2: 3}))
    assert perturbed.source.value_counts().to_dict() == {0: 2, 1: 1, 2: 3}
    assert perturbed.log.loc[perturbed.source == 2, "amount"].tolist() == [300.0] * 3
    with pytest.raises(ValueError, match="no value"):
        split_transfers(df, [0, 2], pd.Series({0: 2}))
    with pytest.raises(ValueError, match="at least 1"):
        split_transfers(df, [0, 2], pd.Series({0: 2, 2: 0}))


def test_rows_before_the_edit_keep_their_features(log):
    bounds = compute_step_boundaries(1, 60, SplitConfig(0.7, 0.15, 0.15))
    rows = fraud_transfers_in(log, bounds)
    assert len(rows) > 0
    assert (log.loc[rows, "step"] >= bounds.test_start).all()
    perturbed = split_transfers(log, rows, 4)
    columns = feature_columns()
    before = build_features(log)
    after = build_features(perturbed.log)
    early = log["step"] < bounds.test_start
    pd.testing.assert_frame_equal(
        before.loc[early, columns].reset_index(drop=True),
        after.loc[perturbed.log["step"] < bounds.test_start, columns].reset_index(
            drop=True
        ),
    )


def test_event_detection_counts_events_once():
    events = np.array([0, 0, 0, 1, 1, NO_EVENT, 2])
    hops = ["TRANSFER", "TRANSFER", "CASH_OUT", "TRANSFER", "CASH_OUT"]
    types = np.array([*hops, "PAYMENT", "CASH_OUT"])
    decisions = np.array([0, 1, 0, 0, 0, 1, 1])
    result = event_detection(events, decisions, types)
    assert result["events"] == 3
    assert result["event_recall"] == pytest.approx(2 / 3)
    assert result["transfer_recall"] == pytest.approx(1 / 2)
    assert result["cash_out_recall"] == pytest.approx(1 / 3)


def test_cli_writes_outputs(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    assert cli.main(["evasion", "--parts", "1", "4", *args]) == 0
    run = json.loads((out / "evasion_amount_splitting_run.json").read_text())
    assert run["synthetic_data"] is True
    assert run["settings"] == {"parts": [1, 4], "cap": None}
    table = pd.read_csv(out / "evasion_amount_splitting.csv", index_col="parts")
    assert list(table.index) == [1, 4]
    # Splitting adds rows but never adds or removes fraud events
    assert table["events"].nunique() == 1
    assert table.loc[4, "fraud_rows"] > table.loc[1, "fraud_rows"]
    assert table.loc[4, "max_fraud_transfer"] < table.loc[1, "max_fraud_transfer"]
    assert (out / "evasion_amount_splitting.md").read_text().startswith("| parts |")


def test_paired_cash_outs_follow_the_selected_transfers(log):
    events = fraud_events(log)
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")][:5]
    cash_outs = paired_cash_outs(log, transfers)
    assert len(cash_outs) == 5
    assert (log.loc[cash_outs, "type"] == "CASH_OUT").all()
    assert set(events[cash_outs]) == set(events[transfers])


def test_delay_moves_only_the_selected_cash_outs(log):
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    cash_outs = paired_cash_outs(log, transfers)
    perturbed = delay_cash_outs(log, cash_outs, 5, last_step=60)
    assert perturbed.log["step"].is_monotonic_increasing
    moved = perturbed.source.isin(cash_outs)
    old = log.loc[perturbed.source[moved], "step"].to_numpy()
    np.testing.assert_array_equal(
        perturbed.log.loc[moved, "step"], np.minimum(old + 5, 60)
    )
    rest = perturbed.log.loc[~moved].sort_index()
    expected = log.loc[perturbed.source[~moved]].reset_index(drop=True)
    pd.testing.assert_frame_equal(rest.reset_index(drop=True), expected)
    pd.testing.assert_frame_equal(
        delay_cash_outs(log, cash_outs, 0).log, unchanged(log).log
    )


def test_delay_makes_the_inflow_visible_to_the_cash_out():
    cash_out = _row(type="CASH_OUT", nameOrig="C2", nameDest="C9")
    later = _row(step=4, type="PAYMENT", nameDest="M1", isFraud=0)
    df = pd.DataFrame([_row(), cash_out, later])
    network = FeaturesConfig(network_features=True)
    before = build_features(df, network)
    after = build_features(delay_cash_outs(df, [1], 2).log, network)
    assert before.loc[1, "orig_prior_transfer_inflows"] == 0
    moved = after[after["type"] == "CASH_OUT"].iloc[0]
    assert moved["step"] == 3
    assert moved["orig_prior_transfer_inflows"] == 1


def test_delay_rejects_invalid_requests(log):
    transfers = log.index[log["type"] == "TRANSFER"][:1]
    with pytest.raises(ValueError, match="CASH_OUT"):
        delay_cash_outs(log, transfers, 1)
    with pytest.raises(ValueError, match="delay"):
        delay_cash_outs(log, [], -1)


def test_unknown_strategy_is_rejected(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    with pytest.raises(ValueError, match="strategy"):
        evasion_from_config(log, config, "structuring")


def test_cli_delayed_cash_out(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    strategy = ["--strategy", "delayed-cash-out", "--delays", "0", "3", "500"]
    assert cli.main(["evasion", *strategy, *args]) == 0
    run = json.loads((out / "evasion_delayed_cash_out_run.json").read_text())
    assert run["settings"] == {"delay": [0, 3, 500]}
    # A delay longer than the test fold places every cash-out on its last step
    assert run["truncated_delays"]["500"] == run["edited_test_rows"]
    table = pd.read_csv(out / "evasion_delayed_cash_out.csv", index_col="delay")
    assert list(table.index) == [0, 3, 500]
    assert table["fraud_rows"].nunique() == 1
    assert table["events"].nunique() == 1


def test_spread_places_parts_on_consecutive_steps_ending_at_the_transfer():
    df = pd.DataFrame(
        [
            _row(step=1, type="PAYMENT", nameDest="M1", isFraud=0),
            _row(step=5, amount=800.0, oldbalanceOrg=800.0),
            _row(step=5, type="CASH_OUT", nameOrig="C2", nameDest="C9"),
        ]
    )
    perturbed = spread_parts(split_transfers(df, [1], 4), 2)
    parts = perturbed.log[perturbed.source == 1]
    assert parts["step"].tolist() == [4, 4, 5, 5]
    assert parts["amount"].sum() == pytest.approx(800.0)
    assert perturbed.log["step"].is_monotonic_increasing
    # The cash-out stays on the step of the last part
    cash_out = perturbed.log[perturbed.log["type"] == "CASH_OUT"]
    assert cash_out["step"].tolist() == [5]


def test_spread_is_capped_by_parts_and_first_step():
    df = pd.DataFrame([_row(step=3, amount=900.0, oldbalanceOrg=900.0)])
    split = split_transfers(df, [0], 3)
    assert spread_parts(split, 10).log["step"].tolist() == [3, 3, 3]
    assert spread_parts(split, 10, first_step=0).log["step"].tolist() == [1, 2, 3]
    assert spread_parts(split, 3, first_step=2).log["step"].tolist() == [2, 2, 3]
    with pytest.raises(ValueError, match="n_steps"):
        spread_parts(split, 0)


def test_steps_can_differ_per_transfer():
    df = pd.DataFrame(
        [
            _row(step=5, amount=400.0, oldbalanceOrg=400.0),
            _row(step=5, type="PAYMENT", nameDest="M1", isFraud=0),
            _row(step=6, amount=400.0, oldbalanceOrg=400.0, nameDest="C8"),
        ]
    )
    split = split_transfers(df, [0, 2], 2)
    perturbed = spread_parts(split, pd.Series({0: 1, 2: 2}), first_step=0)
    steps = perturbed.log.groupby(perturbed.source)["step"].apply(list)
    assert steps.to_dict() == {0: [5, 5], 1: [5], 2: [5, 6]}
    with pytest.raises(ValueError, match="no value"):
        spread_parts(split, pd.Series({0: 1}))


def test_one_step_spread_equals_amount_splitting(log):
    rows = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    split = split_transfers(log, rows, 4)
    spread = spread_parts(split, 1)
    pd.testing.assert_frame_equal(spread.log, split.log)
    assert spread.source.equals(split.source)


def test_spread_parts_see_earlier_parts():
    df = pd.DataFrame(
        [
            _row(step=4, amount=600.0, oldbalanceOrg=600.0),
            _row(step=6, type="PAYMENT", nameDest="M1", isFraud=0),
        ]
    )
    network = FeaturesConfig(network_features=True)
    same_step = build_features(split_transfers(df, [0], 3).log, network)
    split = split_transfers(df, [0], 3)
    spread = build_features(spread_parts(split, 3, first_step=0).log, network)
    column = "dest_prior_distinct_senders"
    assert same_step.loc[same_step["type"] == "TRANSFER", column].max() == 0
    assert spread.loc[spread["type"] == "TRANSFER", column].max() == 1


def test_cli_spread_splitting(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    strategy = ["--strategy", "spread-splitting", "--parts", "4", "--steps", "1", "3"]
    assert cli.main(["evasion", *strategy, *args]) == 0
    run = json.loads((out / "evasion_spread_splitting_run.json").read_text())
    assert run["settings"] == {"parts": [4], "steps": [1, 3], "cap": None}
    assert run["truncated_spreads"]["4,1"] == 0
    table = pd.read_csv(out / "evasion_spread_splitting.csv", index_col=[0, 1])
    assert list(table.index.names) == ["parts", "steps"]
    assert list(table.index) == [(4, 1), (4, 3)]
    assert table["fraud_rows"].nunique() == 1
    assert table["events"].nunique() == 1
    markdown = (out / "evasion_spread_splitting.md").read_text()
    assert markdown.startswith("| parts | steps |")


def test_spread_and_delay_edits_both_hops():
    df = pd.DataFrame(
        [
            _row(step=5, amount=800.0, oldbalanceOrg=800.0),
            _row(step=5, type="CASH_OUT", nameOrig="C2", nameDest="C9"),
            _row(step=9, type="PAYMENT", nameDest="M1", isFraud=0),
        ]
    )
    perturbed = spread_and_delay(df, [0], 4, 2, 3, first_step=0)
    assert perturbed.log["step"].is_monotonic_increasing
    steps = perturbed.log.groupby(perturbed.source)["step"].apply(list)
    assert steps.to_dict() == {0: [4, 4, 5, 5], 1: [8], 2: [9]}
    parts = perturbed.log[perturbed.source == 0]
    assert parts["amount"].sum() == pytest.approx(800.0)


def test_spread_and_delay_reduces_to_each_edit(log):
    bounds = compute_step_boundaries(1, 60, SplitConfig(0.7, 0.15, 0.15))
    transfers = fraud_transfers_in(log, bounds)
    start, end = bounds.test_start, bounds.test_end
    no_delay = spread_and_delay(log, transfers, 4, 2, 0, None, start, end)
    spread = spread_parts(split_transfers(log, transfers, 4), 2, start)
    pd.testing.assert_frame_equal(no_delay.log, spread.log)
    assert no_delay.source.equals(spread.source)
    one_part = spread_and_delay(log, transfers, 1, 2, 3, None, start, end)
    cash_outs = paired_cash_outs(log, transfers)
    delayed = delay_cash_outs(log, cash_outs, 3, end)
    pd.testing.assert_frame_equal(one_part.log, delayed.log)
    assert one_part.source.equals(delayed.source)


def test_combined_strategy_crosses_parts_steps_and_delays(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    combined = evasion_from_config(
        log, config, "spread-and-delay", (2, 4), steps=(1, 2), delays=(0, 2)
    )
    table = combined.table
    assert table.index.names == ["parts", "steps", "delay"]
    assert len(table) == 8
    assert table["events"].nunique() == 1
    assert set(combined.truncated) == set(table.index)
    spread = evasion_from_config(log, config, "spread-splitting", (2, 4), steps=(1, 2))
    assert combined.threshold == spread.threshold
    no_delay = table.xs(0, level="delay")
    pd.testing.assert_frame_equal(no_delay, spread.table, check_names=False)


def test_cli_spread_and_delay(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    strategy = ["--strategy", "spread-and-delay", "--parts", "4", "--steps", "2"]
    assert cli.main(["evasion", *strategy, "--delays", "0", "3", *args]) == 0
    run = json.loads((out / "evasion_spread_and_delay_run.json").read_text())
    assert run["settings"] == {
        "parts": [4],
        "steps": [2],
        "delay": [0, 3],
        "cap": None,
    }
    assert set(run["truncated_edits"]) == {"4,2,0", "4,2,3"}
    table = pd.read_csv(out / "evasion_spread_and_delay.csv", index_col=[0, 1, 2])
    assert list(table.index) == [(4, 2, 0), (4, 2, 3)]
    markdown = (out / "evasion_spread_and_delay.md").read_text()
    assert markdown.startswith("| parts | steps | delay |")


def test_window_ablation_refits_per_window_length(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    table = window_ablation(log, config, "amount-splitting", (0, 3), values=(1, 2))
    assert table.index.names == ["window_steps", "parts"]
    assert list(table.index) == [(0, 1), (0, 2), (3, 1), (3, 2)]
    assert table["threshold"].notna().all()
    assert table["events"].nunique() == 1
    with pytest.raises(ValueError, match="windows"):
        window_ablation(log, config, "amount-splitting", ())


def test_cli_window_ablation(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    options = ["--strategy", "spread-splitting", "--parts", "4", "--steps", "2"]
    assert cli.main(["evasion", *options, "--window-steps", "0", "6", *args]) == 0
    stem = out / "evasion_spread_splitting_window_ablation"
    run = json.loads(stem.with_name(stem.name + "_run.json").read_text())
    assert run["settings"]["window_steps"] == [0, 6]
    table = pd.read_csv(stem.with_suffix(".csv"), index_col=[0, 1, 2])
    assert list(table.index.names) == ["window_steps", "parts", "steps"]
    assert list(table.index) == [(0, 4, 2), (6, 4, 2)]
    assert not (out / "evasion_spread_splitting.csv").exists()


def test_fit_on_split_applies_row_weights(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    table = build_features(log, config.features)
    split = time_split(table, config.split)
    features = feature_columns(config.features)
    weights = pd.Series(1.0, index=split.train.index)
    plain = fit_on_split(split, config, features)
    unit = fit_on_split(split, config, features, weights)
    assert unit[1] == pytest.approx(plain[1])
    with pytest.raises(ValueError, match="every training row"):
        fit_on_split(split, config, features, weights.iloc[:10])
    smote = replace(config, resampling=replace(config.resampling, method="smote"))
    with pytest.raises(ValueError, match="SMOTE"):
        fit_on_split(split, smote, features, weights)


def _detections(rows: list[list[bool]], edits: list[tuple[int, int, int]]):
    return pd.DataFrame(
        rows,
        index=pd.Index(range(len(rows)), name="event"),
        columns=pd.Index(edits, tupleize_cols=False),
    )


def test_best_response_orders_by_parts_then_delay_then_steps():
    edits = [(1, 1, 0), (4, 1, 0), (2, 1, 6), (2, 4, 0)]
    detected = _detections(
        [
            [True, False, False, False],
            [True, False, True, True],
            [True, True, True, True],
            [False, False, False, False],
        ],
        edits,
    )
    cheapest = best_response(detected)
    # (2, 4, 0) is cheaper than (2, 1, 6) because the delay ranks before steps
    assert cheapest[0] == (2, 4, 0)
    assert cheapest[1] == (4, 1, 0)
    assert cheapest[2] is None
    assert cheapest[3] == (1, 1, 0)
    summary = best_response_summary(cheapest)
    assert summary["events"] == 4
    assert summary["detected_events"] == 1
    assert summary["event_recall"] == pytest.approx(0.25)
    assert list(summary["cheapest_edit"]) == [(1, 1, 0), (2, 4, 0), (4, 1, 0)]
    with pytest.raises(ValueError, match="at least one edit"):
        best_response(detected.iloc[:, :0])


def test_response_budget_adds_the_unedited_setting():
    assert response_budget((4, 2), (2,), (6, 1)) == ((1, 2, 4), (1, 2), (0, 1, 6))


def test_detections_agree_with_event_recall(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    table = build_features(log, config.features)
    split = time_split(table, config.split)
    features = feature_columns(config.features)
    model, threshold = fit_on_split(split, config, features)
    bounds = split.boundaries
    transfers = fraud_transfers_in(log, bounds)
    logs = {
        (1, 1, 0): unchanged(log),
        (4, 2, 3): spread_and_delay(
            log, transfers, 4, 2, 3, None, bounds.test_start, bounds.test_end
        ),
    }
    result, detected = evaluate_with_detections(
        model,
        threshold,
        logs,
        fraud_events(log),
        bounds,
        lambda frame: build_features(frame, config.features),
        features,
    )
    assert list(detected.columns) == list(logs)
    assert detected.index.name == "event"
    for edit in logs:
        row = result.loc[[edit]].iloc[0]
        assert detected[edit].mean() == pytest.approx(row["event_recall"])
        assert len(detected) == row["events"]


def test_best_response_strategy_bounds_every_fixed_edit(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    output = evasion_from_config(
        log, config, "best-response", (4,), steps=(2,), delays=(3,)
    )
    table = output.table
    assert table.index.names == ["parts", "steps", "delay"]
    assert (1, 1, 0) in table.index
    assert len(table) == 2 * 2 * 2
    summary = best_response_summary(output.cheapest)
    assert summary["events"] == table["events"].iloc[0]
    assert summary["event_recall"] <= table["event_recall"].min() + 1e-12
    assert table["cheapest_for"].sum() == summary["events"] - summary["detected_events"]
    reference = evasion_from_config(log, config, "amount-splitting", (1,))
    assert table.loc[(1, 1, 0), "event_recall"] == pytest.approx(
        reference.table.loc[1, "event_recall"]
    )


def test_cli_best_response(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    strategy = ["--strategy", "best-response", "--parts", "4", "--steps", "1"]
    assert cli.main(["evasion", *strategy, "--delays", "2", *args]) == 0
    run = json.loads((out / "evasion_best_response_run.json").read_text())
    assert run["settings"] == {
        "parts": [1, 4],
        "steps": [1],
        "delay": [0, 2],
        "cap": None,
    }
    summary = run["best_response"]
    assert 0 <= summary["event_recall"] <= 1
    assert set(summary["cheapest_edit"]) <= {"1,1,0", "1,1,2", "4,1,0", "4,1,2"}
    events = pd.read_csv(out / "evasion_best_response_events.csv", index_col="event")
    assert list(events.columns) == ["parts", "steps", "delay"]
    assert len(events) == summary["events"]
    assert events["parts"].isna().sum() == summary["detected_events"]
    table = pd.read_csv(out / "evasion_best_response.csv", index_col=[0, 1, 2])
    assert "cheapest_for" in table.columns


def test_cash_out_delays_follow_their_transfers(log):
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")][:6]
    delays = pd.Series(np.arange(6), index=transfers)
    per_cash_out = cash_out_delays(log, delays)
    events = fraud_events(log)
    assert per_cash_out.index.equals(paired_cash_outs(log, transfers))
    for cash_out, delay in per_cash_out.items():
        transfer = transfers[events[transfers] == events[cash_out]]
        assert delays[transfer].item() == delay
    moved = delay_cash_outs(log, per_cash_out.index, per_cash_out)
    steps = moved.log.set_axis(moved.source)["step"]
    end = int(log["step"].max())
    expected = np.minimum(log.loc[per_cash_out.index, "step"] + per_cash_out, end)
    assert steps.loc[per_cash_out.index].equals(expected.astype(steps.dtype))
    with pytest.raises(ValueError, match="at least 0"):
        delay_cash_outs(log, per_cash_out.index, per_cash_out - 10)


def test_group_settings_disable_one_group_each():
    features = FeaturesConfig(
        network_features=True,
        second_order_network=True,
        window_steps=6,
        pass_through_steps=4,
    )
    settings = group_settings(features, FEATURE_GROUPS)
    assert list(settings) == [
        "all",
        "no_balance",
        "no_network",
        "no_second_order",
        "no_window",
        "no_pass_through",
    ]
    assert settings["all"] == features
    assert not settings["no_balance"].balance_features
    assert not settings["no_network"].network_features
    assert settings["no_network"].second_order_network
    assert not settings["no_second_order"].second_order_network
    assert settings["no_window"].window_steps == 0
    assert settings["no_window"].network_features
    assert settings["no_pass_through"].pass_through_steps == 0
    assert settings["no_pass_through"].window_steps == 6
    with pytest.raises(ValueError, match="already disabled"):
        without_group(FeaturesConfig(window_steps=0), "window")
    with pytest.raises(ValueError, match="Unknown feature group"):
        without_group(features, "history")
    with pytest.raises(ValueError, match="empty"):
        group_settings(features, ())


def test_feature_ablation_refits_per_group(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    settings = group_settings(config.features, ("balance", "network"))
    table = feature_ablation(log, config, "amount-splitting", settings, values=(1, 2))
    assert table.index.names == ["features", "parts"]
    assert list(table.index.unique("features")) == ["all", "no_balance", "no_network"]
    assert table["events"].nunique() == 1
    n_features = table["n_features"].groupby(level="features").first()
    assert n_features["no_balance"] < n_features["all"]
    assert n_features["no_network"] < n_features["all"]
    full = evasion_from_config(log, config, "amount-splitting", (1, 2))
    pd.testing.assert_frame_equal(
        table.loc["all"].drop(columns=["n_features", "threshold"]),
        full.table,
        check_names=False,
    )
    with pytest.raises(ValueError, match="settings"):
        feature_ablation(log, config, "amount-splitting", {})


def test_cli_feature_ablation(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    options = ["--parts", "4", "--ablate", "network", "window", "--window-steps", "3"]
    assert cli.main(["evasion", *options, *args]) == 0
    stem = out / "evasion_amount_splitting_feature_ablation"
    run = json.loads(stem.with_name(stem.name + "_run.json").read_text())
    assert run["settings"]["ablate"] == ["network", "window"]
    assert run["settings"]["window_steps"] == 3
    assert run["features"]["all"]["window_steps"] == 3
    assert run["features"]["no_window"]["window_steps"] == 0
    assert run["features"]["no_network"]["network_features"] is False
    table = pd.read_csv(stem.with_suffix(".csv"), index_col=[0, 1])
    assert list(table.index) == [("all", 4), ("no_network", 4), ("no_window", 4)]
    assert not (out / "evasion_amount_splitting.csv").exists()
    with pytest.raises(ValueError, match="single --window-steps"):
        cli.main(["evasion", "--ablate", "window", "--window-steps", "3", "6", *args])


def test_mule_chain_routes_the_transfer_through_new_accounts():
    df = pd.DataFrame(
        [
            _row(amount=500.0, oldbalanceOrg=800.0, newbalanceOrig=300.0),
            _row(type="CASH_OUT", nameOrig="C2", nameDest="C9", amount=500.0),
            _row(type="PAYMENT", nameDest="M1", isFraud=0),
        ],
        index=[10, 11, 12],
    )
    perturbed = route_through_mules(df, [10], 2)
    hops = perturbed.log[perturbed.source == 10]
    first, second = mule_account(10, 1), mule_account(10, 2)
    assert hops["nameOrig"].tolist() == ["C1", first, second]
    assert hops["nameDest"].tolist() == [first, second, "C2"]
    assert (hops["amount"] == 500.0).all()
    assert (hops["type"] == "TRANSFER").all() and (hops["isFraud"] == 1).all()
    assert hops["oldbalanceOrg"].tolist() == [800.0, 500.0, 500.0]
    assert hops["newbalanceOrig"].tolist() == [300.0, 0.0, 0.0]
    assert hops["oldbalanceDest"].tolist() == [0.0, 0.0, 0.0]
    assert hops["newbalanceDest"].tolist() == [500.0, 500.0, 0.0]
    assert list(perturbed.source) == [10, 10, 10, 11, 12]
    rest = perturbed.log.iloc[3:].set_axis([11, 12])
    pd.testing.assert_frame_equal(rest, df.loc[[11, 12]])


def test_chain_pairing_joins_every_hop_to_one_event():
    df = pd.DataFrame(
        [
            _row(nameDest="C5"),
            _row(nameOrig="C5", nameDest="C6"),
            _row(nameOrig="C6", nameDest="C2"),
            _row(type="CASH_OUT", nameOrig="C2", nameDest="C9"),
            # A transfer onwards in a later step is not part of the chain
            _row(step=2, nameOrig="C2", nameDest="C7"),
        ]
    )
    assert fraud_events(df).tolist() == [0, 1, 2, 2, 3]
    assert fraud_events(df, chains=True).tolist() == [0, 0, 0, 0, 1]


def test_chain_events_agree_with_source_labels(log):
    # A transfer to the victim's own account makes the chain order ambiguous
    distinct = log["nameOrig"] != log["nameDest"]
    transfers = log.index[
        (log["isFraud"] == 1) & (log["type"] == "TRANSFER") & distinct
    ]
    perturbed = route_through_mules(log, transfers, 3)
    by_source = fraud_events(log).reindex(perturbed.source).to_numpy()
    by_chain = fraud_events(perturbed.log, chains=True).to_numpy()
    fraud = by_source != NO_EVENT
    assert (by_chain[~fraud] == NO_EVENT).all()
    pairs = pd.DataFrame({"source": by_source[fraud], "chain": by_chain[fraud]})
    assert pairs.groupby("source")["chain"].nunique().eq(1).all()
    assert pairs.groupby("chain")["source"].nunique().eq(1).all()
    assert len(perturbed.log) == len(log) + 3 * len(transfers)


def test_zero_hops_leave_the_log_unchanged(log):
    transfers = fraud_transfers_in(
        log, compute_step_boundaries(1, 60, SplitConfig(0.7, 0.15, 0.15))
    )
    perturbed = route_through_mules(log, transfers, 0)
    pd.testing.assert_frame_equal(perturbed.log, log.reset_index(drop=True))
    assert perturbed.source.equals(log.index)


def test_mule_chain_rejects_invalid_requests(log):
    cash_out = log.index[log["type"] == "CASH_OUT"][:1]
    with pytest.raises(ValueError, match="Only TRANSFER"):
        route_through_mules(log, cash_out, 1)
    transfer = log.index[log["type"] == "TRANSFER"][:1]
    with pytest.raises(ValueError, match="n_hops"):
        route_through_mules(log, transfer, -1)


def test_mule_chain_strategy_keeps_the_events(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    output = evasion_from_config(log, config, "mule-chain", (0, 2), steps=(1, 3))
    table = output.table
    assert table.index.names == ["hops", "steps"]
    assert list(table.index) == [(0, 1), (0, 3), (2, 1), (2, 3)]
    assert table["events"].nunique() == 1
    assert set(output.truncated) == set(table.index)
    assert output.truncated[(0, 3)] == 0
    reference = evasion_from_config(log, config, "amount-splitting", (1,))
    assert output.threshold == reference.threshold
    for s in (1, 3):
        pd.testing.assert_series_equal(
            table.loc[(0, s)], reference.table.loc[1], check_names=False
        )
    transfers = output.edited_rows
    rows = table.loc[(0, 1), "test_rows"] + 2 * transfers
    # Hops moved before the first test step leave the fold
    assert table.loc[(2, 1), "test_rows"] == rows
    assert table.loc[(2, 3), "test_rows"] <= rows


def test_cli_mule_chain(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    strategy = ["--strategy", "mule-chain", "--hops", "0", "1", "--steps", "2"]
    assert cli.main(["evasion", *strategy, *args]) == 0
    run = json.loads((out / "evasion_mule_chain_run.json").read_text())
    assert run["settings"] == {"hops": [0, 1], "steps": [2]}
    assert set(run["truncated_spreads"]) == {"0,2", "1,2"}
    table = pd.read_csv(out / "evasion_mule_chain.csv", index_col=[0, 1])
    assert list(table.index) == [(0, 2), (1, 2)]
    section = evasion_section(out)
    assert section is not None and "### Mule chain" in section
    assert "| hops |" in section


def test_chain_pairing_skips_transfers_to_the_own_account():
    df = pd.DataFrame(
        [
            _row(nameDest="C1"),
            _row(type="CASH_OUT", nameOrig="C1", nameDest="C9"),
        ]
    )
    assert fraud_events(df, chains=True).tolist() == [0, 0]


def test_multi_step_chain_lets_each_mule_see_its_inflow():
    df = pd.DataFrame(
        [
            _row(step=5, amount=400.0, oldbalanceOrg=400.0),
            _row(step=5, type="CASH_OUT", nameOrig="C2", nameDest="C9", amount=400.0),
        ]
    )
    perturbed = route_and_spread(df, [0], 2, 3, first_step=1)
    hops = perturbed.log[perturbed.source == 0]
    assert hops["step"].tolist() == [3, 4, 5]
    assert hops["nameDest"].iloc[-1] == "C2"
    assert perturbed.log["step"].is_monotonic_increasing
    features = load_config(REPO_ROOT / "configs" / "default.yaml").features
    table = build_features(perturbed.log, features)
    sent = table[table["nameOrig"].str.startswith("CMULE")]
    assert (sent["orig_prior_transfer_inflows"] > 0).all()
    same_step = route_and_spread(df, [0], 2, 1)
    routed = route_through_mules(df, [0], 2)
    pd.testing.assert_frame_equal(same_step.log, routed.log)


def test_multi_step_chain_is_clamped_to_the_first_step():
    df = pd.DataFrame([_row(step=2, amount=50.0, oldbalanceOrg=50.0)])
    perturbed = route_and_spread(df, [0], 3, 4, first_step=1)
    assert perturbed.log["step"].tolist() == [1, 1, 1, 2]


def _thefts(n: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(_row(step=i + 1, nameOrig=f"V{i}", nameDest=f"M{i}"))
        rows.append(
            _row(step=i + 1, type="CASH_OUT", nameOrig=f"M{i}", nameDest=f"X{i}")
        )
    return pd.DataFrame(rows, index=range(100, 100 + 2 * n))


def test_shared_mule_collects_consecutive_thefts():
    df = _thefts(5)
    transfers = df.index[df["type"] == "TRANSFER"]
    perturbed = share_receiving_accounts(df, transfers, 2)
    shared = perturbed.log.set_axis(perturbed.source)
    receivers = ["M0", "M0", "M2", "M2", "M4"]
    assert shared.loc[transfers, "nameDest"].tolist() == receivers
    cash_outs = df.index[df["type"] == "CASH_OUT"]
    assert shared.loc[cash_outs, "nameOrig"].tolist() == receivers
    others = [c for c in df.columns if c not in ("nameOrig", "nameDest")]
    pd.testing.assert_frame_equal(shared[others], df[others])
    assert shared.loc[transfers, "nameOrig"].equals(df.loc[transfers, "nameOrig"])
    assert shared.loc[cash_outs, "nameDest"].equals(df.loc[cash_outs, "nameDest"])


def test_shared_mule_groups_by_step_rather_than_row():
    df = _thefts(4)
    df["step"] = [4, 4, 3, 3, 2, 2, 1, 1]
    transfers = df.index[df["type"] == "TRANSFER"]
    shared = share_receiving_accounts(df, transfers, 2).log
    assert shared.loc[shared["type"] == "TRANSFER", "nameDest"].tolist() == [
        "M1",
        "M1",
        "M3",
        "M3",
    ]


def test_shared_mule_never_pays_itself():
    df = _thefts(3)
    df.loc[102, "nameOrig"] = "M0"
    transfers = df.index[df["type"] == "TRANSFER"]
    shared = share_receiving_accounts(df, transfers, 3).log.set_axis(df.index)
    assert shared["nameDest"].loc[transfers].tolist() == ["M0", "M1", "M0"]
    assert shared["nameOrig"].loc[[101, 103, 105]].tolist() == ["M0", "M1", "M0"]


def test_later_thefts_see_the_history_of_the_shared_mule():
    df = _thefts(3)
    transfers = df.index[df["type"] == "TRANSFER"]
    features = load_config(REPO_ROOT / "configs" / "default.yaml").features
    table = build_features(share_receiving_accounts(df, transfers, 3).log, features)
    received = table[table["type"] == "TRANSFER"]
    assert received["dest_prior_distinct_senders"].tolist() == [0, 1, 2]


def test_one_theft_per_account_leaves_the_log_unchanged(log):
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    perturbed = share_receiving_accounts(log, transfers, 1)
    pd.testing.assert_frame_equal(perturbed.log, log.reset_index(drop=True))
    with pytest.raises(ValueError, match="n_thefts"):
        share_receiving_accounts(log, transfers, 0)
    with pytest.raises(ValueError, match="Only TRANSFER"):
        share_receiving_accounts(log, log.index[log["type"] == "CASH_OUT"][:1], 2)


def test_shared_mule_strategy_reports_the_account_ranking(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    output = evasion_from_config(log, config, "shared-mule", (1, 3))
    table = output.table
    assert table.index.name == "thefts"
    assert output.truncated == {}
    assert table["events"].nunique() == 1
    assert table["test_rows"].nunique() == 1
    assert table.loc[3, "mule_accounts"] < table.loc[1, "mule_accounts"]
    assert table.loc[3, "mule_share"] < table.loc[1, "mule_share"]
    assert table["account_pr_auc_max"].between(0, 1).all()
    reference = evasion_from_config(log, config, "amount-splitting", (1,)).table
    pd.testing.assert_series_equal(
        table.loc[1, reference.columns], reference.loc[1], check_names=False
    )


def test_cli_shared_mule(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    strategy = ["--strategy", "shared-mule", "--thefts", "1", "4"]
    assert cli.main(["evasion", *strategy, "--decays", "0.5", *args]) == 0
    run = json.loads((out / "evasion_shared_mule_run.json").read_text())
    assert run["settings"] == {"thefts": [1, 4], "decays": [0.5]}
    table = pd.read_csv(out / "evasion_shared_mule.csv", index_col=0)
    by_decay = [f"{DECAY_COLUMN_PREFIX}{d}" for d in ("0", "0.5", "0.8")]
    assert set(by_decay) <= set(table.columns)
    pd.testing.assert_series_equal(
        table[by_decay[0]], table["account_pr_auc_max"], check_names=False
    )
    pd.testing.assert_series_equal(
        table[by_decay[2]], table["account_pr_auc_propagated"], check_names=False
    )
    section = evasion_section(out)
    assert section is not None and "### Shared mule" in section
    assert "| thefts |" in section and "account_pr_auc_max" in section
    assert by_decay[1] in section


def _network(df: pd.DataFrame, n_thefts: int, n_hops: int):
    return route_through_network(
        df, df.index[df["type"] == "TRANSFER"], n_thefts, n_hops
    )


def test_network_shares_the_chain_and_the_receiving_account():
    df = _thefts(3)
    perturbed = _network(df, 2, 2)
    log = perturbed.log.set_axis(perturbed.source)
    first, second = mule_account(100, 1), mule_account(100, 2)
    for i, theft in enumerate((100, 102)):
        hops = log.loc[[theft]]
        assert hops["nameOrig"].tolist() == [f"V{i}", first, second]
        assert hops["nameDest"].tolist() == [first, second, "M0"]
        assert log.loc[theft + 1, "nameOrig"] == "M0"
    # The last group holds one theft, which is a plain chain
    alone = log.loc[[104]]
    assert alone["nameDest"].tolist() == [
        mule_account(104, 1),
        mule_account(104, 2),
        "M2",
    ]


def test_network_special_cases_are_the_chain_and_the_shared_mule(log):
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    chain = route_through_network(log, transfers, 1, 2)
    pd.testing.assert_frame_equal(chain.log, route_through_mules(log, transfers, 2).log)
    shared = route_through_network(log, transfers, 3, 0)
    pd.testing.assert_frame_equal(
        shared.log, share_receiving_accounts(log, transfers, 3).log
    )


def test_network_keeps_a_separate_chain_for_a_separate_account():
    df = _thefts(3)
    df.loc[102, "nameOrig"] = "M0"
    perturbed = _network(df, 3, 1)
    log = perturbed.log.set_axis(perturbed.source)
    shared = mule_account(100, 1)
    assert log.loc[[100], "nameDest"].tolist() == [shared, "M0"]
    assert log.loc[[104], "nameDest"].tolist() == [shared, "M0"]
    assert log.loc[[102], "nameDest"].tolist() == [mule_account(102, 1), "M1"]


def test_network_fan_in_is_visible_at_the_first_account_only():
    df = _thefts(3)
    features = load_config(REPO_ROOT / "configs" / "default.yaml").features
    table = build_features(_network(df, 3, 1).log, features)
    received = table[table["type"] == "TRANSFER"]
    senders = received.groupby("nameDest")["dest_prior_distinct_senders"]
    assert senders.get_group(mule_account(100, 1)).tolist() == [0, 1, 2]
    assert senders.get_group("M0").tolist() == [0, 1, 1]


def test_second_order_features_see_the_fan_in_after_a_chain():
    df = _thefts(3)
    features = replace(
        load_config(REPO_ROOT / "configs" / "default.yaml").features,
        second_order_network=True,
    )
    table = build_features(_network(df, 3, 1).log, features)
    cash_outs = table[table["type"] == "CASH_OUT"]
    # One sender is visible at M0, but all earlier victims stand behind it
    assert cash_outs["orig_prior_second_order_senders"].tolist() == [0, 1, 2]
    received = table[table["nameDest"] == "M0"]
    assert received["dest_prior_second_order_senders"].tolist() == [0, 1, 2]
    # A longer chain moves the fan-in out of reach again
    longer = build_features(_network(df, 3, 2).log, features)
    cash_outs = longer[longer["type"] == "CASH_OUT"]
    assert cash_outs["orig_prior_second_order_senders"].tolist() == [0, 1, 1]


def test_pass_through_features_mark_the_accounts_of_a_chain():
    features = replace(
        load_config(REPO_ROOT / "configs" / "default.yaml").features,
        pass_through_steps=24,
    )
    table = build_features(_network(_thefts(3), 3, 1).log, features)
    hop = table[table["nameOrig"] == mule_account(100, 1)]
    # The first theft finds no history; later ones find the earlier ones sent on
    assert hop["orig_pass_through_share"].iloc[1:].tolist() == [1.0, 1.0]
    assert np.isnan(hop["orig_pass_through_share"].iloc[0])


def test_shared_chain_needs_a_label_for_every_transfer():
    df = _thefts(2)
    with pytest.raises(ValueError, match="chains"):
        route_through_mules(df, [100, 102], 1, pd.Series({100: 100}))


def test_parallel_chains_split_each_theft_and_merge():
    df = _thefts(2)
    transfers = df.index[df["type"] == "TRANSFER"]
    perturbed = route_through_network(df, transfers, 2, 2, n_chains=2)
    log = perturbed.log.set_axis(perturbed.source)
    first = [mule_account(100, j) for j in (1, 2)]
    second = [mule_account("100P1", j) for j in (1, 2)]
    for i, theft in enumerate(transfers):
        hops = log.loc[[theft]]
        assert hops["nameOrig"].tolist() == [f"V{i}", *first, f"V{i}", *second]
        assert hops["nameDest"].tolist() == [*first, "M0", *second, "M0"]
        half = df.loc[theft, "amount"] / 2
        assert hops["amount"].tolist() == pytest.approx([half] * 6)
        # The victim's ledger covers the two payments one after the other
        paid = hops[hops["nameOrig"] == f"V{i}"]
        assert paid["oldbalanceOrg"].iloc[0] == df.loc[theft, "oldbalanceOrg"]
        assert paid["newbalanceOrig"].iloc[1] == df.loc[theft, "newbalanceOrig"]
        assert paid["newbalanceOrig"].iloc[0] == paid["oldbalanceOrg"].iloc[1]
    assert sequence_lengths(perturbed).loc[transfers].tolist() == [3, 3]


def test_hops_of_every_chain_are_spread_over_the_steps():
    df = _thefts(3)
    df["step"] += 5
    transfers = df.index[df["type"] == "TRANSFER"]
    routed = route_through_network(df, transfers, 3, 2, n_chains=3)
    spread = spread_parts(routed, 3, first_step=1)
    log = spread.log.assign(source=spread.source, chain=spread.chain)
    hops = log[log["source"].isin(transfers)]
    for (theft, _), chain in hops.groupby(["source", "chain"]):
        end = df.loc[theft, "step"]
        assert chain["step"].tolist() == [end - 2, end - 1, end]
        # Every hop is sent by the account that received the one before it
        assert (
            chain["nameOrig"].iloc[1:].tolist() == chain["nameDest"].iloc[:-1].tolist()
        )
        assert chain["nameDest"].iloc[-1] == "M0"
    assert len(hops) == 3 * 3 * 3


def test_merging_chains_restore_fan_in_at_the_receiving_account():
    df = _thefts(3)
    features = load_config(REPO_ROOT / "configs" / "default.yaml").features
    transfers = df.index[df["type"] == "TRANSFER"]
    routed = route_through_network(df, transfers, 3, 1, n_chains=2)
    table = build_features(routed.log, features)
    received = table[(table["type"] == "TRANSFER") & (table["nameDest"] == "M0")]
    senders = received.groupby("step")["dest_prior_distinct_senders"].first()
    assert senders.tolist() == [0, 2, 2]


def test_parallel_chains_without_hops_split_the_transfer(log):
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    split = route_through_network(log, transfers, 1, 0, n_chains=3)
    pd.testing.assert_frame_equal(split.log, split_transfers(log, transfers, 3).log)
    spread = spread_parts(split, 3)
    pd.testing.assert_series_equal(
        spread.log["step"].sort_values(ignore_index=True),
        split.log["step"].sort_values(ignore_index=True),
    )
    with pytest.raises(ValueError, match="n_chains"):
        route_through_network(log, transfers, 1, 0, n_chains=0)


def test_mule_network_strategy_crosses_the_chains(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    output = evasion_from_config(
        log, config, "mule-network", (3,), steps=(1, 2), hops=(1,), chains=(1, 2)
    )
    table = output.table
    assert table.index.tolist() == [
        (3, 1, 1, 1),
        (3, 1, 1, 2),
        (3, 1, 2, 1),
        (3, 1, 2, 2),
    ]
    assert table["events"].nunique() == 1
    by_chains = table.groupby(level="chains").first()
    assert by_chains.loc[2, "fraud_rows"] > by_chains.loc[1, "fraud_rows"]
    assert by_chains.loc[2, "mule_accounts"] > by_chains.loc[1, "mule_accounts"]
    # Truncation depends on the hops of a chain and not on the number of chains
    assert output.truncated[(3, 1, 2, 1)] == output.truncated[(3, 1, 2, 2)]


def test_mule_network_strategy_nests_chain_and_shared_mule(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    output = evasion_from_config(
        log, config, "mule-network", (1, 3), steps=(1, 2), hops=(0, 1)
    )
    table = output.table
    assert table.index.names == ["thefts", "hops", "steps", "chains"]
    assert len(table) == 8 and set(output.truncated) == set(table.index)
    table = table.xs(1, level="chains")
    assert table["events"].nunique() == 1
    chain = evasion_from_config(log, config, "mule-chain", (0, 1), steps=(1, 2)).table
    pd.testing.assert_frame_equal(table.loc[1][chain.columns], chain)
    shared = evasion_from_config(log, config, "shared-mule", (1, 3)).table
    pd.testing.assert_series_equal(
        table.loc[(3, 0, 1)], shared.loc[3], check_names=False
    )
    # Intermediate accounts are mules, and a shared chain needs fewer of them
    mules = table["mule_accounts"]
    assert mules[(3, 0, 1)] < mules[(3, 1, 1)] < mules[(1, 1, 1)]
    # The propagated ranking is reported next to the received-row aggregations
    assert table["account_pr_auc_propagated"].between(0, 1).all()


def test_cli_mule_network(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    grid = ["--thefts", "1", "4", "--hops", "2", "--steps", "3", "--chains", "1", "2"]
    assert cli.main(["evasion", "--strategy", "mule-network", *grid, *args]) == 0
    run = json.loads((out / "evasion_mule_network_run.json").read_text())
    assert run["settings"] == {
        "thefts": [1, 4],
        "hops": [2],
        "steps": [3],
        "chains": [1, 2],
    }
    assert set(run["truncated_spreads"]) == {
        "1,2,3,1",
        "1,2,3,2",
        "4,2,3,1",
        "4,2,3,2",
    }
    section = evasion_section(out)
    assert section is not None and "### Mule network" in section
    assert "| thefts | hops | steps | chains |" in section


def test_unequal_parts_keep_the_amount_and_the_ledgers():
    df = _thefts(3)
    transfers = df.index[df["type"] == "TRANSFER"]
    shares = np.array([[0.7, 0.2, 0.1], [0.0, 0.0, 1.0], [1 / 3, 1 / 3, 1 / 3]])
    split = split_transfers(df, transfers, 3, shares=shares)
    log = split.log.set_axis(split.source)
    for theft, share in zip(transfers, shares, strict=True):
        parts, whole = log.loc[[theft]], df.loc[theft]
        assert parts["amount"].sum() == pytest.approx(whole["amount"])
        assert parts["amount"].min() >= 0.01
        np.testing.assert_allclose(parts["amount"], share * whole["amount"], atol=0.03)
        assert parts["oldbalanceOrg"].iloc[0] == whole["oldbalanceOrg"]
        assert parts["newbalanceOrig"].iloc[-1] == whole["newbalanceOrig"]
        paid = parts["oldbalanceOrg"] - parts["newbalanceOrig"]
        np.testing.assert_allclose(paid, parts["amount"], atol=0.011)
    others = df.index.difference(transfers)
    pd.testing.assert_frame_equal(log.loc[others], df.loc[others])


def test_dirichlet_shares_have_the_stated_moments():
    for r, alpha in ((2, 0.5), (4, 1.0), (4, 10.0)):
        shares = dirichlet_shares(20_000, r, alpha, seed=1)
        np.testing.assert_allclose(shares.sum(axis=1), 1.0)
        variation = shares[:, 0].std() / shares[:, 0].mean()
        assert variation == pytest.approx(np.sqrt((r - 1) / (r * alpha + 1)), rel=0.03)
    assert dirichlet_shares(5, 3, np.inf) is None


def test_network_with_unequal_parts(log):
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    equal = route_through_network(log, transfers, 3, 1, n_chains=2)
    near = route_through_network(log, transfers, 3, 1, n_chains=2, concentration=1e12)
    skewed = route_through_network(log, transfers, 3, 1, n_chains=2, concentration=0.5)
    np.testing.assert_allclose(near.log["amount"], equal.log["amount"], rtol=1e-4)
    # Only amounts and balances differ; accounts, steps, and chains do not
    for column in ("step", "type", "nameOrig", "nameDest"):
        assert skewed.log[column].equals(equal.log[column])
    amounts = skewed.log.assign(source=skewed.source, chain=skewed.chain)
    amounts = amounts[amounts["source"].isin(transfers)]
    per_hop = amounts.groupby(["source", "chain"])["amount"]
    # A chain passes its part on unchanged, and the parts add up to the theft
    assert (per_hop.nunique() == 1).all()
    totals = per_hop.first().groupby(level="source").sum()
    np.testing.assert_allclose(totals, log.loc[totals.index, "amount"], atol=0.01)
    # The shares of a theft do not depend on the chain length
    longer = route_through_network(log, transfers, 1, 2, n_chains=2, concentration=0.5)
    longer = longer.log.assign(source=longer.source, chain=longer.chain)
    longer = longer[longer["source"].isin(transfers)]
    pd.testing.assert_series_equal(
        longer.groupby(["source", "chain"])["amount"].first(), per_hop.first()
    )


def test_unequal_parts_reject_invalid_shares():
    df = _thefts(2)
    with pytest.raises(ValueError, match="sum to one"):
        split_transfers(df, [100, 102], 2, shares=np.full((2, 2), 0.4))
    with pytest.raises(ValueError, match="one row per selected"):
        split_transfers(df, [100, 102], 2, shares=np.full((1, 2), 0.5))
    with pytest.raises(ValueError, match="no cap"):
        split_transfers(df, [100, 102], 2, 10.0, np.full((2, 2), 0.5))
    with pytest.raises(ValueError, match="concentration"):
        route_through_network(df, [100, 102], 1, 1, n_chains=2, concentration=0.0)


def test_mule_network_strategy_crosses_the_concentrations(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    arguments = (log, config, "mule-network", (2,), None, (1,), None, (1,))
    table = evasion_from_config(*arguments, (2,), (0.3, np.inf)).table
    assert table.index.names[-1] == "concentration"
    assert table.index.tolist() == [(2, 1, 1, 2, 0.3), (2, 1, 1, 2, np.inf)]
    assert table["fraud_rows"].nunique() == 1
    equal = evasion_from_config(*arguments, (2,)).table
    pd.testing.assert_series_equal(
        table.loc[(2, 1, 1, 2, np.inf)], equal.loc[(2, 1, 1, 2)], check_names=False
    )


def test_cli_concentration_recorded(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "20000", "--output", str(out)]
    grid = ["--thefts", "2", "--hops", "1", "--steps", "1", "--chains", "2"]
    grid += ["--concentration", "0.5", "inf"]
    assert cli.main(["evasion", "--strategy", "mule-network", *grid, *args]) == 0
    run = json.loads((out / "evasion_mule_network_run.json").read_text())
    assert run["settings"]["concentration"] == [0.5, "inf"]
    assert set(run["truncated_spreads"]) == {"2,1,1,2,0.5", "2,1,1,2,inf"}
    section = evasion_section(out)
    assert "| thefts | hops | steps | chains | concentration |" in section


def _chain_hops(routed) -> pd.Series:
    log = routed.log.assign(source=routed.source, chain=routed.chain)
    receivers = log[log["nameDest"].str.startswith(MULE_PREFIX)]
    return receivers.groupby(["source", "chain"]).size()


def test_chain_lengths_are_drawn_per_chain():
    chains = pd.Series(["a", "b", "a", "c", "b"], index=[10, 11, 12, 13, 14])
    fixed = chain_lengths(chains, 2)
    assert fixed.tolist() == [2] * 5
    drawn = chain_lengths(chains, 1, 3, seed=7)
    assert drawn.index.equals(chains.index)
    assert drawn.between(1, 4).all()
    assert drawn[10] == drawn[12] and drawn[11] == drawn[14]
    pd.testing.assert_series_equal(drawn, chain_lengths(chains, 1, 3, seed=7))


def test_network_with_unequal_chain_lengths(log):
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    equal = route_through_network(log, transfers, 3, 1, n_chains=3)
    unequal = route_through_network(log, transfers, 3, 1, n_chains=3, hop_spread=2)
    hops = _chain_hops(unequal)
    assert hops.between(1, 3).all() and hops.nunique() > 1
    assert (_chain_hops(equal) == 1).all()
    # The thefts of a group share every chain, so they share its length too
    names = unequal.log.assign(source=unequal.source, chain=unequal.chain)
    first = names[names["nameDest"].str.startswith(MULE_PREFIX)]
    first = first.groupby(["source", "chain"])["nameDest"].first()
    lengths = hops.groupby(first.to_numpy()).nunique()
    assert (lengths == 1).all()
    # Spreads leave the amount of every part and the receiving account unchanged
    for routed in (equal, unequal):
        logged = routed.log.assign(source=routed.source)
        last = logged[logged["source"].isin(transfers)].groupby("source").tail(1)
        assert last["nameDest"].isin(log.loc[transfers, "nameDest"]).all()
    pd.testing.assert_series_equal(
        unequal.log.assign(source=unequal.source, chain=unequal.chain)
        .groupby(["source", "chain"])["amount"]
        .first(),
        equal.log.assign(source=equal.source, chain=equal.chain)
        .groupby(["source", "chain"])["amount"]
        .first(),
    )
    with pytest.raises(ValueError, match="hop_spread"):
        route_through_network(log, transfers, 3, 1, hop_spread=-1)


def test_mule_network_strategy_crosses_the_hop_spreads(log):
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    arguments = (log, config, "mule-network", (2,), None, (2,), None, (1,), (2,))
    table = evasion_from_config(*arguments, None, (0, 2)).table
    assert table.index.names[-1] == "hop_spread"
    assert table.index.tolist() == [(2, 1, 2, 2, 0), (2, 1, 2, 2, 2)]
    assert (
        table.loc[(2, 1, 2, 2, 2), "fraud_rows"]
        > table.loc[(2, 1, 2, 2, 0), "fraud_rows"]
    )
    equal = evasion_from_config(*arguments).table
    pd.testing.assert_series_equal(
        table.loc[(2, 1, 2, 2, 0)], equal.loc[(2, 1, 2, 2)], check_names=False
    )


def test_cli_hop_spread_recorded(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "20000", "--output", str(out)]
    grid = ["--thefts", "2", "--hops", "1", "--steps", "2", "--chains", "2"]
    grid += ["--hop-spread", "0", "1"]
    assert cli.main(["evasion", "--strategy", "mule-network", *grid, *args]) == 0
    run = json.loads((out / "evasion_mule_network_run.json").read_text())
    assert run["settings"]["hop_spread"] == [0, 1]
    section = evasion_section(out)
    assert "| thefts | hops | steps | chains | hop_spread |" in section

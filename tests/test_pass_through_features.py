import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import ConfigError, FeaturesConfig
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.features.pass_through import (
    PASS_THROUGH_FEATURES,
    account_flows,
    pass_through_features,
)
from fraud_detection.features.state import AccountStateStore
from fraud_detection.serving.artifact import FeatureSchema

ORIG_SHARE, ORIG_SINCE, DEST_SHARE, DEST_SINCE = PASS_THROUGH_FEATURES


def _log(rows: list[tuple[int, str, float, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["step", "type", "amount", "nameOrig", "nameDest"]
    )


def _dense_log(seed: int, n_rows: int = 200) -> pd.DataFrame:
    """Few accounts, so each one both receives and sends within a window."""
    rng = np.random.default_rng(seed)
    accounts = np.array([f"C{i}" for i in range(8)])
    amount = np.round(rng.lognormal(3, 1.5, n_rows), 2)
    amount[rng.random(n_rows) < 0.05] = 0.0
    return pd.DataFrame(
        {
            # The offset and gaps keep steps and positions apart
            "step": np.sort(rng.integers(30, 70, n_rows)),
            "type": rng.choice(
                ["TRANSFER", "CASH_OUT", "PAYMENT"], n_rows, p=[0.5, 0.35, 0.15]
            ),
            "amount": amount,
            "nameOrig": rng.choice(accounts, n_rows),
            "oldbalanceOrg": amount,
            "newbalanceOrig": 0.0,
            "nameDest": rng.choice(accounts, n_rows),
            "oldbalanceDest": 0.0,
            "newbalanceDest": amount,
            "isFraud": 0,
        }
    )


def _reference(
    log: pd.DataFrame, account: str, step: int, window: int
) -> tuple[float, float]:
    """Match outflow to earlier inflow one step at a time."""
    rows = log[(log["step"] < step) & (log["nameOrig"] != log["nameDest"])]
    received = rows[(rows["nameDest"] == account) & (rows["type"] == "TRANSFER")]
    sent = rows[
        (rows["nameOrig"] == account) & rows["type"].isin(["TRANSFER", "CASH_OUT"])
    ]
    unsent = total = passed = 0.0
    for tau in range(step - window, step):
        inflow = received.loc[received["step"] == tau, "amount"].sum()
        matched = min(unsent + inflow, sent.loc[sent["step"] == tau, "amount"].sum())
        unsent += inflow - matched
        total += inflow
        passed += matched
    since = step - received["step"].max() if len(received) else np.nan
    return (passed / total if total > 0 else np.nan), since


def test_hand_built_flows() -> None:
    log = _log(
        [
            (1, "CASH_OUT", 70.0, "M", "X"),
            (2, "TRANSFER", 100.0, "V", "M"),
            (3, "TRANSFER", 40.0, "M", "W"),
            (4, "CASH_OUT", 10.0, "M", "X"),
            (5, "TRANSFER", 50.0, "U", "M"),
            (9, "CASH_OUT", 10.0, "M", "X"),
        ]
    )
    out = pass_through_features(log, 4)
    # The cash-out of step 1 precedes the inflow and is not matched to it
    assert out.loc[2, ORIG_SHARE] == 0.0
    assert out.loc[3, ORIG_SHARE] == pytest.approx(0.4)
    assert out.loc[4, DEST_SHARE] == pytest.approx(0.5)
    # Only the second inflow is left in the window of step 9
    assert out.loc[5, ORIG_SHARE] == 0.0
    assert out[ORIG_SINCE].iloc[2:].tolist()[:2] == [1.0, 2.0]
    assert out.loc[4, DEST_SINCE] == 3.0
    assert out.loc[5, ORIG_SINCE] == 4.0
    assert out.loc[[0, 1]].isna().all(axis=None)


def test_same_step_receipt_and_payment() -> None:
    log = _log(
        [
            (1, "TRANSFER", 10.0, "V", "M"),
            (1, "CASH_OUT", 10.0, "M", "X"),
            (2, "TRANSFER", 5.0, "U", "M"),
        ]
    )
    out = pass_through_features(log, 1)
    # Not visible within the step, but a full pass-through one step later
    assert out.loc[1].isna().all()
    assert out.loc[2, DEST_SHARE] == 1.0


def test_other_types_and_self_transfers_are_ignored() -> None:
    log = _log(
        [
            (1, "CASH_IN", 10.0, "V", "M"),
            (1, "TRANSFER", 10.0, "M", "M"),
            (2, "TRANSFER", 10.0, "V", "M"),
            (3, "PAYMENT", 10.0, "M", "S"),
            (4, "CASH_OUT", 1.0, "M", "X"),
        ]
    )
    flows = account_flows(log).set_index(["account", "step"])
    assert flows["inflow"].to_dict() == {("M", 2): 10.0, ("M", 4): 0.0}
    assert pass_through_features(log, 5).loc[4, ORIG_SHARE] == 0.0


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("window", [1, 6, 100])
def test_matches_step_by_step_matching(seed: int, window: int) -> None:
    log = _dense_log(seed)
    out = pass_through_features(log, window)
    for role, name in (("orig", "nameOrig"), ("dest", "nameDest")):
        expected = np.array(
            [
                _reference(log, account, step, window)
                for account, step in zip(log[name], log["step"], strict=True)
            ]
        )
        columns = [f"{role}_pass_through_share", f"{role}_steps_since_transfer_inflow"]
        np.testing.assert_allclose(out[columns], expected, atol=1e-9)
    share = out[ORIG_SHARE].dropna()
    assert share.between(0, 1).all()
    assert share.between(0.01, 0.99).any()


@pytest.mark.parametrize("seed", range(3))
def test_streaming_state_matches_batch(seed: int) -> None:
    log = _dense_log(seed)
    config = FeaturesConfig(pass_through_steps=5)
    store = AccountStateStore(config)
    parts = [store.process(rows) for _, rows in log.groupby("step", sort=True)]
    streamed = pd.concat(parts).loc[log.index, list(PASS_THROUGH_FEATURES)]
    pd.testing.assert_frame_equal(streamed, pass_through_features(log, 5), atol=1e-9)
    # Steps that have left the window are not kept
    oldest = min(flows[0][0] for flows in store.flows.values())
    assert oldest > log["step"].max() - 1 - 5


def test_later_rows_and_row_order_do_not_matter() -> None:
    log = _dense_log(7)
    full = pass_through_features(log, 6)
    past = log[log["step"] <= 50]
    pd.testing.assert_frame_equal(
        pass_through_features(past, 6), full.loc[past.index], atol=1e-12
    )
    shuffled = pass_through_features(log.sample(frac=1.0, random_state=0), 6)
    pd.testing.assert_frame_equal(shuffled.sort_index(), full, atol=1e-9)


def test_switch_adds_the_group_and_keeps_older_schemas() -> None:
    df = generate_paysim_like(n_rows=500, seed=1)
    off, on = FeaturesConfig(), FeaturesConfig(pass_through_steps=24)
    added = set(feature_columns(on)) - set(feature_columns(off))
    assert added == set(PASS_THROUGH_FEATURES)
    table = build_features(df, on)
    pd.testing.assert_frame_equal(
        table[build_features(df, off).columns], build_features(df, off)
    )
    for config, present in ((off, False), (on, True)):
        schema = FeatureSchema.from_table(table, feature_columns(config), config)
        assert ("pass_through_steps" in schema.to_dict()["feature_config"]) is present
        assert FeatureSchema.from_dict(schema.to_dict()).version == schema.version


def test_log_without_transfers() -> None:
    out = pass_through_features(_log([(3, "PAYMENT", 1.0, "A", "M")]), 2)
    assert out.isna().all(axis=None)
    assert (out.dtypes == "float64").all()


def test_invalid_windows_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        pass_through_features(_dense_log(0), 0)
    with pytest.raises(ConfigError, match="pass_through_steps"):
        FeaturesConfig(pass_through_steps=-1)

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import FeaturesConfig
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.features.network import (
    SECOND_ORDER_FEATURES,
    second_order_features,
)
from fraud_detection.features.state import AccountStateStore
from fraud_detection.serving.artifact import FeatureSchema

ORIG, DEST = SECOND_ORDER_FEATURES


def _log(rows: list[tuple[int, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["step", "type", "nameOrig", "nameDest"])


def _dense_log(seed: int, n_rows: int = 150) -> pd.DataFrame:
    """Few accounts, so paths, cycles, repeats, and self-transfers all occur."""
    rng = np.random.default_rng(seed)
    accounts = np.array([f"C{i}" for i in range(12)])
    amount = rng.random(n_rows) * 100
    return pd.DataFrame(
        {
            "step": np.sort(rng.integers(1, 25, n_rows)),
            "type": rng.choice(["TRANSFER", "CASH_OUT"], n_rows, p=[0.6, 0.4]),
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


def _upstream(log: pd.DataFrame, account: str, step: int) -> set[str]:
    """Reference: enumerate every pair of earlier transfers."""
    earlier = log[(log["type"] == "TRANSFER") & (log["step"] < step)]
    hops = earlier[["nameOrig", "nameDest", "step"]].itertuples(index=False, name=None)
    hops = list(hops)
    return {
        w
        for w, v, first in hops
        for v2, u, second in hops
        if v == v2 and u == account and first <= second and len({w, v, u}) == 3
    }


def test_hand_built_paths() -> None:
    log = _log(
        [
            (1, "TRANSFER", "A", "V"),
            (2, "TRANSFER", "B", "V"),
            (2, "TRANSFER", "V", "U"),
            (3, "TRANSFER", "C", "V"),
            (4, "CASH_OUT", "U", "X"),
            (5, "TRANSFER", "V", "U"),
            (6, "CASH_OUT", "U", "X"),
        ]
    )
    out = second_order_features(log)
    # C pays V after V's first transfer to U, so it counts only after the second
    assert out[ORIG].tolist() == [0, 0, 0, 0, 2, 0, 3]
    # V sends at step 5 to an account that already has A and B behind it
    assert out[DEST].tolist() == [0, 0, 0, 0, 0, 2, 0]


def test_other_types_and_cycles_are_not_paths() -> None:
    log = _log(
        [
            (1, "PAYMENT", "A", "V"),
            (2, "TRANSFER", "V", "U"),
            (3, "TRANSFER", "U", "V"),
            (3, "TRANSFER", "V", "V"),
            (4, "TRANSFER", "V", "U"),
            (5, "CASH_OUT", "U", "X"),
        ]
    )
    assert second_order_features(log).to_numpy().sum() == 0


@pytest.mark.parametrize("seed", range(4))
def test_matches_enumeration_of_paths(seed: int) -> None:
    log = _dense_log(seed)
    out = second_order_features(log)
    for column, name in ((ORIG, "nameOrig"), (DEST, "nameDest")):
        expected = [
            len(_upstream(log, account, step))
            for account, step in zip(log[name], log["step"], strict=True)
        ]
        assert out[column].tolist() == expected
    assert out.to_numpy().max() > 3


@pytest.mark.parametrize("seed", range(4))
def test_streaming_state_matches_batch(seed: int) -> None:
    log = _dense_log(seed)
    config = FeaturesConfig(second_order_network=True)
    store = AccountStateStore(config)
    parts = [store.process(rows) for _, rows in log.groupby("step", sort=True)]
    streamed = pd.concat(parts).loc[log.index, list(SECOND_ORDER_FEATURES)]
    pd.testing.assert_frame_equal(streamed, second_order_features(log))


def test_later_rows_and_row_order_do_not_matter() -> None:
    log = _dense_log(7)
    full = second_order_features(log)
    past = log[log["step"] <= 15]
    pd.testing.assert_frame_equal(second_order_features(past), full.loc[past.index])
    shuffled = second_order_features(log.sample(frac=1.0, random_state=0))
    pd.testing.assert_frame_equal(shuffled.sort_index(), full)


def test_switch_adds_the_group_and_keeps_older_schemas() -> None:
    df = generate_paysim_like(n_rows=500, seed=1)
    off, on = FeaturesConfig(), FeaturesConfig(second_order_network=True)
    added = set(feature_columns(on)) - set(feature_columns(off))
    assert added == set(SECOND_ORDER_FEATURES)
    table = build_features(df, on)
    pd.testing.assert_frame_equal(
        table[build_features(df, off).columns], build_features(df, off)
    )
    for config, present in ((off, False), (on, True)):
        schema = FeatureSchema.from_table(table, feature_columns(config), config)
        assert ("second_order_network" in schema.to_dict()["feature_config"]) is present
        assert FeatureSchema.from_dict(schema.to_dict()).version == schema.version


def test_log_without_transfers() -> None:
    out = second_order_features(
        _log([(1, "PAYMENT", "A", "M"), (2, "DEBIT", "A", "B")])
    )
    assert out.to_numpy().sum() == 0
    assert (out.dtypes == "int32").all()

import pickle
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fraud_detection.config import FeaturesConfig
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.features.state import (
    STATE_FORMAT_VERSION,
    AccountStateStore,
    StepOrderError,
    load_state,
    save_state,
)

CONFIG = FeaturesConfig(
    history_length=3,
    network_features=True,
    second_order_network=True,
    window_steps=4,
    pass_through_steps=4,
)
FEATURES = feature_columns(CONFIG)
TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
CUSTOMERS = [f"C{i}" for i in range(4)]
DESTINATIONS = [*CUSTOMERS, "M0", "M1"]


def assert_same_features(streamed: pd.DataFrame, batch: pd.DataFrame) -> None:
    # Summation order differs between the two paths, so compare with a tolerance
    pd.testing.assert_frame_equal(
        streamed[FEATURES], batch[FEATURES], check_dtype=False, rtol=1e-7, atol=1e-6
    )


@pytest.fixture(scope="module")
def log() -> pd.DataFrame:
    frame = generate_paysim_like(
        n_rows=1_500, n_steps=40, n_customers=150, n_merchants=20, seed=3
    )
    return frame.sort_values("step", kind="stable")


def test_step_by_step_matches_batch(log):
    store = AccountStateStore(CONFIG)
    streamed = pd.concat(
        [store.process(rows) for _, rows in log.groupby("step", sort=True)]
    )
    assert_same_features(streamed.loc[log.index], build_features(log, CONFIG))


def test_multi_step_chunks_match_batch(log):
    store = AccountStateStore(CONFIG)
    edges = [0, 7, 8, 21, 40]
    chunks = [
        log[(log["step"] > lo) & (log["step"] <= hi)] for lo, hi in pairwise(edges)
    ]
    streamed = pd.concat([store.process(chunk) for chunk in chunks])
    assert_same_features(streamed.loc[log.index], build_features(log, CONFIG))


def test_row_order_within_a_chunk_does_not_matter(log):
    shuffled = log.sample(frac=1.0, random_state=0)
    streamed = AccountStateStore(CONFIG).process(shuffled)
    assert_same_features(streamed.loc[log.index], build_features(log, CONFIG))


def test_same_step_rows_do_not_see_each_other():
    rows = pd.DataFrame(
        {
            "step": [1, 1],
            "type": ["TRANSFER", "CASH_OUT"],
            "amount": [500.0, 500.0],
            "nameOrig": ["C1", "C2"],
            "oldbalanceOrg": [500.0, 0.0],
            "newbalanceOrig": [0.0, 0.0],
            "nameDest": ["C2", "C3"],
            "oldbalanceDest": [0.0, 0.0],
            "newbalanceDest": [0.0, 0.0],
            "isFraud": [1, 1],
            "isFlaggedFraud": [0, 0],
        }
    )
    features = AccountStateStore(CONFIG).process(rows)
    assert features["orig_prior_inflow_count"].tolist() == [0, 0]
    assert features["dest_prior_count"].tolist() == [0, 0]


def test_features_do_not_change_the_state(log):
    first, second, *_ = (rows for _, rows in log.groupby("step", sort=True))
    store = AccountStateStore(CONFIG)
    store.update(first)
    before = store.features(second)
    again = store.features(second)
    pd.testing.assert_frame_equal(before, again)
    assert store.n_accounts == len(
        set(first["nameOrig"].astype(str)) | set(first["nameDest"].astype(str))
    )


def test_rows_from_a_closed_step_are_rejected(log):
    store = AccountStateStore(CONFIG)
    store.update(log[log["step"] <= 5])
    with pytest.raises(StepOrderError):
        store.update(log[log["step"] == 4])
    with pytest.raises(StepOrderError):
        store.features(log[log["step"] == 3])


def test_features_require_a_single_step(log):
    with pytest.raises(ValueError, match="exactly one step"):
        AccountStateStore(CONFIG).features(log[log["step"] <= 2])


def test_empty_batch_returns_feature_columns(log):
    empty = AccountStateStore(CONFIG).process(log.iloc[:0])
    assert set(FEATURES) <= set(empty.columns)
    assert empty.empty


def test_disabled_groups_are_not_produced(log):
    config = FeaturesConfig(balance_features=False)
    streamed = AccountStateStore(config).process(log)
    assert not any(
        c.startswith(("dest_prior_distinct", "error_balance")) for c in streamed
    )
    pd.testing.assert_frame_equal(
        streamed[feature_columns(config)],
        build_features(log, config)[feature_columns(config)],
        check_dtype=False,
        rtol=1e-7,
        atol=1e-6,
    )


def test_from_log_keeps_the_last_step_open(log):
    store = AccountStateStore.from_log(log, CONFIG)
    last = int(log["step"].max())
    summary = store.summary()
    assert summary["open_step"] == last
    assert summary["pending_rows"] == int((log["step"] == last).sum())
    assert summary["format_version"] == STATE_FORMAT_VERSION


def test_snapshot_round_trip(log, tmp_path):
    head, tail = log[log["step"] <= 30], log[log["step"] > 30]
    store = AccountStateStore.from_log(head, CONFIG)
    digest = save_state(store, tmp_path / "state.pkl")
    assert len(digest) == 64
    restored = load_state(tmp_path / "state.pkl")
    assert_same_features(restored.process(tail), store.process(tail))


def test_snapshot_of_another_format_is_rejected(tmp_path):
    path = tmp_path / "state.pkl"
    with path.open("wb") as fh:
        pickle.dump((STATE_FORMAT_VERSION + 1, AccountStateStore()), fh)
    with pytest.raises(ValueError, match="Unsupported state format"):
        load_state(path)


money = st.floats(min_value=0, max_value=1e6, allow_nan=False).map(
    lambda x: round(x, 2)
)
row = st.fixed_dictionaries(
    {
        "step": st.integers(1, 8),
        "type": st.sampled_from(TYPES),
        "amount": money,
        "nameOrig": st.sampled_from(CUSTOMERS),
        "oldbalanceOrg": money,
        "newbalanceOrig": money,
        "nameDest": st.sampled_from(DESTINATIONS),
        "oldbalanceDest": money,
        "newbalanceDest": money,
        "isFraud": st.integers(0, 1),
    }
)


@settings(max_examples=80, deadline=None)
@given(records=st.lists(row, min_size=1, max_size=30), data=st.data())
def test_streaming_and_batch_features_agree(records, data):
    log = pd.DataFrame.from_records(records).astype({"step": "int64"})
    log["isFlaggedFraud"] = 0
    steps = sorted(log["step"].unique())
    cuts = data.draw(st.sets(st.sampled_from(steps)), label="chunk ends")
    store = AccountStateStore(CONFIG)
    parts, start = [], 0
    for end in sorted(cuts | {steps[-1]}):
        chunk = log[(log["step"] > start) & (log["step"] <= end)]
        parts.append(store.process(chunk))
        start = end
    streamed = pd.concat(parts).loc[log.index]
    batch = build_features(log, CONFIG)
    std_columns = [c for c in FEATURES if c.endswith("_std")]
    # A zero variance computed from different summation orders can differ by
    # sqrt(eps) * amount, so the standard deviations get an absolute tolerance
    scale = max(float(log["amount"].max()), 1.0)
    np.testing.assert_allclose(
        streamed[std_columns].to_numpy(float),
        batch[std_columns].to_numpy(float),
        rtol=1e-6,
        atol=1e-6 * scale,
    )
    other = [c for c in FEATURES if c not in std_columns]
    pd.testing.assert_frame_equal(
        streamed[other], batch[other], check_dtype=False, rtol=1e-7, atol=1e-6
    )


def test_window_state_keeps_only_recent_steps(log):
    store = AccountStateStore.from_log(log, CONFIG)
    store.flush()
    last = int(log["step"].max())
    for table in store.windows.values():
        for window in table.values():
            assert 0 < len(window) <= CONFIG.window_steps
            assert all(last - CONFIG.window_steps < when <= last for when, *_ in window)

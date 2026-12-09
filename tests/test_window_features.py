import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fraud_detection.config import ConfigError, FeaturesConfig
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.features.state import AccountStateStore
from fraud_detection.features.window import WINDOW_FEATURES, window_features
from fraud_detection.serving.artifact import FeatureSchema


def _log(rows: list[tuple[int, str, float, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["step", "type", "amount", "nameOrig", "nameDest"]
    )


def test_window_counts_only_the_last_h_steps():
    log = _log(
        [
            (1, "TRANSFER", 10.0, "C1", "C2"),
            (2, "TRANSFER", 20.0, "C1", "C2"),
            (3, "TRANSFER", 40.0, "C1", "C2"),
            (3, "CASH_OUT", 70.0, "C2", "C9"),
            (4, "PAYMENT", 5.0, "C1", "M1"),
        ]
    )
    features = window_features(log, window=2)
    # Step 3 sees steps 1 and 2; step 4 sees steps 2 and 3
    assert features["orig_window_transfer_count"].tolist() == [0, 1, 2, 0, 2]
    assert features["orig_window_transfer_sum"].tolist() == [0, 10, 30, 0, 60]
    assert features["dest_window_transfer_count"].tolist() == [0, 1, 2, 0, 0]
    assert features["dest_window_transfer_sum"].tolist() == [0, 10, 30, 0, 0]


def test_cash_out_sees_inflows_through_the_destination_role_only():
    log = _log([(1, "TRANSFER", 50.0, "C1", "C2"), (2, "CASH_OUT", 50.0, "C2", "C9")])
    features = window_features(log, window=1)
    assert features.loc[1, "orig_window_transfer_count"] == 0
    assert features.loc[1, "dest_window_transfer_count"] == 0


def test_window_requires_a_positive_length():
    log = _log([(1, "TRANSFER", 50.0, "C1", "C2")])
    with pytest.raises(ValueError, match="window"):
        window_features(log, window=0)
    with pytest.raises(ConfigError, match="window_steps"):
        FeaturesConfig(window_steps=-1)


def test_build_features_adds_the_group_only_when_enabled():
    log = generate_paysim_like(n_rows=2_000, n_steps=30, seed=3)
    off = build_features(log)
    on = build_features(log, FeaturesConfig(window_steps=6))
    assert not set(WINDOW_FEATURES) & set(off.columns)
    assert set(WINDOW_FEATURES) <= set(feature_columns(FeaturesConfig(window_steps=6)))
    assert on[list(WINDOW_FEATURES)].notna().all().all()
    pd.testing.assert_frame_equal(on[off.columns], off)


def test_schema_version_is_unchanged_when_the_window_is_off():
    schema = FeatureSchema.from_table(
        build_features(generate_paysim_like(n_rows=500, seed=1)),
        feature_columns(),
        FeaturesConfig(),
    )
    assert "window_steps" not in schema.to_dict()["feature_config"]
    restored = FeatureSchema.from_dict(schema.to_dict())
    assert restored.version == schema.version


def test_account_state_rejects_window_features():
    with pytest.raises(NotImplementedError, match="window"):
        AccountStateStore(FeaturesConfig(window_steps=3))


row = st.tuples(
    st.integers(1, 8),
    st.sampled_from(["TRANSFER", "CASH_OUT", "PAYMENT"]),
    st.floats(0, 1e6, allow_nan=False).map(lambda x: round(x, 2)),
    st.sampled_from(["C0", "C1", "C2"]),
    st.sampled_from(["C0", "C1", "C2", "M0"]),
)


@settings(max_examples=80, deadline=None)
@given(rows=st.lists(row, min_size=1, max_size=25), window=st.integers(1, 4))
def test_window_matches_a_direct_scan(rows, window):
    log = _log(rows)
    features = window_features(log, window)
    for role, column in (("orig", "nameOrig"), ("dest", "nameDest")):
        for i, current in log.iterrows():
            earlier = log[
                (log["type"] == "TRANSFER")
                & (log[column] == current[column])
                & (log["step"] < current["step"])
                & (log["step"] >= current["step"] - window)
            ]
            assert features.loc[i, f"{role}_window_transfer_count"] == len(earlier)
            np.testing.assert_allclose(
                features.loc[i, f"{role}_window_transfer_sum"],
                earlier["amount"].sum(),
                rtol=1e-9,
                atol=1e-6,
            )

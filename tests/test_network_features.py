import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import FeaturesConfig
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.features.network import (
    NETWORK_FEATURES,
    count_before,
    network_features,
)


@pytest.fixture
def chain() -> pd.DataFrame:
    # A and B pay M; M later cashes out; C pays M in the same step as the cash-out
    return pd.DataFrame(
        {
            "step": [1, 2, 2, 3, 3, 4],
            "type": [
                "TRANSFER",
                "PAYMENT",
                "TRANSFER",
                "CASH_OUT",
                "TRANSFER",
                "DEBIT",
            ],
            "nameOrig": ["A", "B", "A", "M", "C", "M"],
            "nameDest": ["M", "M", "M", "X", "M", "Y"],
        }
    )


def test_hand_built_chain(chain: pd.DataFrame) -> None:
    out = network_features(chain)
    assert out["dest_prior_distinct_senders"].tolist() == [0, 1, 1, 0, 2, 0]
    share = out["dest_prior_transfer_share"].to_numpy()
    np.testing.assert_allclose(share, [np.nan, 1.0, 1.0, np.nan, 2 / 3, np.nan])
    # M received three payments before step 3 and four before step 4
    assert out["orig_prior_inflow_count"].tolist() == [0, 0, 0, 3, 0, 4]
    assert out["orig_prior_transfer_inflows"].tolist() == [0, 0, 0, 2, 0, 3]


def test_count_before_matches_brute_force() -> None:
    rng = np.random.default_rng(4)
    event_keys = rng.choice(list("abcde"), size=300)
    event_steps = rng.integers(0, 20, size=300)
    weights = rng.random(300)
    query_keys = rng.choice(list("abcdef"), size=100)
    query_steps = rng.integers(0, 20, size=100)
    fast = count_before(event_keys, event_steps, weights, query_keys, query_steps)
    slow = [
        weights[(event_keys == k) & (event_steps < t)].sum()
        for k, t in zip(query_keys, query_steps, strict=True)
    ]
    np.testing.assert_allclose(fast, slow)


def test_row_order_does_not_matter(chain: pd.DataFrame) -> None:
    shuffled = chain.sample(frac=1.0, random_state=0)
    pd.testing.assert_frame_equal(
        network_features(shuffled).sort_index(), network_features(chain)
    )


def test_later_rows_do_not_change_earlier_features() -> None:
    df = generate_paysim_like(n_rows=3_000, fraud_rate=0.02, n_steps=60, seed=2)
    cutoff = 40
    full = network_features(df)
    past = df[df["step"] <= cutoff]
    pd.testing.assert_frame_equal(network_features(past), full.loc[past.index])


def test_feature_switch() -> None:
    off = feature_columns(FeaturesConfig())
    on = feature_columns(FeaturesConfig(network_features=True))
    assert not set(NETWORK_FEATURES) & set(off)
    assert set(on) - set(off) == set(NETWORK_FEATURES)
    assert len(on) == len(off) + len(NETWORK_FEATURES)
    df = generate_paysim_like(n_rows=500, seed=1)
    table = build_features(df, FeaturesConfig(network_features=True))
    assert set(NETWORK_FEATURES) <= set(table.columns)
    assert table[list(on)].shape == (500, len(on))

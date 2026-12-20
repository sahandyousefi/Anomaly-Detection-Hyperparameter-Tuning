"""Property-based checks that point-in-time features only look backwards.

Every log is split at a cutoff step ``k``. Rows up to ``k`` form the early
block, and whatever happens after ``k`` (rows changed, removed, added, or
reordered) must leave the features of the early block unchanged.
"""

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from fraud_detection.config import FeaturesConfig
from fraud_detection.features.build import build_features, feature_columns

CONFIG = FeaturesConfig(
    history_length=2,
    network_features=True,
    second_order_network=True,
    window_steps=2,
    pass_through_steps=2,
)
FEATURES = feature_columns(CONFIG)
CUTOFF = 4
TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
# Small pools so that accounts recur and every aggregate is exercised
CUSTOMERS = [f"C{i}" for i in range(4)]
DESTINATIONS = [*CUSTOMERS, "M0", "M1"]
COLUMNS = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
)

money = st.floats(min_value=0, max_value=1e6, allow_nan=False).map(
    lambda x: round(x, 2)
)


def rows(min_step: int, max_step: int, max_size: int) -> st.SearchStrategy:
    row = st.fixed_dictionaries(
        {
            "step": st.integers(min_step, max_step),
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
    return st.lists(row, max_size=max_size)


def to_log(records: list[dict], start: int = 0) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records, columns=list(COLUMNS))
    frame = frame.astype({"step": "int64", "isFraud": "int64"})
    frame["isFlaggedFraud"] = 0
    frame.index = pd.RangeIndex(start, start + len(frame))
    return frame


def early_and_later(early: list[dict], later: list[dict]) -> pd.DataFrame:
    head = to_log(sorted(early, key=lambda r: r["step"]))
    tail = to_log(later, start=len(head))
    return pd.concat([head, tail])


def early_features(log: pd.DataFrame, n_early: int) -> pd.DataFrame:
    return build_features(log, CONFIG)[FEATURES].iloc[:n_early]


early_rows = rows(1, CUTOFF, max_size=14).filter(bool)
later_rows = rows(CUTOFF + 1, CUTOFF + 4, max_size=10)


@settings(max_examples=60, deadline=None)
@given(early=early_rows, later=later_rows, replacement=later_rows)
def test_changing_later_rows_leaves_earlier_features_unchanged(
    early, later, replacement
):
    original = early_and_later(early, sorted(later, key=lambda r: r["step"]))
    changed = early_and_later(early, sorted(replacement, key=lambda r: r["step"]))
    pd.testing.assert_frame_equal(
        early_features(original, len(early)), early_features(changed, len(early))
    )


@settings(max_examples=60, deadline=None)
@given(early=early_rows, later=later_rows, data=st.data())
def test_reordering_later_rows_leaves_earlier_features_unchanged(early, later, data):
    reordered = data.draw(st.permutations(later))
    original = early_and_later(early, sorted(later, key=lambda r: r["step"]))
    shuffled = early_and_later(early, reordered)
    pd.testing.assert_frame_equal(
        early_features(original, len(early)), early_features(shuffled, len(early))
    )


@settings(max_examples=60, deadline=None)
@given(early=early_rows, later=later_rows)
def test_dropping_later_rows_matches_the_truncated_log(early, later):
    full = early_and_later(early, sorted(later, key=lambda r: r["step"]))
    truncated = early_and_later(early, [])
    pd.testing.assert_frame_equal(
        early_features(full, len(early)), early_features(truncated, len(early))
    )


@settings(max_examples=60, deadline=None)
@given(early=early_rows, data=st.data())
def test_features_ignore_labels(early, data):
    log = early_and_later(early, [])
    labels = data.draw(
        st.lists(st.integers(0, 1), min_size=len(log), max_size=len(log))
    )
    relabelled = log.assign(isFraud=labels)
    pd.testing.assert_frame_equal(
        build_features(log, CONFIG)[FEATURES],
        build_features(relabelled, CONFIG)[FEATURES],
    )

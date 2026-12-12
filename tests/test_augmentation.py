from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import load_config
from fraud_detection.data.split import time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.augmentation import (
    COPY_PARTS,
    augment_training_fold,
    copy_row_weights,
    draw_delays,
    draw_edits,
    evasion_copies,
    random_evasion_copies,
)
from fraud_detection.evaluation.evasion import (
    cash_out_delays,
    fraud_transfers_between,
)
from fraud_detection.features.build import build_features

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def setup():
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    df = generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=60, seed=5)

    def build(log: pd.DataFrame) -> pd.DataFrame:
        return build_features(log, config.features, config.data.time_column)

    split = time_split(build(df), config.split, config.data.time_column)
    return df, split, build


def _train_transfers(df, split):
    bounds = split.boundaries
    return fraud_transfers_between(df, bounds.train_start, bounds.train_end)


def test_copies_hold_the_parts_of_every_training_fraud_transfer(setup):
    df, split, build = setup
    transfers = _train_transfers(df, split)
    copies = evasion_copies(df, split, build, n_parts=3)
    assert len(copies) == 3 * len(transfers)
    assert (copies["isFraud"] == 1).all()
    assert (copies["type"].astype(str) == "TRANSFER").all()
    assert copies["amount"].sum() == pytest.approx(df.loc[transfers, "amount"].sum())
    assert list(copies.columns) == [*split.train.columns, COPY_PARTS]
    assert (copies[COPY_PARTS] == 3).all()


def test_spread_copies_stay_in_the_training_fold(setup):
    df, split, build = setup
    copies = evasion_copies(df, split, build, n_parts=4, n_steps=4)
    bounds = split.boundaries
    assert copies["step"].between(bounds.train_start, bounds.train_end).all()
    single = evasion_copies(df, split, build, n_parts=4, n_steps=1)
    assert copies["step"].nunique() > single["step"].nunique()


def test_cap_only_copies_split_transfers(setup):
    df, split, build = setup
    transfers = _train_transfers(df, split)
    cap = float(df.loc[transfers, "amount"].median())
    copies = evasion_copies(df, split, build, n_parts=2, cap=cap)
    assert copies["amount"].max() <= cap + 0.01


def test_copies_reject_single_parts(setup):
    df, split, build = setup
    with pytest.raises(ValueError, match="at least 2"):
        evasion_copies(df, split, build, n_parts=1)


def test_augmentation_leaves_validation_and_test_unchanged(setup):
    df, split, build = setup
    copies = evasion_copies(df, split, build, n_parts=2, n_steps=2)
    augmented = augment_training_fold(split, copies)
    assert len(augmented.train) == len(split.train) + len(copies)
    assert augmented.train.index.is_unique
    assert augmented.train["step"].is_monotonic_increasing
    assert augmented.validation.equals(split.validation)
    assert augmented.test.equals(split.test)
    original = augmented.train.loc[split.train.index]
    pd.testing.assert_frame_equal(original, split.train)
    assert augmented.train["isFraud"].sum() == (
        split.train["isFraud"].sum() + len(copies)
    )


def test_augmentation_rejects_rows_outside_the_training_fold(setup):
    _, split, _ = setup
    outside = split.validation.head(1)
    with pytest.raises(ValueError, match="within the training fold"):
        augment_training_fold(split, outside)
    with pytest.raises(ValueError, match="lack training columns"):
        augment_training_fold(split, split.train[["step"]].head(1))


def test_no_copy_without_training_frauds(setup):
    df, split, build = setup
    legitimate = df.assign(isFraud=np.zeros(len(df), dtype=int))
    with pytest.raises(ValueError, match="no fraudulent transfer"):
        evasion_copies(legitimate, split, build, n_parts=2)


def test_copy_weights_give_each_transfer_one_row(setup):
    df, split, build = setup
    transfers = _train_transfers(df, split)
    cap = float(df.loc[transfers, "amount"].median())
    copies = evasion_copies(df, split, build, n_parts=2, n_steps=2, cap=cap)
    weights = copy_row_weights(split, copies)
    augmented = augment_training_fold(split, copies)
    assert weights.index.sort_values().equals(augmented.train.index.sort_values())
    assert (weights.loc[split.train.index] == 1).all()
    added = weights.drop(split.train.index)
    assert added.sum() == pytest.approx(len(transfers))
    assert set(np.round(1 / added, 6)) == set(copies[COPY_PARTS].astype(float))


def test_copy_weights_need_the_part_counts(setup):
    _, split, _ = setup
    with pytest.raises(ValueError, match="copy_parts"):
        copy_row_weights(split, split.train.head(2))


def test_drawn_edits_come_from_the_given_sets(setup):
    df, split, _ = setup
    transfers = _train_transfers(df, split)
    parts, steps = draw_edits(transfers, (2, 4, 8), (1, 3), seed=7)
    assert parts.index.equals(transfers) and steps.index.equals(transfers)
    assert set(parts) <= {2, 4, 8} and set(steps) <= {1, 3}
    assert len(set(parts)) > 1
    again, _ = draw_edits(transfers, (2, 4, 8), (1, 3), seed=7)
    pd.testing.assert_series_equal(parts, again)


def test_drawn_edits_reject_invalid_sets(setup):
    df, split, _ = setup
    transfers = _train_transfers(df, split)
    with pytest.raises(ValueError, match="empty"):
        draw_edits(transfers, (), (1,), seed=0)
    with pytest.raises(ValueError, match="parts"):
        draw_edits(transfers, (1, 2), (1,), seed=0)
    with pytest.raises(ValueError, match="steps"):
        draw_edits(transfers, (2,), (0,), seed=0)


def test_random_copies_follow_the_drawn_parts(setup):
    df, split, build = setup
    transfers = _train_transfers(df, split)
    copies = random_evasion_copies(df, split, build, (2, 5), (1, 2), seed=3)
    parts, _ = draw_edits(transfers, (2, 5), (1, 2), seed=3)
    assert len(copies) == parts.sum()
    assert sorted(copies[COPY_PARTS].unique()) == [2, 5]
    assert copies["amount"].sum() == pytest.approx(df.loc[transfers, "amount"].sum())
    bounds = split.boundaries
    assert copies["step"].between(bounds.train_start, bounds.train_end).all()
    weights = copy_row_weights(split, copies).drop(split.train.index)
    assert weights.sum() == pytest.approx(len(transfers))


def test_one_drawn_choice_equals_the_fixed_edit(setup):
    df, split, build = setup
    drawn = random_evasion_copies(df, split, build, (3,), (2,), seed=0)
    fixed = evasion_copies(df, split, build, n_parts=3, n_steps=2)
    pd.testing.assert_frame_equal(drawn, fixed)


def _moved_cash_outs(df, split, delays):
    per_cash_out = cash_out_delays(df, delays)
    steps = df.loc[per_cash_out.index, "step"]
    return int(((per_cash_out > 0) & (steps < split.boundaries.train_end)).sum())


def test_delayed_copies_add_the_moved_cash_outs(setup):
    df, split, build = setup
    transfers = _train_transfers(df, split)
    copies = evasion_copies(df, split, build, n_parts=2, delay=3)
    cash_outs = copies[copies["type"] == "CASH_OUT"]
    parts = copies[copies["type"] == "TRANSFER"]
    assert len(parts) == 2 * len(transfers)
    expected = _moved_cash_outs(df, split, pd.Series(3, index=transfers))
    assert 0 < len(cash_outs) == expected
    assert (cash_outs[COPY_PARTS] == 1).all()
    assert (cash_outs["isFraud"] == 1).all()
    # A delayed cash-out sees the inflow of its event
    assert (cash_outs["orig_prior_transfer_inflows"] > 0).all()
    bounds = split.boundaries
    assert copies["step"].between(bounds.train_start, bounds.train_end).all()
    weights = copy_row_weights(split, copies).drop(split.train.index)
    assert weights.sum() == pytest.approx(len(transfers) + len(cash_outs))


def test_delay_alone_copies_only_cash_outs(setup):
    df, split, build = setup
    copies = evasion_copies(df, split, build, n_parts=1, delay=2)
    assert len(copies) > 0
    assert (copies["type"] == "CASH_OUT").all()
    with pytest.raises(ValueError, match="non-negative"):
        evasion_copies(df, split, build, n_parts=2, delay=-1)


def test_drawn_delays_come_from_the_given_set(setup):
    df, split, _ = setup
    transfers = _train_transfers(df, split)
    delays = draw_delays(transfers, (0, 2, 5), seed=4)
    assert delays.index.equals(transfers)
    assert set(delays.unique()) <= {0, 2, 5}
    # Drawing delays leaves the parts and steps of the same seed unchanged
    parts, steps = draw_edits(transfers, (2, 4), (1, 3), seed=4)
    again = draw_edits(transfers, (2, 4), (1, 3), seed=4)
    assert parts.equals(again[0]) and steps.equals(again[1])
    with pytest.raises(ValueError, match="must not be empty"):
        draw_delays(transfers, (), seed=0)
    with pytest.raises(ValueError, match="non-negative"):
        draw_delays(transfers, (-1, 2), seed=0)


def test_random_copies_follow_the_drawn_delays(setup):
    df, split, build = setup
    transfers = _train_transfers(df, split)
    copies = random_evasion_copies(
        df, split, build, (2,), (1,), seed=3, delay_choices=(0, 4)
    )
    delays = draw_delays(transfers, (0, 4), seed=3)
    cash_outs = copies[copies["type"] == "CASH_OUT"]
    assert len(cash_outs) == _moved_cash_outs(df, split, delays)


def test_one_drawn_delay_equals_the_fixed_delay(setup):
    df, split, build = setup
    drawn = random_evasion_copies(
        df, split, build, (3,), (2,), seed=0, delay_choices=(2,)
    )
    fixed = evasion_copies(df, split, build, n_parts=3, n_steps=2, delay=2)
    pd.testing.assert_frame_equal(drawn, fixed)

from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import load_config
from fraud_detection.data.split import time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.augmentation import COPY_PARTS, edit_copies
from fraud_detection.evaluation.evasion import fraud_transfers_between
from fraud_detection.evaluation.events import fraud_events
from fraud_detection.evaluation.iterated_response import (
    UNEDITED,
    iterated_best_response,
    response_edits,
    step_blocks,
    with_unedited,
)
from fraud_detection.evasion import fit_on_split
from fraud_detection.features.build import build_features, feature_columns

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}


@pytest.fixture(scope="module")
def setup():
    df = generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=60, seed=5)
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config = replace(config, model=replace(config.model, params=PARAMS))
    features = feature_columns(config.features)

    def build(log: pd.DataFrame) -> pd.DataFrame:
        return build_features(log, config.features, config.data.time_column)

    split = time_split(build(df), config.split, config.data.time_column)
    return df, config, features, build, split


@dataclass(frozen=True)
class AmountRule:
    """Flags transfers at least as large as the median training fraud transfer."""

    cutoff: float

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        large = X["amount"].to_numpy() >= self.cutoff
        return (large & (X["type"] == "TRANSFER").to_numpy()).astype("float64")


RULE_INPUTS = ["amount", "type"]


def fit_amount_rule(split):
    train = split.train
    fraud = (train["isFraud"] == 1) & (train["type"] == "TRANSFER")
    return AmountRule(float(train.loc[fraud, "amount"].median())), 0.5


def _training_transfers(df, split):
    bounds = split.boundaries
    return fraud_transfers_between(df, bounds.train_start, bounds.train_end)


def test_budget_gains_the_unedited_setting_once():
    assert with_unedited([(2, 1, 0), (1, 1, 0), (2, 1, 0)]) == [UNEDITED, (2, 1, 0)]
    with pytest.raises(ValueError, match="triple"):
        with_unedited([(2, 1)])


def test_step_blocks_cover_the_training_fold(setup):
    bounds = setup[4].boundaries
    blocks = step_blocks(bounds, 3)
    assert blocks[0][0] == bounds.train_start
    assert blocks[-1][1] == bounds.train_end
    for (_, end), (start, _) in pairwise(blocks):
        assert start == end + 1
    with pytest.raises(ValueError, match="n_blocks"):
        step_blocks(bounds, 1)


def test_response_edits_keep_edits_that_change_the_log():
    events = pd.Series([0, 0, 1, 1, 2, 2], index=[10, 11, 12, 13, 14, 15])
    cheapest = pd.Series([(4, 2, 0), None, UNEDITED], index=[0, 1, 2], dtype=object)
    edits = response_edits(cheapest, events, pd.Index([10, 12, 14]))
    assert edits.to_dict() == {10: (4, 2, 0)}


def test_edit_copies_follow_each_transfer_edit(setup):
    df, _, _, build, split = setup
    transfers = _training_transfers(df, split)[:2]
    edits = pd.Series([(3, 1, 0), (2, 2, 0)], index=transfers, dtype=object)
    copies = edit_copies(df, split, build, edits)
    assert sorted(copies[COPY_PARTS].tolist()) == [2, 2, 3, 3, 3]
    assert (copies["isFraud"] == 1).all()
    with pytest.raises(ValueError, match="not fraud transfers"):
        edit_copies(df, split, build, pd.Series([(2, 1, 0)], index=[-1]))


def test_first_round_matches_the_reference_detector(setup):
    df, config, features, build, split = setup
    budget = [(2, 1, 0), (4, 2, 1)]

    def fit(fold_split):
        return fit_on_split(fold_split, config, features)

    history = iterated_best_response(df, split, build, features, fit, budget, 1)
    assert history[0].round == 0 and history[0].copies == 0
    assert history[0].threshold == fit_on_split(split, config, features)[1]
    events = fraud_events(df)
    expected = events.loc[_training_transfers(df, split)].unique()
    for r in history:
        assert set(r.cheapest.index) == set(expected)
        assert set(r.cheapest.dropna()) <= {UNEDITED, *budget}


def test_iteration_stops_when_no_edit_is_available(setup):
    df, config, features, build, split = setup
    calls = []

    def fit(fold_split):
        calls.append(1)
        return fit_on_split(fold_split, config, features)

    history = iterated_best_response(df, split, build, features, fit, [], 3)
    # The full fit and the three cross-fits of round 0, then no refit
    assert len(history) == 1 and len(calls) == 4
    with pytest.raises(ValueError, match="rounds"):
        iterated_best_response(df, split, build, features, fit, [], -1)


def test_refits_respond_to_the_edits_that_evade(setup):
    df, _, _, build, split = setup
    sizes: list[int] = []

    def fit(fold_split):
        sizes.append(len(fold_split.train))
        return fit_amount_rule(fold_split)

    budget = [(2, 1, 0), (4, 1, 0), (8, 1, 0)]
    history = iterated_best_response(df, split, build, RULE_INPUTS, fit, budget, 3)
    assert len(history) == 4
    copies = [r.copies for r in history]
    assert all(a < b for a, b in pairwise(copies))
    # Copies of smaller parts lower the cutoff, so fewer thefts evade unedited
    unedited = [int(sum(e == UNEDITED for e in r.cheapest)) for r in history]
    assert unedited[-1] < unedited[0]
    assert history[-1].model.cutoff < history[0].model.cutoff
    # One full refit and three cross-fits per round
    full = [n for n in sizes if n >= len(split.train)]
    assert full == [len(split.train) + c for c in copies]
    assert len(sizes) == len(history) * 4


BUDGET = [(2, 1, 0), (4, 1, 0), (8, 1, 0)]


def test_weighted_copies_add_one_transfer_per_evading_theft(setup):
    df, _, _, build, split = setup
    seen: list[tuple[pd.Index, pd.Series]] = []

    def fit(fold_split, weights=None):
        if weights is not None:
            seen.append((fold_split.train.index, weights))
        return fit_amount_rule(fold_split)

    history = iterated_best_response(
        df, split, build, RULE_INPUTS, fit, BUDGET, 1, weighted_copies=True
    )
    # Round 1: one full refit and three cross-fits, all weighted
    assert len(seen) == 4
    for index, weights in seen:
        assert set(index) == set(weights.index)
    full = seen[0][1]
    originals = full.index.isin(split.train.index)
    assert (full[originals] == 1).all()
    transfers = _training_transfers(df, split)
    edits = response_edits(history[0].cheapest, fraud_events(df), transfers)
    assert (~originals).sum() == history[1].copies
    assert full[~originals].sum() == pytest.approx(len(edits))


def test_replaced_copies_hold_the_latest_response_only(setup):
    df, _, _, build, split = setup

    def run(accumulate: bool):
        return iterated_best_response(
            df,
            split,
            build,
            RULE_INPUTS,
            fit_amount_rule,
            BUDGET,
            2,
            accumulate=accumulate,
        )

    replaced, accumulated = run(False), run(True)
    events = fraud_events(df)
    transfers = _training_transfers(df, split)
    for before, after in pairwise(replaced):
        edits = response_edits(before.cheapest, events, transfers)
        # Without a delay or cap, a transfer adds as many rows as it has parts
        assert after.copies == sum(m for m, _, _ in edits)
    assert replaced[1].copies == accumulated[1].copies
    assert replaced[2].copies < accumulated[2].copies

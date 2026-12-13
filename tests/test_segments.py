from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.segments import (
    AMOUNT_BAND_LABELS,
    HISTORY_LEVELS,
    SEGMENT_COLUMNS,
    account_history,
    amount_band,
    segment_frame,
    segment_metrics,
    training_overlap,
)
from fraud_detection.features.build import build_features


def test_amount_band_edges_are_closed_on_the_left() -> None:
    bands = amount_band(pd.Series([0.0, 9_999.99, 10_000.0, 200_000.0, 5e6]))
    assert bands.tolist() == ["<10k", "<10k", "10k-100k", "200k-1M", ">=1M"]
    assert list(bands.cat.categories) == list(AMOUNT_BAND_LABELS)


def test_account_history_levels() -> None:
    history = account_history(pd.Series([0, 3, 0, 2]), pd.Series([0, 0, 1, 5]))
    assert history.tolist() == ["none", "orig_only", "dest_only", "both"]
    assert list(history.cat.categories) == list(HISTORY_LEVELS)


def test_training_overlap_counts_either_role_as_seen() -> None:
    training = pd.DataFrame({"nameOrig": ["C1", "C2"], "nameDest": ["C3", "M1"]})
    test = pd.DataFrame(
        {
            "nameOrig": ["C9", "C3", "C8", "C2"],
            "nameDest": ["C7", "C6", "C1", "M1"],
        },
        index=[10, 11, 12, 13],
    )
    overlap = training_overlap(test, training)
    assert overlap.tolist() == ["none", "orig_only", "dest_only", "both"]
    assert list(overlap.cat.categories) == list(HISTORY_LEVELS)
    assert overlap.index.tolist() == [10, 11, 12, 13]


@pytest.fixture
def scored_table() -> tuple[pd.DataFrame, np.ndarray]:
    df = generate_paysim_like(n_rows=5_000, fraud_rate=0.02, n_steps=80, seed=7)
    table = build_features(df)
    rng = np.random.default_rng(0)
    score = np.clip(0.5 * table["isFraud"] + rng.normal(0.2, 0.2, len(table)), 0, 1)
    return table, score.to_numpy()


def test_segment_frame_covers_every_row(scored_table) -> None:
    table, _ = scored_table
    segments = segment_frame(table)
    assert list(segments.columns) == ["type", "amount_band", "account_history"]
    assert segments.notna().all().all()
    assert set(segments["type"]) <= set(table["type"].astype(str))


def test_training_overlap_is_added_when_the_training_fold_is_given(
    scored_table,
) -> None:
    table, _ = scored_table
    cut = table["step"].quantile(0.7)
    training, test = table[table["step"] <= cut], table[table["step"] > cut]
    segments = segment_frame(test, training)

    assert list(segments.columns)[-1] == "training_overlap"
    assert segments["training_overlap"].notna().all()
    # An originator that sent money in training has outgoing history later on
    sent_in_training = test["nameOrig"].isin(training["nameOrig"])
    seen = segments["training_overlap"].isin(["orig_only", "both"])
    assert (seen | ~sent_in_training).all()
    assert (test.loc[sent_in_training, "orig_prior_count"] > 0).all()


def test_segment_counts_add_up_to_the_fold(scored_table) -> None:
    table, score = scored_table
    y = table["isFraud"].to_numpy()
    report = segment_metrics(y, score, segment_frame(table), 0.5, 1.0, 25.0)

    assert list(report.columns) == list(SEGMENT_COLUMNS)
    overall = report.iloc[0]
    assert (overall["dimension"], overall["segment"]) == ("all", "all")
    assert overall["pr_auc"] == pytest.approx(pr_auc(y, score))
    for _, cells in report[report["dimension"] != "all"].groupby("dimension"):
        assert cells["n"].sum() == len(y)
        assert cells["positives"].sum() == y.sum()
        assert cells["flagged"].sum() == (score >= 0.5).sum()


def test_cells_without_enough_frauds_have_no_ranking_metrics() -> None:
    y = np.array([0, 0, 1, 0, 0, 0, 1, 1, 1, 0])
    score = np.linspace(0.1, 0.9, 10)
    segments = pd.DataFrame({"type": ["PAYMENT"] * 5 + ["TRANSFER"] * 5})
    report = segment_metrics(y, score, segments, 0.5, 1.0, 10.0, min_positives=3)
    cells = report.set_index("segment")

    assert np.isnan(cells.loc["PAYMENT", "pr_auc"])
    assert cells.loc["PAYMENT", "positives"] == 1
    assert cells.loc["TRANSFER", "positives"] == 3
    assert np.isfinite(cells.loc["TRANSFER", "pr_auc"])
    assert cells.loc["TRANSFER", "recall"] == pytest.approx(1.0)


def test_empty_levels_are_omitted() -> None:
    segments = pd.DataFrame({"amount_band": amount_band(pd.Series([50.0, 75.0]))})
    report = segment_metrics([0, 1], [0.2, 0.8], segments, 0.5, 1.0, 1.0)
    assert report["segment"].tolist() == ["all", "<10k"]


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="equal length"):
        segment_metrics([0, 1], [0.1, 0.9], pd.DataFrame({"type": ["A"]}), 0.5, 1, 1)

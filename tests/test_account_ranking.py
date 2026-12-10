import math

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.account_ranking import (
    AGGREGATIONS,
    account_ranking_report,
    account_scores,
    mule_labels,
    r_precision,
)


def _row(type_, orig, dest, fraud=0):
    return {"type": type_, "nameOrig": orig, "nameDest": dest, "isFraud": fraud}


@pytest.fixture
def fold() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _row("TRANSFER", "C1", "M1", 1),
            _row("CASH_OUT", "M1", "C9", 1),
            _row("TRANSFER", "C2", "A1"),
            _row("TRANSFER", "C3", "A1"),
            _row("PAYMENT", "C4", "P1"),
            _row("TRANSFER", "C5", "A2"),
        ]
    )


SCORES = np.array([0.9, 0.8, 0.5, 0.5, 0.99, 0.1])


def test_candidates_are_transfer_receivers(fold):
    labels = mule_labels(fold)
    assert list(labels.index) == ["A1", "A2", "M1"]
    assert list(labels) == [0, 0, 1]


def test_aggregations(fold):
    accounts = mule_labels(fold).index
    top = account_scores(fold, SCORES, accounts, "max")
    assert top.to_dict() == {"A1": 0.5, "A2": 0.1, "M1": 0.9}
    mean = account_scores(fold, SCORES, accounts, "mean")
    assert mean["A1"] == pytest.approx(0.5)
    either = account_scores(fold, SCORES, accounts, "noisy_or")
    assert either["A1"] == pytest.approx(0.75)
    assert either["M1"] == pytest.approx(0.9)


def test_outgoing_rows_can_be_pooled(fold):
    accounts = mule_labels(fold).index
    mean = account_scores(fold, SCORES, accounts, "mean", include_outgoing=True)
    assert mean["M1"] == pytest.approx(0.85)
    either = account_scores(fold, SCORES, accounts, "noisy_or", True)
    assert either["M1"] == pytest.approx(1 - 0.1 * 0.2)


def test_noisy_or_is_finite_for_certain_rows(fold):
    accounts = mule_labels(fold).index
    scores = np.where(SCORES > 0.85, 1.0, SCORES)
    either = account_scores(fold, scores, accounts, "noisy_or")
    assert np.isfinite(either).all()
    assert either["M1"] == pytest.approx(1.0)


def test_invalid_requests(fold):
    accounts = mule_labels(fold).index
    with pytest.raises(ValueError, match="Unknown aggregation"):
        account_scores(fold, SCORES, accounts, "median")
    with pytest.raises(ValueError, match="one score per row"):
        account_scores(fold, SCORES[:3], accounts)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        account_scores(fold, SCORES * 2, accounts, "noisy_or")


def test_r_precision():
    assert r_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(0.5)
    assert r_precision([1, 1, 0], [0.9, 0.8, 0.1]) == 1.0
    assert math.isnan(r_precision([0, 0], [0.3, 0.2]))


def test_report_on_the_toy_fold(fold):
    report = account_ranking_report(fold, SCORES)
    assert report["accounts"] == 3
    assert report["mule_accounts"] == 1
    assert report["mule_share"] == pytest.approx(1 / 3)
    for aggregation in AGGREGATIONS:
        assert report[aggregation]["pr_auc"] == pytest.approx(1.0)
        assert report[aggregation]["r_precision"] == pytest.approx(1.0)


def test_report_needs_both_kinds_of_account(fold):
    assert account_ranking_report(fold.assign(isFraud=0), SCORES) is None


def test_oracle_transfer_scores_rank_synthetic_mules_first():
    df = generate_paysim_like(n_rows=3_000, fraud_rate=0.02, n_steps=40, seed=3)
    oracle = (df["isFraud"] == 1) & (df["type"] == "TRANSFER")
    report = account_ranking_report(df, oracle.to_numpy(dtype=float))
    assert report["mule_accounts"] > 0
    assert report["max"]["pr_auc"] == pytest.approx(1.0)
    assert report["max"]["r_precision"] == pytest.approx(1.0)


def test_pooling_outgoing_rows_lifts_victims():
    fold = pd.DataFrame(
        [
            _row("TRANSFER", "V1", "M1", 1),
            _row("TRANSFER", "C2", "V1"),
            _row("TRANSFER", "C3", "A1"),
        ]
    )
    scores = np.array([0.9, 0.2, 0.3])
    accounts = mule_labels(fold).index
    receiving = account_scores(fold, scores, accounts)
    pooled = account_scores(fold, scores, accounts, include_outgoing=True)
    assert receiving["V1"] == pytest.approx(0.2)
    assert pooled["V1"] == pytest.approx(0.9)

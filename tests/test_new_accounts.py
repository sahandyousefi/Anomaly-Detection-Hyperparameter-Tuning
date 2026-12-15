import math

import numpy as np
import pandas as pd
import pytest

from fraud_detection.evaluation.new_accounts import (
    group_recall_difference,
    new_account_report,
    new_destinations,
)

TRAINING = pd.DataFrame({"nameOrig": ["A", "B"], "nameDest": ["M", "S"]})


def _test_fold() -> pd.DataFrame:
    rows = [
        # Theft through M, which training saw; its cash-out goes to a new account
        (1, "TRANSFER", "V1", "M", 1),
        (1, "CASH_OUT", "M", "X1", 1),
        # Theft through N, unknown to training; its cash-out goes to a seen account
        (2, "TRANSFER", "V2", "N", 1),
        (2, "CASH_OUT", "N", "S", 1),
        (3, "PAYMENT", "A", "S", 0),
        (3, "PAYMENT", "V3", "S2", 0),
        # B is known to training as an originator only
        (4, "TRANSFER", "V4", "B", 0),
    ]
    columns = ["step", "type", "nameOrig", "nameDest", "isFraud"]
    return pd.DataFrame(rows, columns=columns, index=range(50, 57))


def test_destination_counts_as_seen_in_either_role():
    fold = _test_fold()
    expected = [False, True, True, False, False, True, False]
    assert new_destinations(fold, TRAINING).tolist() == expected


def test_report_splits_rows_and_events():
    fold = _test_fold()
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.0, 0.7, 0.3])
    report = new_account_report(fold, TRAINING, scores, scores >= 0.5)
    new, seen = report["new"], report["seen"]
    assert (new["rows"], new["frauds"], new["alerts"]) == (3, 2, 2)
    assert (seen["rows"], seen["frauds"], seen["alerts"]) == (4, 2, 1)
    assert new["recall"] == seen["recall"] == 0.5
    assert new["precision"] == 0.5
    assert seen["precision"] == 1.0
    # The theft through M is detected and the theft through N is missed
    assert (new["events"], seen["events"]) == (1, 1)
    assert (new["event_recall"], seen["event_recall"]) == (0.0, 1.0)
    assert report["recall_difference"]["estimate"] == 0.0
    assert report["event_recall_difference"]["estimate"] == -1.0


def test_report_without_resampling_or_fraud():
    fold = _test_fold()
    scores = np.zeros(len(fold))
    report = new_account_report(fold, TRAINING, scores, scores, n_resamples=0)
    assert set(report) == {"new", "seen"}
    assert math.isnan(report["new"]["precision"])
    legitimate = fold.assign(isFraud=0)
    assert new_account_report(legitimate, TRAINING, scores, scores) is None


def test_difference_matches_an_explicit_resample():
    rng = np.random.default_rng(3)
    n = 200
    steps = rng.integers(0, 12, n)
    group = rng.random(n) < 0.4
    hit = rng.random(n) < np.where(group, 0.3, 0.7)
    fold_steps = np.arange(15)
    interval = group_recall_difference(
        hit, group, steps, fold_steps, n_resamples=300, seed=9
    )
    assert interval.estimate == pytest.approx(hit[group].mean() - hit[~group].mean())

    draws = np.random.default_rng(9).multinomial(15, np.full(15, 1 / 15), size=300)
    replicates = []
    for m in draws:
        take = np.repeat(np.arange(n), m[steps])
        g, h = group[take], hit[take]
        replicates.append(h[g].mean() - h[~g].mean())
    expected = np.quantile(replicates, [0.025, 0.975])
    np.testing.assert_allclose([interval.lower, interval.upper], expected)


def test_difference_with_an_empty_group_is_undefined():
    interval = group_recall_difference([1, 0], [True, True], [1, 2], [1, 2, 3])
    assert math.isnan(interval.estimate)
    assert interval.n_valid == 0


def test_difference_rejects_inconsistent_inputs():
    with pytest.raises(ValueError, match="one detection"):
        group_recall_difference([1, 0], [True], [1, 2], [1, 2])
    with pytest.raises(ValueError, match="step of the fold"):
        group_recall_difference([1, 0], [True, False], [1, 9], [1, 2])
    with pytest.raises(ValueError, match="confidence"):
        group_recall_difference([1], [True], [1], [1, 2], confidence=1.0)

import math

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.evasion import route_and_spread
from fraud_detection.evaluation.events import (
    NO_EVENT,
    detected_events,
    event_report,
    fraud_events,
)

TYPES = np.array(
    ["TRANSFER", "CASH_OUT", "TRANSFER", "CASH_OUT", "PAYMENT", "CASH_OUT"]
)
EVENTS = np.array([0, 0, 1, 1, NO_EVENT, 2])
AMOUNTS = np.array([100.0, 100.0, 300.0, 300.0, 5.0, 50.0])


def test_event_report_counts_each_theft_once():
    decisions = np.array([1, 1, 0, 0, 1, 1])
    report = event_report(EVENTS, decisions, TYPES, AMOUNTS)
    assert report["events"] == 3
    assert report["detected_events"] == 2
    assert report["event_recall"] == pytest.approx(2 / 3)
    assert report["transfer_recall"] == pytest.approx(1 / 2)
    assert report["cash_out_recall"] == pytest.approx(2 / 3)
    # Event 2 has no transfer, so its stolen amount is its cash-out
    assert report["fraud_amount"] == pytest.approx(450.0)
    assert report["amount_recall"] == pytest.approx(150.0 / 450.0)
    # Three alerts on fraud rows for two detected events
    assert report["alerts_per_detected_event"] == pytest.approx(1.5)


def test_event_report_with_nothing_detected():
    report = event_report(EVENTS, np.zeros(6), TYPES, AMOUNTS)
    assert report["event_recall"] == 0
    assert report["amount_recall"] == 0
    assert math.isnan(report["alerts_per_detected_event"])


def test_event_report_accepts_series():
    report = event_report(
        pd.Series(EVENTS, index=range(10, 16)),
        pd.Series(np.ones(6)),
        pd.Series(TYPES),
        pd.Series(AMOUNTS),
    )
    assert report["event_recall"] == 1
    assert report["amount_recall"] == 1


def test_detected_events_marks_any_flagged_row():
    decisions = np.array([0, 1, 0, 0, 1, 1])
    detected = detected_events(EVENTS, decisions)
    assert list(detected.index) == [0, 1, 2]
    assert list(detected) == [True, False, True]


def test_detected_events_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="same length"):
        detected_events(EVENTS, np.zeros(3))


def _hops(*rows: tuple[int, str, str, str]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["step", "type", "nameOrig", "nameDest"])
    return df.assign(isFraud=1)


def test_gap_links_a_later_cash_out():
    df = _hops((1, "TRANSFER", "V", "M"), (3, "CASH_OUT", "M", "X"))
    assert fraud_events(df).tolist() == [0, 1]
    assert fraud_events(df, max_gap=1).tolist() == [0, 1]
    assert fraud_events(df, max_gap=2).tolist() == [0, 0]


def test_gap_never_links_an_earlier_outflow():
    df = _hops((1, "CASH_OUT", "M", "X"), (2, "TRANSFER", "V", "M"))
    assert fraud_events(df, max_gap=5).tolist() == [0, 1]


def test_same_step_pair_takes_precedence_over_an_earlier_inflow():
    df = _hops(
        (1, "TRANSFER", "V", "M"),
        (2, "TRANSFER", "W", "M"),
        (2, "CASH_OUT", "M", "X"),
        (3, "CASH_OUT", "M", "X"),
    )
    assert fraud_events(df).tolist() == [0, 1, 1, 2]
    assert fraud_events(df, max_gap=2).tolist() == [0, 1, 1, 0]


def test_negative_gap_is_rejected():
    with pytest.raises(ValueError, match="max_gap"):
        fraud_events(_hops((1, "TRANSFER", "V", "M")), max_gap=-1)


def test_larger_gaps_only_merge_events():
    rng = np.random.default_rng(11)
    n = 400
    accounts = rng.choice(list("abcdefgh"), size=(n, 2))
    df = pd.DataFrame(
        {
            "step": np.sort(rng.integers(1, 60, n)),
            "type": rng.choice(["TRANSFER", "CASH_OUT"], n),
            "nameOrig": accounts[:, 0],
            "nameDest": accounts[:, 1],
            "isFraud": rng.integers(0, 2, n),
        }
    )
    fraud = (df["isFraud"] == 1).to_numpy()
    previous = fraud_events(df, chains=True)
    for gap in (1, 2, 5):
        current = fraud_events(df, chains=True, max_gap=gap)
        assert current[fraud].groupby(previous[fraud]).nunique().eq(1).all()
        assert current[fraud].nunique() <= previous[fraud].nunique()
        assert (current[~fraud] == NO_EVENT).all()
        previous = current


@pytest.mark.parametrize("n_steps", [2, 4])
def test_multi_step_chains_form_one_event_each(n_steps):
    log = generate_paysim_like(
        n_rows=4_000, fraud_rate=0.02, n_steps=60, n_customers=10**7, seed=5
    )
    transfers = log.index[(log["isFraud"] == 1) & (log["type"] == "TRANSFER")]
    perturbed = route_and_spread(log, transfers, 3, n_steps)
    source = fraud_events(log).reindex(perturbed.source).to_numpy()
    fraud = source != NO_EVENT

    same_step = fraud_events(perturbed.log, chains=True).to_numpy()[fraud]
    assert len(np.unique(same_step)) > len(transfers)
    chained = fraud_events(perturbed.log, chains=True, max_gap=1).to_numpy()[fraud]
    pairs = pd.DataFrame({"source": source[fraud], "chain": chained})
    assert len(pairs.drop_duplicates()) == len(transfers)
    assert pairs["chain"].nunique() == pairs["source"].nunique() == len(transfers)

import math

import numpy as np
import pandas as pd
import pytest

from fraud_detection.evaluation.events import NO_EVENT, event_report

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

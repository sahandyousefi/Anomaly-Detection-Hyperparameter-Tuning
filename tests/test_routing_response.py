import math

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evaluation.evasion import (
    best_routing_response,
    routing_cost,
    routing_response_summary,
    share_receiving_accounts,
    theft_groups,
)
from fraud_detection.evaluation.events import NO_EVENT, fraud_events

UNROUTED = (0, 1, 1)
CHAIN = (1, 1, 1)
SPREAD_CHAIN = (1, 3, 1)
TWO_CHAINS = (1, 1, 2)


def _frame(columns: dict[tuple[int, int, int], list[bool]]) -> pd.DataFrame:
    frame = pd.DataFrame(columns, index=pd.Index([10, 11, 12, 13], name="event"))
    frame.columns = pd.Index(list(columns), tupleize_cols=False)
    return frame


def test_cost_orders_by_accounts_then_chains_then_steps():
    budget = [TWO_CHAINS, SPREAD_CHAIN, UNROUTED, CHAIN, (0, 1, 3)]
    assert sorted(budget, key=routing_cost) == [
        UNROUTED,
        (0, 1, 3),
        CHAIN,
        SPREAD_CHAIN,
        TWO_CHAINS,
    ]


def test_each_group_takes_the_cheapest_routing_that_hides_it():
    detected = _frame(
        {
            TWO_CHAINS: [False, False, False, False],
            UNROUTED: [True, True, True, False],
            SPREAD_CHAIN: [False, False, True, True],
            CHAIN: [True, False, True, True],
        }
    )
    groups = pd.Series([0, 0, 1, 1], index=detected.index)
    response = best_routing_response(detected, groups)
    table = response.groups
    assert table.loc[0, "routing"] == SPREAD_CHAIN
    assert table.loc[1, "routing"] == TWO_CHAINS
    assert table["hidden"].all()
    assert not response.detected.any()
    summary = routing_response_summary(response)
    assert summary["group_recall"] == 0.0
    assert summary["cheapest_routing"] == {SPREAD_CHAIN: 1, TWO_CHAINS: 1}


def test_a_group_that_cannot_hide_exposes_the_fewest_thefts():
    detected = _frame(
        {
            UNROUTED: [True, True, False, True],
            CHAIN: [True, False, True, True],
            SPREAD_CHAIN: [False, True, True, True],
        }
    )
    groups = pd.Series([0, 0, 1, 1], index=detected.index)
    response = best_routing_response(detected, groups)
    table = response.groups
    # Group 0 exposes one theft under two routings, and the cheaper one is kept
    assert table.loc[0, "routing"] == CHAIN
    assert table.loc[1, "routing"] == UNROUTED
    assert table["detected_events"].tolist() == [1, 1]
    assert not table["hidden"].any()
    assert response.detected.tolist() == [True, False, False, True]
    summary = routing_response_summary(response)
    assert summary["group_recall"] == 1.0
    assert summary["event_recall"] == pytest.approx(0.5)
    assert summary["cheapest_routing"] == {}


def test_events_missing_from_the_detections_count_as_hidden():
    detected = _frame({UNROUTED: [True, True, True, True]}).iloc[:2]
    groups = pd.Series([0, 1], index=pd.Index([10, 99], name="event"))
    response = best_routing_response(detected, groups)
    assert response.detected.tolist() == [True, False]
    assert response.groups["hidden"].tolist() == [False, True]
    with pytest.raises(ValueError, match="at least one routing"):
        best_routing_response(detected.iloc[:, :0], groups)


def test_empty_response_has_undefined_recall():
    detected = _frame({UNROUTED: [True, True, True, True]})
    groups = pd.Series([], index=pd.Index([], dtype="int64"), dtype="int64")
    summary = routing_response_summary(best_routing_response(detected, groups))
    assert summary["groups"] == 0
    assert math.isnan(summary["group_recall"])
    assert math.isnan(summary["event_recall"])


def test_groups_match_the_shared_receiving_accounts():
    log = generate_paysim_like(n_rows=3_000, fraud_rate=0.03, n_steps=40, seed=2)
    types = log["type"].astype(str)
    transfers = log.index[(log["isFraud"] == 1) & (types == "TRANSFER")]
    events = fraud_events(log)
    groups = theft_groups(log, transfers, 3, events)
    assert NO_EVENT not in groups.index
    sizes = groups.value_counts().sort_index()
    assert (sizes.iloc[:-1] == 3).all() and 1 <= sizes.iloc[-1] <= 3
    shared = share_receiving_accounts(log, transfers, 3).log.set_axis(log.index)
    receiver = shared.loc[transfers, "nameDest"].astype(str)
    by_event = pd.Series(receiver.to_numpy(), index=events.loc[transfers].to_numpy())
    # Apart from thefts whose victim is the shared account, a group has one receiver
    receivers = by_event.groupby(groups.reindex(by_event.index).to_numpy()).nunique()
    assert (receivers <= 2).all() and np.mean(receivers == 1) > 0.9
    with pytest.raises(ValueError, match="n_thefts"):
        theft_groups(log, transfers, 0, events)

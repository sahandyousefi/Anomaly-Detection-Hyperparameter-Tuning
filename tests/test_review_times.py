import numpy as np
import pytest

from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue
from fraud_detection.evaluation.review_times import (
    RANGE_METRICS,
    REVIEW_TIME_METRICS,
    compare_review_times,
    draw_factors,
    type_durations,
)


def _fold(n_steps: int = 400, seed: int = 0):
    # About 4.5 alerts arrive per step, against a capacity of 5
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(1, n_steps + 1), 15)
    scores = rng.random(len(steps))
    y = (rng.random(len(steps)) < 0.1).astype(int)
    amount = rng.lognormal(10, 1, len(steps))
    types = np.where(rng.random(len(steps)) < 0.5, "TRANSFER", "CASH_OUT")
    return y, scores, steps, amount, types


def test_type_durations_average_one_over_the_alerts() -> None:
    types = np.array(["TRANSFER", "CASH_OUT", "TRANSFER", "PAYMENT"])
    alerts = np.array([True, True, True, False])
    durations = type_durations(types, alerts, {"TRANSFER": 4.0})
    assert durations[alerts].mean() == pytest.approx(1.0)
    assert durations[0] / durations[1] == pytest.approx(4.0)
    # Types without an entry have relative time 1
    assert durations[1] == durations[3]


def test_factors_have_the_requested_moments() -> None:
    factors = draw_factors(400_000, 0.8, np.random.default_rng(1))
    assert factors.min() > 0
    assert factors.mean() == pytest.approx(1.0, abs=0.01)
    assert factors.std() == pytest.approx(0.8, abs=0.02)
    assert draw_factors(3, 0.0, np.random.default_rng(1)).tolist() == [1.0] * 3


def test_equal_row_reproduces_the_plain_queue() -> None:
    y, scores, steps, amount, types = _fold()
    table = compare_review_times(y, scores, steps, amount, types, 0.7, 5)
    plain = summarize_queue(simulate_queue(y, scores, steps, amount, 0.7, 5))
    assert table.index.tolist() == ["equal"]
    for metric in REVIEW_TIME_METRICS:
        assert table.loc["equal", metric] == pytest.approx(plain[metric])
    assert table.loc["equal", "mean_delay_lower":].isna().all()


def test_variable_review_times_lengthen_the_queue() -> None:
    # The mean wait of a single-server queue grows with the service-time variance
    y, scores, steps, amount, types = _fold()
    table = {
        cv: compare_review_times(
            y, scores, steps, amount, types, 0.7, 5, cv=cv, n_draws=30
        )
        for cv in (0.5, 2.0)
    }
    equal = table[0.5].loc["equal", "mean_delay"]
    assert equal < table[2.0].loc["random", "mean_delay"]
    assert (
        table[0.5].loc["random", "mean_delay"] < table[2.0].loc["random", "mean_delay"]
    )


def test_every_row_and_ordered_ranges() -> None:
    y, scores, steps, amount, types = _fold(100)
    arguments = (y, scores, steps, amount, types, 0.7, 5, {"TRANSFER": 2.0}, 1.0, 20)
    table = compare_review_times(*arguments, seed=3)
    assert table.index.tolist() == ["equal", "by_type", "random"]
    for metric in RANGE_METRICS:
        row = table.loc["random"]
        assert row[f"{metric}_lower"] <= row[metric] <= row[f"{metric}_upper"]
    assert table.equals(compare_review_times(*arguments, seed=3))


def test_no_alerts_and_invalid_settings() -> None:
    y, scores, steps, amount, types = _fold(10)
    table = compare_review_times(
        y, scores, steps, amount, types, 2.0, 5, {"TRANSFER": 2.0}, 1.0, 2
    )
    assert table["max_backlog"].eq(0).all()
    with pytest.raises(ValueError, match="n_draws"):
        compare_review_times(y, scores, steps, amount, types, 0.7, 5, n_draws=0)
    with pytest.raises(ValueError, match="positive"):
        type_durations(types, scores > 0.5, {"TRANSFER": 0.0})
    with pytest.raises(ValueError, match="cv"):
        draw_factors(3, -1.0, np.random.default_rng(0))

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.monitoring.change_detection import (
    detect_changes,
    detection_delay,
    markdown_section,
    page_hinkley,
    standardise,
    step_series,
)

SHIFT_STEP = 60


def test_constant_series_raises_no_alarm() -> None:
    result = page_hinkley(np.zeros(500))
    assert result.alarms == ()
    assert np.all(result.statistic == 0.0)


def test_statistic_matches_hand_computation() -> None:
    x = np.array([0.0, 0.0, 4.0, 4.0])
    # Running means 0, 0, 4/3, 2; deviations minus delta = 0.5.
    increments = np.array([-0.5, -0.5, 4 - 4 / 3 - 0.5, 4 - 2 - 0.5])
    m = np.cumsum(increments)
    expected = m - np.minimum.accumulate(np.minimum(m, 0.0))
    result = page_hinkley(x, delta=0.5, threshold=100.0)
    np.testing.assert_allclose(result.statistic, expected)


def test_upward_shift_is_detected_after_the_change() -> None:
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(size=150), rng.normal(1.5, 1.0, size=100)]
    result = page_hinkley(x)
    delay = detection_delay(result.alarms, 150)
    assert delay is not None and delay <= 15
    assert all(a >= 150 for a in result.alarms)


def test_downward_shift_needs_downward_test() -> None:
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(size=150), rng.normal(-1.5, 1.0, size=100)]
    assert detection_delay(page_hinkley(x, direction="down").alarms, 150) is not None
    assert detection_delay(page_hinkley(x, direction="up").alarms, 150) is None


def test_restart_allows_several_alarms() -> None:
    x = np.r_[np.zeros(20), np.full(20, 10.0), np.full(20, 20.0)]
    alarms = page_hinkley(x, delta=0.0, threshold=1.0).alarms
    assert len(alarms) >= 2
    assert alarms[0] == 20


def test_false_alarm_rate_on_stationary_noise_is_low() -> None:
    counts = [
        len(page_hinkley(np.random.default_rng(seed).normal(size=200)).alarms)
        for seed in range(30)
    ]
    assert np.mean(counts) < 0.5


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"direction": "left"}, "direction"),
        ({"delta": -1.0}, "delta"),
        ({"threshold": 0.0}, "threshold"),
    ],
)
def test_invalid_arguments_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        page_hinkley(np.zeros(3), **kwargs)


def test_nan_rejected() -> None:
    with pytest.raises(ValueError, match="NaN"):
        page_hinkley([0.0, np.nan])


def test_detection_delay() -> None:
    assert detection_delay([3, 12, 30], 10) == 2
    assert detection_delay([3], 10) is None


def test_step_series_aggregates_per_step() -> None:
    table = step_series([2, 1, 1, 2, 2], [0.9, 0.1, 0.6, 0.2, 0.5], threshold=0.5)
    assert list(table.index) == [1, 2]
    assert table.loc[1, "n"] == 2
    assert table.loc[1, "alert_rate"] == pytest.approx(0.5)
    assert table.loc[2, "alert_rate"] == pytest.approx(2 / 3)
    assert table.loc[2, "mean_score"] == pytest.approx(1.6 / 3)


def test_standardise_uses_reference_scale() -> None:
    reference = pd.Series([1.0, 3.0])
    z = standardise(reference, pd.Series([2.0 + np.sqrt(2.0)]))
    np.testing.assert_allclose(z, [-1 / np.sqrt(2), 1 / np.sqrt(2), 1.0])


def test_standardise_constant_reference_is_unscaled() -> None:
    z = standardise(pd.Series([0.0, 0.0]), pd.Series([0.25]))
    np.testing.assert_allclose(z, [0.0, 0.0, 0.25])


def _log_score(log: pd.DataFrame) -> np.ndarray:
    return np.log1p(log["amount"].to_numpy())


def _synthetic_periods(shift: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    log = generate_paysim_like(n_rows=6_000, n_steps=80, seed=3)
    log.loc[log["step"] >= SHIFT_STEP, "amount"] *= shift
    reference, current = log[log["step"] <= 50], log[log["step"] > 50]
    threshold = float(np.quantile(_log_score(reference), 0.95))
    return (
        step_series(reference["step"], _log_score(reference), threshold),
        step_series(current["step"], _log_score(current), threshold),
    )


def test_injected_shift_in_synthetic_log_is_detected() -> None:
    reference, current = _synthetic_periods(shift=3.0)
    table = detect_changes(reference, current).set_index(["series", "direction"])
    for series in ("alert_rate", "mean_score"):
        first = table.loc[(series, "up"), "first_alarm_step"]
        assert SHIFT_STEP <= first <= SHIFT_STEP + 5
        assert table.loc[(series, "up"), "reference_alarms"] == 0


def test_unshifted_synthetic_log_raises_no_upward_alarm() -> None:
    reference, current = _synthetic_periods(shift=1.0)
    table = detect_changes(reference, current)
    assert table.loc[table["direction"] == "up", "current_alarms"].sum() == 0


def test_detect_changes_requires_both_periods() -> None:
    reference, _ = _synthetic_periods(shift=1.0)
    with pytest.raises(ValueError, match="at least one step"):
        detect_changes(reference, reference.iloc[:0])


def test_markdown_section_lists_every_test() -> None:
    reference, current = _synthetic_periods(shift=3.0)
    text = markdown_section(detect_changes(reference, current), 0.5, 5.0)
    assert text.startswith("## Sequential change detection")
    assert text.count("| alert_rate |") == 2
    assert text.count("| mean_score |") == 2

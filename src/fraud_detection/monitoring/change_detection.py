r"""Sequential change detection on per-step monitoring series.

PSI and KS compare two fixed periods. The Page-Hinkley test (Page, 1954;
Hinkley, 1971) instead processes a series one step at a time and raises an
alarm at the first step where the cumulative deviation from the running mean
exceeds a threshold. For an upward change, with running mean
:math:`\bar{x}_t = t^{-1} \sum_{i \le t} x_i`,

.. math::

    m_t = \sum_{i=1}^{t} (x_i - \bar{x}_i - \delta), \qquad
    \mathrm{PH}_t = m_t - \min_{s \le t} m_s,

and an alarm is raised when :math:`\mathrm{PH}_t > \lambda`. The downward
test uses :math:`+\delta` and :math:`\max_{s \le t} m_s - m_t`. The
allowance :math:`\delta` sets the smallest change of interest and the
threshold :math:`\lambda` trades detection delay against false alarms. After
an alarm the statistic and the running mean restart, so a series can carry
several alarms.

The monitored series are the per-step alert rate and mean score of a scored
log. Both are standardised with the mean and standard deviation of the
reference steps, so :math:`\delta` and :math:`\lambda` are in units of the
reference step-to-step standard deviation. The reference steps are processed
first: they initialise the running mean, and alarms among them are false
alarms by construction, which gives an empirical check of :math:`\lambda`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

DEFAULT_DELTA = 0.5
DEFAULT_THRESHOLD = 5.0
DIRECTIONS = ("up", "down")
MONITORED_SERIES = ("alert_rate", "mean_score")


@dataclass(frozen=True)
class PageHinkleyResult:
    r"""Outcome of a Page-Hinkley test on one series.

    Attributes
    ----------
    statistic
        :math:`\mathrm{PH}_t` at every position, restarting after alarms.
    alarms
        Positions at which an alarm was raised, in increasing order.
    direction
        ``"up"`` or ``"down"``.
    """

    statistic: np.ndarray
    alarms: tuple[int, ...]
    direction: str


def page_hinkley(
    values: ArrayLike,
    delta: float = DEFAULT_DELTA,
    threshold: float = DEFAULT_THRESHOLD,
    direction: str = "up",
) -> PageHinkleyResult:
    r"""One-sided Page-Hinkley test with restart after each alarm.

    Parameters
    ----------
    values
        Observations in time order.
    delta
        Allowance :math:`\delta \ge 0`.
    threshold
        Alarm threshold :math:`\lambda > 0`.
    direction
        ``"up"`` detects an increase of the mean, ``"down"`` a decrease.

    Returns
    -------
    PageHinkleyResult
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}.")
    if delta < 0 or threshold <= 0:
        raise ValueError("delta must be non-negative and threshold positive.")
    x = np.asarray(values, dtype="float64")
    if np.isnan(x).any():
        raise ValueError("values must not contain NaN.")
    sign = 1.0 if direction == "up" else -1.0
    statistic = np.zeros(x.size)
    alarms: list[int] = []
    n = 0
    mean = cumulative = extreme = 0.0
    for t, value in enumerate(x):
        n += 1
        mean += (value - mean) / n
        # Track the sign-adjusted sum so both directions use the minimum.
        cumulative += sign * (value - mean) - delta
        extreme = min(extreme, cumulative)
        statistic[t] = cumulative - extreme
        if statistic[t] > threshold:
            alarms.append(t)
            n = 0
            mean = cumulative = extreme = 0.0
    return PageHinkleyResult(statistic, tuple(alarms), direction)


def step_series(steps: ArrayLike, scores: ArrayLike, threshold: float) -> pd.DataFrame:
    """Per-step transaction count, alert rate, and mean score.

    Parameters
    ----------
    steps
        Time index of each scored transaction.
    scores
        Model score of each transaction.
    threshold
        Decision threshold; a score at or above it is an alert.

    Returns
    -------
    pandas.DataFrame
        Indexed by step in increasing order, with columns ``n``,
        ``alert_rate``, and ``mean_score``. Steps without transactions are
        absent.
    """
    s = np.asarray(scores, dtype="float64")
    frame = pd.DataFrame(
        {"step": np.asarray(steps), "score": s, "alert": s >= threshold}
    )
    grouped = frame.groupby("step", sort=True)
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "alert_rate": grouped["alert"].mean(),
            "mean_score": grouped["score"].mean(),
        }
    )


def standardise(reference: pd.Series, current: pd.Series) -> np.ndarray:
    """Both series in units of the reference mean and standard deviation.

    A constant reference series has no scale; the deviations are then left
    unscaled, so any departure from the constant counts in raw units.
    """
    mean = float(reference.mean())
    scale = float(reference.std(ddof=1)) if len(reference) > 1 else 0.0
    if not np.isfinite(scale) or scale == 0.0:
        scale = 1.0
    values = np.concatenate([reference.to_numpy(), current.to_numpy()])
    return (values.astype("float64") - mean) / scale


def detect_changes(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: Sequence[str] = MONITORED_SERIES,
    delta: float = DEFAULT_DELTA,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Two-sided Page-Hinkley test on reference steps followed by current steps.

    Parameters
    ----------
    reference, current
        Per-step tables from :func:`step_series`, current steps after the
        reference steps.
    columns
        Series to test.
    delta, threshold
        Allowance and alarm threshold in reference standard deviations.

    Returns
    -------
    pandas.DataFrame
        One row per series and direction with the number of reference
        (false) alarms, the number of current alarms, and the step of the
        first current alarm (NaN if none).
    """
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Both periods need at least one step.")
    steps = np.concatenate([reference.index.to_numpy(), current.index.to_numpy()])
    n_reference = len(reference)
    rows = []
    for column in columns:
        z = standardise(reference[column], current[column])
        for direction in DIRECTIONS:
            alarms = np.asarray(page_hinkley(z, delta, threshold, direction).alarms)
            in_current = alarms[alarms >= n_reference]
            rows.append(
                {
                    "series": column,
                    "direction": direction,
                    "reference_alarms": int((alarms < n_reference).sum()),
                    "current_alarms": int(in_current.size),
                    "first_alarm_step": float(steps[in_current[0]])
                    if in_current.size
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def detection_delay(alarms: Sequence[int], change_index: int) -> int | None:
    """Positions from a known change to the first alarm at or after it.

    Returns ``None`` when no alarm follows the change.
    """
    later = [a for a in alarms if a >= change_index]
    return later[0] - change_index if later else None


def markdown_section(table: pd.DataFrame, delta: float, threshold: float) -> str:
    """Render the change-detection table as a Markdown section."""
    lines = [
        "## Sequential change detection",
        "",
        f"Page-Hinkley test per step, delta = {delta:g} and lambda = {threshold:g} "
        "in reference standard deviations. Alarms in the reference period are "
        "false alarms.",
        "",
        "| Series | Direction | Reference alarms | Current alarms | First alarm step |",
        "|---|---|---:|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        first = "" if np.isnan(row.first_alarm_step) else f"{row.first_alarm_step:.0f}"
        lines.append(
            f"| {row.series} | {row.direction} | {row.reference_alarms} | "
            f"{row.current_alarms} | {first} |"
        )
    return "\n".join(lines) + "\n"


__all__ = [
    "PageHinkleyResult",
    "detect_changes",
    "detection_delay",
    "markdown_section",
    "page_hinkley",
    "standardise",
    "step_series",
]

r"""Review queue with review times that differ between alerts.

The review queue counts capacity in alerts, as if every review took the same
time. Here alert :math:`i` takes :math:`w_i` standard reviews, and the team
does :math:`B` standard reviews of work per step (see
:mod:`fraud_detection.evaluation.review_queue`). The duration has a mean that
depends on the transaction type and a random factor,

.. math::

    w_i = \frac{m_{c(i)}}{\bar{m}} \, \varepsilon_i, \qquad
    \bar{m} = \frac{1}{n} \sum_{j=1}^{n} m_{c(j)}, \qquad
    \mathbb{E}[\varepsilon_i] = 1,

where :math:`m_c` is the relative review time of type :math:`c` and the mean
runs over the :math:`n` alerts. The division by :math:`\bar{m}` keeps the
expected work equal to that of :math:`n` standard reviews, so a difference
from the equal-time queue comes from the spread and the order of the durations
and not from a heavier workload. The factor :math:`\varepsilon_i` is
log-normal with coefficient of variation :math:`v`, hence
:math:`\log \varepsilon_i \sim N(-\sigma^2 / 2, \sigma^2)` with
:math:`\sigma^2 = \log(1 + v^2)`.

The random queue is simulated over independent draws of :math:`\varepsilon`
with the alerts held fixed. The reported range over draws therefore describes
the uncertainty of the review times alone. Durations are independent of the
label and the score given the transaction type, and the queue order does not
use them.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue

REVIEW_TIME_METRICS: tuple[str, ...] = (
    "mean_backlog",
    "max_backlog",
    "mean_delay",
    "p90_delay",
    "mean_fraud_delay",
    "unreviewed",
    "fraud_amount_steps",
)
RANGE_METRICS: tuple[str, ...] = ("max_backlog", "mean_delay")


def type_durations(
    types: ArrayLike, alerts: ArrayLike, by_type: Mapping[str, float]
) -> np.ndarray:
    """Mean review duration of each row, scaled to average 1 over the alerts.

    Parameters
    ----------
    types
        Transaction type of each row.
    alerts
        Boolean alert decisions, the rows over which the average is taken.
    by_type
        Positive relative review time per type; types left out have 1.

    Returns
    -------
    numpy.ndarray
        One duration per row, in standard reviews.
    """
    if any(not value > 0 for value in by_type.values()):
        raise ValueError("Relative review times must be positive.")
    relative = np.array([by_type.get(str(t), 1.0) for t in np.asarray(types)], float)
    flagged = np.asarray(alerts, dtype=bool)
    if relative.shape != flagged.shape:
        raise ValueError("types and alerts must have equal length.")
    if not flagged.any():
        return relative
    return relative / relative[flagged].mean()


def draw_factors(n: int, cv: float, rng: np.random.Generator) -> np.ndarray:
    """Log-normal factors with mean 1 and coefficient of variation ``cv``.

    Parameters
    ----------
    n
        Number of factors.
    cv
        Coefficient of variation; 0 gives ones.
    rng
        Random generator.

    Returns
    -------
    numpy.ndarray
        Positive factors.
    """
    if cv < 0:
        raise ValueError("cv must be non-negative.")
    sigma = np.sqrt(np.log1p(cv**2))
    return rng.lognormal(-(sigma**2) / 2, sigma, size=n)


def compare_review_times(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    amount: ArrayLike,
    types: ArrayLike,
    threshold: float,
    capacity: int | ArrayLike,
    by_type: Mapping[str, float] | None = None,
    cv: float = 0.0,
    n_draws: int = 200,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Review queue under equal, type-dependent, and random review times.

    Parameters
    ----------
    y_true, y_score, steps, amount, types
        Labels, scores, integer steps, amounts, and transaction types of the
        evaluated fold.
    threshold
        Rows with a score at or above it raise an alert.
    capacity
        Standard reviews per step, constant or by hour of day.
    by_type
        Relative review time per transaction type; ``None`` gives every type
        the same mean.
    cv
        Coefficient of variation of the random factor; 0 leaves it out.
    n_draws
        Draws of the random factor.
    confidence
        Level of the central range over draws.
    seed
        Seed of the draws.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``review_time``: ``equal`` always, ``by_type`` when
        ``by_type`` is given, and ``random`` when ``cv`` is positive, with
        the means over draws. Columns are :data:`REVIEW_TIME_METRICS`, and
        ``<metric>_lower`` and ``<metric>_upper`` for
        :data:`RANGE_METRICS`, which are NaN for the deterministic rows.
    """
    if n_draws < 1:
        raise ValueError("n_draws must be at least 1.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    scores = np.asarray(y_score, dtype=float)
    mean = type_durations(types, scores >= threshold, by_type or {})

    def summary(durations: np.ndarray) -> dict[str, float]:
        result = simulate_queue(
            y_true, scores, steps, amount, threshold, capacity, durations
        )
        return summarize_queue(result)

    rows = {"equal": summary(np.ones(len(scores)))}
    if by_type:
        rows["by_type"] = summary(mean)
    if cv > 0:
        rng = np.random.default_rng(seed)
        draws = pd.DataFrame(
            [summary(mean * draw_factors(len(scores), cv, rng)) for _ in range(n_draws)]
        )
        rows["random"] = _summarize_draws(draws, confidence)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "review_time"
    bounds = [f"{m}_{side}" for m in RANGE_METRICS for side in ("lower", "upper")]
    return table.reindex(columns=[*REVIEW_TIME_METRICS, *bounds])


def _summarize_draws(draws: pd.DataFrame, confidence: float) -> dict[str, float]:
    tail = (1 - confidence) / 2
    row = draws.mean().to_dict()
    for metric in RANGE_METRICS:
        row[f"{metric}_lower"] = float(draws[metric].quantile(tail))
        row[f"{metric}_upper"] = float(draws[metric].quantile(1 - tail))
    return row


__all__ = [
    "RANGE_METRICS",
    "REVIEW_TIME_METRICS",
    "compare_review_times",
    "draw_factors",
    "type_durations",
]

r"""Review team of several reviewers against a single server of the same rate.

The review queue treats a team as one server that does :math:`B` standard
reviews of work per step. A team of :math:`c` reviewers with a rate of
:math:`B / c` each has the same total rate and differs in two ways. A review of
duration :math:`w` takes :math:`c` times as long, because one reviewer does all
of it, and a long review occupies one reviewer while the others continue with
the queue. If fewer than :math:`c` alerts are open, part of the team is idle,
whereas the single server always works at the full rate.

Which effect is larger depends on the variability of the review times. With
low variability the single server gives the shorter time from arrival to
decision; with high variability several slower servers can give the shorter one
(Harchol-Balter, 2013). The comparison measures the difference on the alerts
of a fold. The review times follow :mod:`fraud_detection.evaluation.review_times`
and every team size is simulated on the same draws, so the paired difference
from the single server is free of the variation between draws that the sizes
share.

Delays are counted in whole steps. A team larger than :math:`B` needs more
than one step for a standard review, so its delay is at least one step for
every such review.

References
----------
Harchol-Balter, M. (2013). Performance Modeling and Design of Computer
Systems: Queueing Theory in Action. Cambridge University Press.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue
from fraud_detection.evaluation.review_times import draw_factors, type_durations

TEAM_METRICS: tuple[str, ...] = (
    "mean_backlog",
    "max_backlog",
    "mean_delay",
    "p90_delay",
    "max_delay",
    "mean_fraud_delay",
    "unreviewed",
    "fraud_amount_steps",
)
DIFFERENCE = "delay_vs_single"
_ALL_DELAY = "mean_delay_all"


def compare_team_sizes(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    amount: ArrayLike,
    types: ArrayLike,
    threshold: float,
    capacity: int | ArrayLike,
    team_sizes: Sequence[int],
    by_type: Mapping[str, float] | None = None,
    cv: float = 0.0,
    n_draws: int = 200,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Review queue of a single server and of teams with the same total rate.

    Parameters
    ----------
    y_true, y_score, steps, amount, types
        Labels, scores, integer steps, amounts, and transaction types of the
        evaluated fold.
    threshold
        Rows with a score at or above it raise an alert.
    capacity
        Standard reviews per step of the whole team, constant or by hour of
        day.
    team_sizes
        Numbers of reviewers to compare with one.
    by_type
        Relative review time per transaction type; ``None`` gives every type
        the same mean.
    cv
        Coefficient of variation of the random review-time factor; 0 gives one
        deterministic simulation per team size.
    n_draws
        Draws of the random factor.
    confidence
        Level of the central range over draws.
    seed
        Seed of the draws.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``reviewers``, starting with 1, with the means over draws
        of :data:`TEAM_METRICS` and of ``delay_vs_single``, the difference in
        mean delay from the single server. That delay covers every alert and
        is censored at the last step for unreviewed ones, so that all sizes
        are compared on the same alerts. ``delay_vs_single_lower`` and
        ``delay_vs_single_upper`` give its central range over draws (NaN
        without random review times).
    """
    if n_draws < 1:
        raise ValueError("n_draws must be at least 1.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1).")
    scores = np.asarray(y_score, dtype=float)
    mean = type_durations(types, scores >= threshold, by_type or {})
    sizes = [1, *sorted({int(size) for size in team_sizes} - {1})]
    rng = np.random.default_rng(seed)

    def summary(durations: np.ndarray, reviewers: int) -> dict[str, float]:
        result = simulate_queue(
            y_true,
            scores,
            steps,
            amount,
            threshold,
            capacity,
            durations,
            reviewers=reviewers,
        )
        values = summarize_queue(result)
        row = {metric: values[metric] for metric in TEAM_METRICS}
        return {**row, _ALL_DELAY: float(result.alerts["delay"].mean())}

    draws: dict[int, list[dict[str, float]]] = {size: [] for size in sizes}
    for _ in range(n_draws if cv > 0 else 1):
        durations = mean * draw_factors(len(scores), cv, rng)
        for size in sizes:
            draws[size].append(summary(durations, size))
    frames = {size: pd.DataFrame(rows) for size, rows in draws.items()}
    table = pd.DataFrame.from_dict(
        {
            size: _summarize(frame, frames[1], confidence, random=cv > 0)
            for size, frame in frames.items()
        },
        orient="index",
    )
    table.index.name = "reviewers"
    return table


def _summarize(
    frame: pd.DataFrame, single: pd.DataFrame, confidence: float, random: bool
) -> dict[str, float]:
    difference = frame[_ALL_DELAY] - single[_ALL_DELAY]
    tail = (1 - confidence) / 2
    lower, upper = difference.quantile([tail, 1 - tail]) if random else [np.nan] * 2
    return {
        **frame[list(TEAM_METRICS)].mean().to_dict(),
        DIFFERENCE: float(difference.mean()),
        f"{DIFFERENCE}_lower": float(lower),
        f"{DIFFERENCE}_upper": float(upper),
    }


__all__ = ["DIFFERENCE", "TEAM_METRICS", "compare_team_sizes"]

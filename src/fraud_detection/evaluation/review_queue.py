r"""First-in, first-out review queue with capacity carried over between steps.

The capacity policy of :mod:`fraud_detection.evaluation.capacity` drops the
alerts of a step beyond :math:`k`. A review team instead keeps them and works
them in later steps. This module simulates that queue for a fixed set of
alerts, typically the rows at or above the validation threshold.

Alerts enter the queue at their arrival step :math:`a_i`, ordered within a
step by decreasing score. In every step :math:`\tau` of the horizon,
including steps without arrivals, the team reviews up to :math:`B_\tau`
alerts from the head of the queue after that step's arrivals have joined it.
The capacity is either constant, :math:`B_\tau = B`, or follows an
hour-of-day profile, :math:`B_\tau = B_{h(\tau)}` with
:math:`h(\tau) = (\tau - 1) \bmod 24` as in the ``hour_of_day`` feature
(see :mod:`fraud_detection.evaluation.capacity_profile`). The
review step :math:`\rho_i` of alert :math:`i` gives its delay
:math:`d_i = \rho_i - a_i \ge 0`; an alert still waiting after the last step
is unreviewed and its delay is censored at the end of the horizon. The
backlog :math:`Q_\tau` is the number of alerts waiting at the end of step
:math:`\tau`.

The exposure of a fraudulent alert is the amount it carries while waiting.
Per step, the exposed fraud amount is the sum of the amounts of the frauds in
:math:`Q_\tau`; over the horizon, the exposure is

.. math::

    E = \sum_{i:\ y_i = 1} \mathrm{amount}_i \, d_i ,

in amount-steps, with censored delays for unreviewed frauds. The amount of
a PaySim fraud is moved within its step, so :math:`E` measures how long a
fraud remains unconfirmed rather than money that could still be stopped.

Reviews take equal time by default. With a duration :math:`w_i > 0` per alert,
in units of one standard review, :math:`B_\tau` is the amount of review work
done in a step. With :math:`A_\tau` the work that has arrived up to step
:math:`\tau`, the work done up to that step is

.. math::

    S_\tau = \min(S_{\tau - 1} + B_\tau, A_\tau),

and alert :math:`i` is reviewed in the first step where :math:`S_\tau` reaches
the work of every alert up to and including :math:`i` in queue order. A review
can therefore start in one step and end in a later one, and the team is
treated as one server of rate :math:`B_\tau`. Durations of 1 give the
equal-time queue.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.features.build import HOURS_PER_DAY


@dataclass(frozen=True)
class QueueResult:
    """Per-step and per-alert outcome of a review-queue simulation.

    Attributes
    ----------
    steps
        Indexed by step, with columns ``capacity``, ``arrivals``,
        ``reviewed``, ``backlog``, ``backlog_work`` (duration left in the
        queue), and ``exposed_fraud_amount``, the last three at the end of
        the step.
    alerts
        One row per alert in queue order, with columns ``row``, ``step``,
        ``score``, ``fraud``, ``amount``, ``duration``, ``review_step`` (NaN
        if unreviewed), and ``delay`` (censored at the last step if
        unreviewed).
    capacity
        Mean review work available per step over the horizon, equal to the
        constant capacity when no profile is used.
    """

    steps: pd.DataFrame
    alerts: pd.DataFrame
    capacity: float


def _validate(
    y_true: ArrayLike, y_score: ArrayLike, steps: ArrayLike, amount: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    t = np.asarray(steps)
    a = np.asarray(amount, dtype=float)
    if not (s.ndim == 1 and s.shape == t.shape == y.shape == a.shape) or not len(s):
        raise ValueError(
            "Labels, scores, steps, and amounts must be non-empty, 1-D, "
            "and of equal length."
        )
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Labels must be binary.")
    if not np.issubdtype(t.dtype, np.integer):
        raise ValueError("Steps must be integers.")
    return y.astype(bool), s, t.astype(np.int64), a


def _validate_durations(durations: ArrayLike | None, n_rows: int) -> np.ndarray:
    if durations is None:
        return np.ones(n_rows)
    w = np.asarray(durations, dtype=float)
    if w.shape != (n_rows,):
        raise ValueError("durations must have one value per row.")
    if not (np.isfinite(w) & (w > 0)).all():
        raise ValueError("durations must be positive and finite.")
    return w


def step_capacity(horizon: np.ndarray, capacity: int | ArrayLike) -> np.ndarray:
    """Reviews available in each step of a horizon.

    Parameters
    ----------
    horizon
        Integer steps.
    capacity
        A positive integer, the same in every step, or 24 non-negative
        integers indexed by hour of day with a positive sum.

    Returns
    -------
    numpy.ndarray
        Integer capacity per step of ``horizon``.
    """
    if np.ndim(capacity) == 0:
        if isinstance(capacity, bool) or int(capacity) != capacity or capacity < 1:
            raise ValueError("capacity must be a positive integer.")
        return np.full(len(horizon), int(capacity), dtype=np.int64)
    profile = np.asarray(capacity)
    if (
        profile.shape != (HOURS_PER_DAY,)
        or not np.issubdtype(profile.dtype, np.integer)
        or (profile < 0).any()
        or profile.sum() == 0
    ):
        raise ValueError(
            "A capacity profile must hold 24 non-negative integers, not all zero."
        )
    return profile[(np.asarray(horizon) - 1) % HOURS_PER_DAY].astype(np.int64)


def simulate_queue(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    amount: ArrayLike,
    threshold: float,
    capacity: int | ArrayLike,
    durations: ArrayLike | None = None,
) -> QueueResult:
    """Review the alerts at or above ``threshold`` with ``capacity`` per step.

    Parameters
    ----------
    y_true
        Binary labels.
    y_score
        Scores, higher meaning more likely fraud.
    steps
        Integer time step of each row.
    amount
        Transaction amount of each row.
    threshold
        Rows with a score at or above it raise an alert.
    capacity
        Standard reviews per step, at least 1, or an hour-of-day profile of
        24 integers (see :func:`step_capacity`).
    durations
        Review duration of each row in standard reviews; only those of the
        alerts are used. Every review has duration 1 when ``None``.

    Returns
    -------
    QueueResult
        The horizon runs from the first to the last step of ``steps``.
    """
    y, s, t, a = _validate(y_true, y_score, steps, amount)
    w = _validate_durations(durations, len(s))
    first, last = int(t.min()), int(t.max())
    alert_rows = np.flatnonzero(s >= threshold)
    # lexsort: last key is primary, so arrival step first, then score descending
    order = alert_rows[np.lexsort((-s[alert_rows], t[alert_rows]))]
    arrival = t[order]
    horizon = np.arange(first, last + 1)
    available = step_capacity(horizon, capacity)
    arrivals = np.bincount(arrival - first, minlength=len(horizon))
    queued_end = np.cumsum(arrivals)
    duration = w[order]
    work_through = np.cumsum(duration)
    arrived_work = np.r_[0.0, work_through][queued_end]
    done_work = _work_done(arrived_work, available)
    done_index = _completion_index(work_through, done_work, arrival - first)
    reviewed = np.bincount(done_index, minlength=len(horizon) + 1)[: len(horizon)]
    reviewed_end = np.cumsum(reviewed)
    # Index len(horizon) marks alerts still waiting after the last step
    review_step = np.r_[horizon.astype(float), np.nan][done_index]
    delay = np.where(np.isnan(review_step), last, review_step) - arrival
    fraud = y[order]
    alerts = pd.DataFrame(
        {
            "row": order,
            "step": arrival,
            "score": s[order],
            "fraud": fraud,
            "amount": a[order],
            "duration": duration,
            "review_step": review_step,
            "delay": delay.astype(float),
        }
    )
    step_frame = pd.DataFrame(
        {
            "capacity": available,
            "arrivals": arrivals,
            "reviewed": reviewed,
            "backlog": queued_end - reviewed_end,
            "backlog_work": arrived_work - done_work,
            "exposed_fraud_amount": _exposed_amount(
                alerts, horizon, queued_end, reviewed_end
            ),
        },
        index=pd.Index(horizon, name="step"),
    )
    return QueueResult(step_frame, alerts, float(available.mean()))


def _work_done(arrived_work: np.ndarray, available: np.ndarray) -> np.ndarray:
    done = np.empty(len(arrived_work))
    total = 0.0
    for i, (arrived, capacity) in enumerate(zip(arrived_work, available, strict=True)):
        total = min(total + capacity, arrived)
        done[i] = total
    return done


def _completion_index(
    work_through: np.ndarray, done_work: np.ndarray, arrival_index: np.ndarray
) -> np.ndarray:
    if not len(work_through):
        return np.empty(0, dtype=np.int64)
    # Cumulative sums of fractional durations carry rounding error
    tolerance = 1e-9 * max(1.0, work_through[-1])
    index = np.searchsorted(done_work, work_through - tolerance, side="left")
    return np.maximum(index, arrival_index)


def _exposed_amount(
    alerts: pd.DataFrame,
    horizon: np.ndarray,
    queued_end: np.ndarray,
    reviewed_end: np.ndarray,
) -> np.ndarray:
    # Queue positions [reviewed_end, queued_end) are waiting at the end of a step
    fraud_amount = np.where(alerts["fraud"], alerts["amount"], 0.0)
    prefix = np.r_[0.0, np.cumsum(fraud_amount)]
    return prefix[queued_end] - prefix[reviewed_end]


def summarize_queue(result: QueueResult) -> dict[str, float]:
    """Backlog, delay, and exposure of a review-queue simulation.

    Parameters
    ----------
    result
        Output of :func:`simulate_queue`.

    Returns
    -------
    dict
        ``capacity`` (mean work per step), ``alerts``, ``reviewed``, ``unreviewed``,
        ``mean_backlog``, ``max_backlog``, ``mean_delay`` and ``p90_delay``
        (reviewed alerts), ``max_delay`` (all alerts, censored),
        ``frauds_alerted``, ``mean_fraud_delay`` (reviewed frauds),
        ``fraud_amount_steps`` (the exposure :math:`E`),
        ``max_exposed_fraud_amount``, and ``unreviewed_fraud_amount``. Delay
        statistics are NaN when no alert was reviewed.
    """
    alerts, steps = result.alerts, result.steps
    done = alerts["review_step"].notna()
    frauds = alerts["fraud"].astype(bool)
    reviewed_delay = alerts.loc[done, "delay"]
    fraud_delay = alerts.loc[done & frauds, "delay"]
    return {
        "capacity": result.capacity,
        "alerts": float(len(alerts)),
        "reviewed": float(done.sum()),
        "unreviewed": float((~done).sum()),
        "mean_backlog": float(steps["backlog"].mean()),
        "max_backlog": float(steps["backlog"].max()),
        "mean_delay": _stat(reviewed_delay, "mean"),
        "p90_delay": _stat(reviewed_delay, "p90"),
        "max_delay": _stat(alerts["delay"], "max"),
        "frauds_alerted": float(frauds.sum()),
        "mean_fraud_delay": _stat(fraud_delay, "mean"),
        "fraud_amount_steps": float(
            (alerts.loc[frauds, "amount"] * alerts.loc[frauds, "delay"]).sum()
        ),
        "max_exposed_fraud_amount": float(steps["exposed_fraud_amount"].max()),
        "unreviewed_fraud_amount": float(alerts.loc[~done & frauds, "amount"].sum()),
    }


def _stat(values: pd.Series, name: str) -> float:
    if values.empty:
        return float("nan")
    if name == "p90":
        return float(values.quantile(0.9))
    return float(getattr(values, name)())


__all__ = ["QueueResult", "simulate_queue", "step_capacity", "summarize_queue"]

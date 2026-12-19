r"""Review queue with capacity carried over between steps.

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

The queue is worked first in, first out by default. With a priority
:math:`v_i` per alert, the next review is the waiting alert of highest
priority, with ties in order of arrival, and a review in progress is not
interrupted. Time is measured by the clock
:math:`C_\tau = \sum_{\tau' \le \tau} B_{\tau'}`, the work the team can do up to
step :math:`\tau`: alert :math:`i` is released at :math:`C_{a_i - 1}`, a review
started at :math:`u` ends at :math:`u + w_i`, and its review step is the first
:math:`\tau` with :math:`C_\tau \ge u + w_i`. Steps without capacity therefore
take no time on the clock.

A maximum wait :math:`g` bounds how long the priority can hold an alert back.
An alert whose review has not started by the end of step :math:`a_i + g`, hence
at clock time :math:`C_{a_i + g}`, is overdue. Overdue alerts are reviewed before
all others, in order of arrival.

With :math:`c` reviewers, each does :math:`B_\tau / c` of the work of a step, so
the team rate is unchanged and one review takes :math:`c \, w_i` on the clock.
The next alert goes to the first reviewer who is free, and an alert is never
split between reviewers.
"""

from __future__ import annotations

import heapq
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
        One row per alert in order of arrival, with columns ``row``, ``step``,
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


def _validate_priority(priority: ArrayLike, n_rows: int) -> np.ndarray:
    v = np.asarray(priority, dtype=float)
    if v.shape != (n_rows,):
        raise ValueError("priority must have one value per row.")
    if np.isnan(v).any():
        raise ValueError("priority must not contain NaN.")
    return v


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
    priority: ArrayLike | None = None,
    reviewers: int = 1,
    max_wait: int | None = None,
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
    priority
        Priority of each row, higher values being reviewed first among the
        waiting alerts. The queue is first in, first out when ``None``.
    reviewers
        Number of reviewers who share the capacity of each step equally.
    max_wait
        Steps after its arrival step that an alert can wait for its priority.
        Once they have passed, it is overdue and goes before all alerts that
        are not. ``None`` sets no bound. No effect without ``priority``.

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
    duration = w[order]
    if isinstance(reviewers, bool) or int(reviewers) != reviewers or reviewers < 1:
        raise ValueError("reviewers must be a positive integer.")
    if max_wait is not None and (
        isinstance(max_wait, bool) or int(max_wait) != max_wait or max_wait < 0
    ):
        raise ValueError("max_wait must be a non-negative integer or None.")
    if priority is None and reviewers == 1:
        done_index, backlog_work = _serve_in_order(arrival - first, duration, available)
    else:
        v = (
            -np.arange(len(order), dtype=float)
            if priority is None
            else _validate_priority(priority, len(s))[order]
        )
        done_index, backlog_work = _serve_by_priority(
            arrival - first, duration, v, available, int(reviewers), max_wait
        )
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
    arrivals = np.bincount(arrival - first, minlength=len(horizon))
    reviewed = np.bincount(done_index, minlength=len(horizon) + 1)[:-1]
    step_frame = pd.DataFrame(
        {
            "capacity": available,
            "arrivals": arrivals,
            "reviewed": reviewed,
            "backlog": np.cumsum(arrivals) - np.cumsum(reviewed),
            "backlog_work": backlog_work,
            "exposed_fraud_amount": _exposed_amount(
                arrival[fraud] - first,
                done_index[fraud],
                a[order][fraud],
                len(horizon),
            ),
        },
        index=pd.Index(horizon, name="step"),
    )
    return QueueResult(step_frame, alerts, float(available.mean()))


def _serve_in_order(
    arrival_index: np.ndarray, duration: np.ndarray, available: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    queued_end = np.cumsum(np.bincount(arrival_index, minlength=len(available)))
    work_through = np.cumsum(duration)
    arrived_work = np.r_[0.0, work_through][queued_end]
    done_work = _work_done(arrived_work, available)
    done_index = _completion_index(work_through, done_work, arrival_index)
    return done_index, arrived_work - done_work


def _serve_by_priority(
    arrival_index: np.ndarray,
    duration: np.ndarray,
    priority: np.ndarray,
    available: np.ndarray,
    reviewers: int,
    max_wait: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    clock = np.cumsum(available).astype(float)
    release = np.r_[0.0, clock][arrival_index]
    occupied = reviewers * duration
    overdue = np.full(len(arrival_index), np.inf)
    if max_wait is not None:
        overdue = np.r_[clock, np.inf][
            np.minimum(arrival_index + int(max_wait), len(clock))
        ]
    start = _start_times(release, occupied, priority, reviewers, overdue)
    end = start + occupied
    index = np.searchsorted(clock, end - _tolerance(end), side="left")
    done_index = np.maximum(index, arrival_index)
    arrived_work = np.cumsum(
        np.bincount(arrival_index, weights=duration, minlength=len(available))
    )
    done_work = (_elapsed(clock, start) - _elapsed(clock, end)) / reviewers
    # Work on reviews that end on a step boundary cancels only up to rounding
    return done_index, np.maximum(arrived_work - done_work, 0.0)


def _start_times(
    release: np.ndarray,
    occupied: np.ndarray,
    priority: np.ndarray,
    reviewers: int,
    overdue: np.ndarray,
) -> np.ndarray:
    """Clock time at which each review starts, for alerts sorted by release.

    ``overdue`` holds the non-decreasing times from which an alert goes first.
    """
    start = np.full(len(release), np.nan)
    tolerance = _tolerance(release)
    waiting: list[tuple[float, int]] = []
    free = [0.0] * reviewers
    now = 0.0
    entered = oldest = 0
    for _ in range(len(release)):
        # A reviewer who was idle cannot start before the waiting alerts arrived
        now = max(now, free[0])
        while not np.isnan(start[oldest]):
            oldest += 1
        # The heap keeps overdue alerts that have already been taken
        while waiting and not np.isnan(start[waiting[0][1]]):
            heapq.heappop(waiting)
        if not waiting:
            now = max(now, release[entered])
        while entered < len(release) and release[entered] <= now + tolerance:
            heapq.heappush(waiting, (-priority[entered], entered))
            entered += 1
        i = oldest if overdue[oldest] <= now + tolerance else waiting[0][1]
        start[i] = now
        heapq.heapreplace(free, now + occupied[i])
    return start


def _elapsed(clock: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Sum of ``clock - time`` over the times already passed, per clock value."""
    ordered = np.sort(times)
    passed = np.searchsorted(ordered, clock, side="right")
    return passed * clock - np.r_[0.0, np.cumsum(ordered)][passed]


def _tolerance(values: np.ndarray) -> float:
    # Cumulative sums of fractional durations carry rounding error
    return 1e-9 * max(1.0, float(values.max(initial=0.0)))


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
    index = np.searchsorted(
        done_work, work_through - _tolerance(work_through), side="left"
    )
    return np.maximum(index, arrival_index)


def _exposed_amount(
    arrival_index: np.ndarray,
    done_index: np.ndarray,
    amount: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    def running(index: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
        counts = np.bincount(index, weights=weights, minlength=n_steps + 1)
        return np.cumsum(counts)[:n_steps]

    waiting = running(arrival_index, None) - running(done_index, None)
    exposed = running(arrival_index, amount) - running(done_index, amount)
    # Rounding can leave a small amount when no fraud is waiting
    return np.where(waiting > 0, exposed, 0.0)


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

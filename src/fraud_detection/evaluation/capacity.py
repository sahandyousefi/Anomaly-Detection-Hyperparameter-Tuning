r"""Alert-capacity policy: flag at most :math:`k` transactions per step.

A review team clears a bounded number of alerts per hour, so a single global
threshold can produce more alerts in busy steps than can be worked. The
capacity policy ranks the transactions of each step :math:`\tau` by score and
flags the :math:`k` highest among those with a score of at least :math:`t`,

.. math::

    \hat{y}_i = \mathbf{1}\{r_i < k\} \, \mathbf{1}\{s_i \ge t\}, \qquad
    r_i = \#\{j : \tau_j = \tau_i,\ s_j > s_i\} + \#\{j < i : \tau_j = \tau_i,\
    s_j = s_i\},

where ties within a step are broken by row order. With :math:`t = -\infty`
this is the pure top-:math:`k` rule; with :math:`t` set to the threshold
chosen on validation it is that threshold rule capped at :math:`k` alerts per
step. Under a budget of :math:`B` alerts per step, :math:`k` is chosen on the
validation fold as the minimiser of
:math:`C(k) = c_{FN} \, FN(k) + c_{FP} \, FP(k)` over
:math:`k \in \{0, \dots, B\}`, so the budget is not filled when additional
alerts cost more than the frauds they recover. The test fold is evaluated once
at that :math:`k`.

The policy assumes that the alerts of a step are reviewed within that step and
that capacity does not carry over between steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from fraud_detection.config import EvaluationConfig
from fraud_detection.evaluation.metrics import cost_report


@dataclass(frozen=True)
class CapacityChoice:
    """Alerts per step chosen under a review budget, with validation results.

    Attributes
    ----------
    k
        Alerts flagged per step, at most ``budget``.
    budget
        Review capacity in alerts per step.
    min_score
        Score floor below which no row is flagged.
    flagged
        Alerts raised on the validation fold.
    precision, recall
        Validation precision and recall at ``k``.
    cost, normalized_cost
        Validation misclassification cost at ``k``, absolute and relative to
        the cheaper trivial policy.
    """

    k: int
    budget: int
    min_score: float
    flagged: int
    precision: float
    recall: float
    cost: float
    normalized_cost: float


def _validate(
    y_true: ArrayLike | None, y_score: ArrayLike, steps: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(y_score, dtype=float)
    t = np.asarray(steps)
    y = np.zeros(len(s), dtype=bool) if y_true is None else np.asarray(y_true)
    if not (s.ndim == 1 and s.shape == t.shape == y.shape) or len(s) == 0:
        raise ValueError(
            "Labels, scores, and steps must be non-empty, 1-D, and of equal length."
        )
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Labels must be binary.")
    return y.astype(bool), s, t


def _check_k(k: int) -> None:
    if k < 0 or int(k) != k:
        raise ValueError("The number of alerts per step must be a non-negative int.")


def step_ranks(y_score: ArrayLike, steps: ArrayLike) -> np.ndarray:
    """Zero-based rank of each row by decreasing score within its step.

    Parameters
    ----------
    y_score
        Scores, higher meaning more likely fraud.
    steps
        Time step of each row.

    Returns
    -------
    numpy.ndarray
        Integer ranks; ties within a step are ranked by row order.
    """
    _, s, t = _validate(None, y_score, steps)
    # lexsort is stable: the last key is primary, ties keep row order
    order = np.lexsort((-s, t))
    sorted_steps = t[order]
    starts = np.r_[0, np.flatnonzero(sorted_steps[1:] != sorted_steps[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(s)])
    ranks = np.empty(len(s), dtype=np.int64)
    ranks[order] = np.arange(len(s)) - np.repeat(starts, sizes)
    return ranks


def capacity_flags(
    y_score: ArrayLike, steps: ArrayLike, k: int, min_score: float = -np.inf
) -> np.ndarray:
    """Flag the ``k`` highest scores of every step that reach ``min_score``.

    Parameters
    ----------
    y_score
        Scores, higher meaning more likely fraud.
    steps
        Time step of each row.
    k
        Alerts per step.
    min_score
        Score floor; rows below it are never flagged.

    Returns
    -------
    numpy.ndarray
        Boolean decisions, ``True`` meaning flagged.
    """
    _check_k(k)
    s = np.asarray(y_score, dtype=float)
    return (step_ranks(s, steps) < k) & (s >= min_score)


def capacity_curve(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    max_k: int,
    cost_fp: float,
    cost_fn: float,
    min_score: float = -np.inf,
) -> pd.DataFrame:
    """Decision metrics of the capacity policy for every ``k`` up to ``max_k``.

    Parameters
    ----------
    y_true
        Binary labels.
    y_score
        Scores, higher meaning more likely fraud.
    steps
        Time step of each row.
    max_k
        Largest number of alerts per step evaluated.
    cost_fp, cost_fn
        Unit costs of a false positive and a false negative.
    min_score
        Score floor; rows below it are never flagged.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``k`` from 0 to ``max_k``, with columns ``flagged``,
        ``alerts_per_step``, ``tp``, ``fp``, ``fn``, ``precision``, ``recall``,
        ``cost``, and ``normalized_cost``.
    """
    _check_k(max_k)
    if cost_fp < 0 or cost_fn < 0 or cost_fp + cost_fn == 0:
        raise ValueError("Costs must be non-negative and not both zero.")
    y, s, t = _validate(y_true, y_score, steps)
    # Rows at or above the floor occupy the lowest ranks of their step, so a
    # row is flagged at k exactly when it is eligible and its rank is below k
    eligible = s >= min_score
    ranks = step_ranks(s, t)
    counts = np.bincount(ranks[eligible], minlength=max_k)[:max_k]
    hits = np.bincount(ranks[eligible & y], minlength=max_k)[:max_k]
    flagged = np.r_[0, np.cumsum(counts)]
    tp = np.r_[0, np.cumsum(hits)]
    n_pos = int(y.sum())
    fp = flagged - tp
    fn = n_pos - tp
    cost = cost_fn * fn + cost_fp * fp
    baseline = min(cost_fn * n_pos, cost_fp * (len(y) - n_pos))
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(flagged > 0, tp / flagged, np.nan)
        recall = tp / n_pos if n_pos else np.full(len(tp), np.nan)
    return pd.DataFrame(
        {
            "flagged": flagged,
            "alerts_per_step": flagged / len(np.unique(t)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "cost": cost.astype(float),
            "normalized_cost": cost / baseline if baseline > 0 else np.nan,
        },
        index=pd.RangeIndex(max_k + 1, name="k"),
    )


def select_capacity(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    budget: int,
    cost_fp: float,
    cost_fn: float,
    min_score: float = -np.inf,
) -> CapacityChoice:
    """Cost-minimising number of alerts per step within a review budget.

    Parameters
    ----------
    y_true, y_score, steps
        Labels, scores, and time steps of the validation fold.
    budget
        Review capacity in alerts per step.
    cost_fp, cost_fn
        Unit costs of a false positive and a false negative.
    min_score
        Score floor; rows below it are never flagged.

    Returns
    -------
    CapacityChoice
        The smallest ``k`` attaining the minimum validation cost.
    """
    curve = capacity_curve(
        y_true, y_score, steps, budget, cost_fp, cost_fn, min_score=min_score
    )
    k = int(curve["cost"].to_numpy().argmin())
    row = curve.loc[k]
    return CapacityChoice(
        k=k,
        budget=int(budget),
        min_score=float(min_score),
        flagged=int(row["flagged"]),
        precision=float(row["precision"]),
        recall=float(row["recall"]),
        cost=float(row["cost"]),
        normalized_cost=float(row["normalized_cost"]),
    )


def evaluate_capacity(
    y_true: ArrayLike,
    y_score: ArrayLike,
    steps: ArrayLike,
    k: int,
    config: EvaluationConfig,
    min_score: float = -np.inf,
) -> dict[str, float]:
    """Decision metrics of the capacity policy at a fixed ``k``.

    Parameters
    ----------
    y_true, y_score, steps
        Labels, scores, and time steps of the evaluated fold.
    k
        Alerts per step, typically chosen by :func:`select_capacity`.
    config
        Source of the misclassification costs.
    min_score
        Score floor; rows below it are never flagged.

    Returns
    -------
    dict
        The output of :func:`~fraud_detection.evaluation.metrics.cost_report`
        plus ``k``, ``alerts_per_step``, and ``capped_steps``, the share of
        steps in which the floor admits more than ``k`` rows.
    """
    y, s, t = _validate(y_true, y_score, steps)
    flags = capacity_flags(s, t, k, min_score)
    admitted = pd.Series(s >= min_score).groupby(t).sum()
    return {
        "k": float(k),
        "alerts_per_step": float(flags.sum()) / len(admitted),
        "capped_steps": float((admitted > k).mean()),
        **cost_report(y, flags, config),
    }

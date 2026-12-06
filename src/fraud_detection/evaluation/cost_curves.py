r"""Cost curves (Drummond and Holte, 2006).

A threshold is chosen for one fraud rate :math:`p` and one cost ratio. Cost
curves show its cost under every combination of the two. With unit costs
:math:`c_{FN}` and :math:`c_{FP}`, the operating condition is summarised by
the probability cost

.. math::

    \mathrm{PC}(+) = \frac{p \, c_{FN}}{p \, c_{FN} + (1 - p) \, c_{FP}},

and a classifier with false-negative rate :math:`\mathrm{FNR}` and
false-positive rate :math:`\mathrm{FPR}` has normalised expected cost

.. math::

    \mathrm{NEC} = \mathrm{FNR} \cdot \mathrm{PC}(+)
                   + \mathrm{FPR} \cdot (1 - \mathrm{PC}(+)),

the expected cost per transaction divided by its maximum,
:math:`p \, c_{FN} + (1 - p) \, c_{FP}`. A fixed threshold is a straight
line from :math:`(0, \mathrm{FPR})` to :math:`(1, \mathrm{FNR})`. The lower
envelope of the lines of all thresholds is the cost of the best threshold
for each condition, chosen with knowledge of the test labels, so the gap
between the line of the validation threshold and the envelope is the cost
of having fixed the threshold in advance. The trivial classifiers that flag
nothing or everything have :math:`\mathrm{NEC} = \mathrm{PC}(+)` and
:math:`1 - \mathrm{PC}(+)`. The areas under the line and the envelope are the
expected NEC over a uniform distribution of :math:`\mathrm{PC}(+)`.

NEC is normalised by the worst classifier, whereas the ``normalized_cost`` of
:mod:`fraud_detection.evaluation.metrics` is normalised by the better
trivial policy; the two differ by the factor
:math:`\min(\mathrm{PC}(+), 1 - \mathrm{PC}(+))`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.metrics import auc, roc_curve

DEFAULT_POINTS = 101


def probability_cost(prior: float, cost_fn: float, cost_fp: float) -> float:
    r"""Probability cost :math:`\mathrm{PC}(+)` of an operating condition.

    Parameters
    ----------
    prior
        Fraud rate :math:`p` in ``[0, 1]``.
    cost_fn, cost_fp
        Unit costs of a missed fraud and of a false alert.

    Returns
    -------
    float
    """
    if not 0 <= prior <= 1:
        raise ValueError("prior must lie in [0, 1].")
    if cost_fn < 0 or cost_fp < 0:
        raise ValueError("Costs must be non-negative.")
    denominator = prior * cost_fn + (1 - prior) * cost_fp
    if denominator == 0:
        raise ValueError("The operating condition has zero total cost.")
    return prior * cost_fn / denominator


def _rates(y: np.ndarray, flags: np.ndarray) -> tuple[float, float]:
    fnr = float((~flags[y]).mean())
    fpr = float(flags[~y].mean())
    return fnr, fpr


def _validate(y_true: ArrayLike, y_score: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    if y.ndim != 1 or y.shape != s.shape:
        raise ValueError("Labels and scores must be 1-D and of equal length.")
    if not np.isin(y, (0, 1)).all() or np.unique(y).size < 2:
        raise ValueError("Labels must be binary and contain both classes.")
    return y.astype(bool), s


def cost_curve(
    y_true: ArrayLike,
    y_score: ArrayLike,
    threshold: float,
    n_points: int = DEFAULT_POINTS,
) -> pd.DataFrame:
    r"""Normalised expected cost of a threshold and of the envelope.

    Parameters
    ----------
    y_true
        Binary labels of the evaluated fold.
    y_score
        Scores, higher meaning more likely fraud.
    threshold
        Decision threshold; a score at or above it is an alert.
    n_points
        Number of equally spaced values of :math:`\mathrm{PC}(+)` in
        ``[0, 1]``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``pc``, with columns ``threshold`` (NEC of the given
        threshold), ``envelope`` (lower envelope over all thresholds), and
        ``trivial`` (better of flagging nothing and flagging everything).
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    y, s = _validate(y_true, y_score)
    fnr, fpr = _rates(y, s >= threshold)
    roc_fpr, roc_tpr, _ = roc_curve(y, s)
    roc_fnr = 1.0 - roc_tpr
    pc = np.linspace(0.0, 1.0, n_points)
    envelope = np.array([np.min(roc_fnr * c + roc_fpr * (1 - c)) for c in pc])
    return pd.DataFrame(
        {
            "threshold": fnr * pc + fpr * (1 - pc),
            "envelope": envelope,
            "trivial": np.minimum(pc, 1 - pc),
        },
        index=pd.Index(pc, name="pc"),
    )


def cost_curve_summary(
    y_true: ArrayLike,
    y_score: ArrayLike,
    threshold: float,
    cost_fn: float,
    cost_fp: float,
    n_points: int = DEFAULT_POINTS,
) -> dict[str, float]:
    r"""NEC at the observed operating condition and areas under the curves.

    Parameters
    ----------
    y_true, y_score
        Labels and scores of the evaluated fold.
    threshold
        Decision threshold chosen on validation.
    cost_fn, cost_fp
        Configured unit costs.
    n_points
        Grid size used for the areas.

    Returns
    -------
    dict
        ``operating_pc`` (:math:`\mathrm{PC}(+)` at the fold's fraud rate
        and the configured costs), ``threshold_nec`` and ``envelope_nec`` at
        that condition, their difference ``regret``, ``fnr`` and ``fpr`` of
        the threshold, the areas ``threshold_area`` and ``envelope_area``
        (trapezoidal rule), and ``pc_better_than_trivial``, the share of the
        grid where the threshold beats both trivial classifiers.
    """
    y, s = _validate(y_true, y_score)
    curve = cost_curve(y, s, threshold, n_points)
    operating = probability_cost(float(y.mean()), cost_fn, cost_fp)
    fnr, fpr = _rates(y, s >= threshold)
    roc_fpr, roc_tpr, _ = roc_curve(y, s)
    threshold_nec = fnr * operating + fpr * (1 - operating)
    envelope_nec = float(np.min((1 - roc_tpr) * operating + roc_fpr * (1 - operating)))
    pc = curve.index.to_numpy()
    return {
        "operating_pc": operating,
        "threshold_nec": threshold_nec,
        "envelope_nec": envelope_nec,
        "regret": threshold_nec - envelope_nec,
        "fnr": fnr,
        "fpr": fpr,
        "threshold_area": float(auc(pc, curve["threshold"])),
        "envelope_area": float(auc(pc, curve["envelope"])),
        "pc_better_than_trivial": float((curve["threshold"] < curve["trivial"]).mean()),
    }


def plot_cost_curve(
    curve: pd.DataFrame, operating_pc: float | None = None, label: str = "threshold"
) -> Figure:
    r"""Draw the threshold line, the envelope, and the trivial classifiers.

    Parameters
    ----------
    curve
        Output of :func:`cost_curve`.
    operating_pc
        :math:`\mathrm{PC}(+)` of the observed condition, marked by a
        vertical line.
    label
        Legend label of the threshold line.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = Figure(figsize=(5.5, 5.0))
    ax = fig.add_subplot()
    pc = curve.index.to_numpy()
    ax.plot(pc, curve["threshold"], color="black", label=label)
    ax.plot(pc, curve["envelope"], color="tab:blue", label="Lower envelope")
    ax.plot(pc, pc, color="grey", linestyle="--", lw=1, label="Flag nothing")
    ax.plot(pc, 1 - pc, color="grey", linestyle=":", lw=1, label="Flag everything")
    if operating_pc is not None:
        ax.axvline(operating_pc, color="tab:red", lw=1, label="Observed condition")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Probability cost PC(+)")
    ax.set_ylabel("Normalised expected cost")
    ax.legend(loc="upper right", fontsize="small")
    return fig


__all__ = [
    "cost_curve",
    "cost_curve_summary",
    "plot_cost_curve",
    "probability_cost",
]

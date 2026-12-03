r"""Example-dependent misclassification costs as training weights.

The threshold rules of :mod:`fraud_detection.evaluation.thresholds` handle
costs after training: the model estimates :math:`P(Y = 1 \mid x)` and the
threshold trades missed fraud against review effort. Elkan (2001) shows that
with class-dependent costs this is sufficient. When costs depend on the
example, a missed fraud of amount :math:`a_i` costs :math:`a_i` and a false
alert costs the review cost :math:`c_r`, and the learner itself can be made
cost-sensitive by cost-proportionate example weighting (Zadrozny et al.,
2003): each training row is weighted by the cost of misclassifying it,

.. math::

    w_i \propto \begin{cases}
        \min(a_i, a_{(q)}) & y_i = 1, \\
        c_r & y_i = 0,
    \end{cases}

where :math:`a_{(q)}` is the :math:`q`-quantile of the fraud amounts in the
training fold. The cap limits the variance added by a few very large frauds
(PaySim transfers reach ten million). Weights are scaled to mean one so that
regularisation parameters keep their meaning. The weights already encode the
class imbalance, so they are meant for a training fold without further
rebalancing.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from fraud_detection.data.resample import ResampledFold, with_row_weights


def amount_cost_weights(
    y: ArrayLike,
    amounts: ArrayLike,
    review_cost: float,
    clip_quantile: float = 0.99,
) -> np.ndarray:
    """Cost-proportionate weights from transaction amounts.

    Parameters
    ----------
    y
        Binary labels of the training rows.
    amounts
        Transaction amounts of the same rows.
    review_cost
        Cost of one false alert, in the currency of ``amounts``.
    clip_quantile
        Quantile of the fraud amounts at which fraud weights are capped;
        1 disables the cap.

    Returns
    -------
    numpy.ndarray
        Non-negative weights with mean one.
    """
    labels = np.asarray(y)
    a = np.asarray(amounts, dtype="float64")
    if labels.ndim != 1 or labels.shape != a.shape or len(a) == 0:
        raise ValueError("Labels and amounts must be non-empty 1-D arrays.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be binary 0/1.")
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Amounts must be finite and non-negative.")
    if not review_cost > 0:
        raise ValueError("review_cost must be positive.")
    if not 0 < clip_quantile <= 1:
        raise ValueError("clip_quantile must be in (0, 1].")
    fraud = labels == 1
    costs = np.full(len(a), float(review_cost))
    if fraud.any():
        cap = float(np.quantile(a[fraud], clip_quantile))
        costs[fraud] = np.minimum(a[fraud], cap)
    if not costs.sum() > 0:
        raise ValueError("All costs are zero.")
    return costs / costs.mean()


def weight_by_amount(
    fold: ResampledFold,
    amounts: ArrayLike,
    review_cost: float,
    clip_quantile: float = 0.99,
) -> ResampledFold:
    """Attach :func:`amount_cost_weights` to a training fold.

    Parameters
    ----------
    fold
        Training rows; ``amounts`` must follow their order.
    amounts
        Transaction amounts of the training rows.
    review_cost
        Cost of one false alert.
    clip_quantile
        Cap on the fraud weights, see :func:`amount_cost_weights`.

    Returns
    -------
    ResampledFold
        The fold with per-row weights.
    """
    weights = amount_cost_weights(fold.y, amounts, review_cost, clip_quantile)
    return with_row_weights(fold, weights)

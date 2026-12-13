r"""Recall of an alert policy estimated from a random audit of unflagged rows.

In operation, labels come from reviewed alerts. The frauds among the
:math:`N` unflagged transactions are not observed, so recall cannot be
computed from reviewed cases. A random audit of the unflagged rows gives a
design-based estimate of the number of missed frauds.

The unflagged rows are divided into :math:`H` strata by score quantile, and a
simple random sample of :math:`n_h` rows is drawn without replacement from
the :math:`N_h` rows of stratum :math:`h`. With :math:`\bar{y}_h` and
:math:`s_h^2` the fraud rate and sample variance of the labels audited in
stratum :math:`h`, the Horvitz-Thompson estimate of the total of missed frauds
and its variance are

.. math::

    \hat{T} = \sum_{h=1}^{H} N_h \bar{y}_h, \qquad
    \widehat{\operatorname{Var}}(\hat{T}) = \sum_{h=1}^{H} N_h^2
        \Bigl(1 - \frac{n_h}{N_h}\Bigr) \frac{s_h^2}{n_h}

(Horvitz and Thompson, 1952; Cochran, 1977, ch. 5). With :math:`F_A` the
frauds confirmed among the alerts, recall is estimated by
:math:`\hat{R} = F_A / (F_A + \hat{T})`. Since :math:`R` is decreasing in
:math:`T`, the normal interval
:math:`[\hat{T} - z \widehat{\mathrm{se}}, \hat{T} + z \widehat{\mathrm{se}}]`
maps to a recall interval by evaluating :math:`\hat{R}` at its endpoints. The
lower end of the interval for :math:`T` is raised to the number of frauds
found by the audit, which is a certain lower bound.

The estimator is unbiased under any allocation of the :math:`n_h`; the
allocation only affects its variance. Frauds among unflagged rows concentrate
just below the threshold, so the default Neyman allocation,
:math:`n_h \propto N_h S_h`, uses the mean score of each stratum to
anticipate :math:`S_h` and audits the upper strata more densely than a simple
random sample would. Every stratum receives at least two rows so that
:math:`s_h^2` is defined.

The audit size needed for a given precision follows from the same variance
(Cochran, 1977, sec. 5.9). With :math:`S_h^2 = N_h p_h (1 - p_h) / (N_h - 1)`
for an anticipated fraud rate :math:`p_h` in stratum :math:`h` and a target
variance :math:`V` of :math:`\hat{T}`, the sizes are

.. math::

    n_{\mathrm{Neyman}} = \frac{\bigl(\sum_h N_h S_h\bigr)^2}
        {V + \sum_h N_h S_h^2}, \qquad
    n_{\mathrm{prop}} = \frac{N \sum_h N_h S_h^2}{V + \sum_h N_h S_h^2}.

A target half-width :math:`e` of the recall interval is converted to
:math:`V` by the delta method: since
:math:`|\partial R / \partial T| = F_A / (F_A + T)^2`, the condition
:math:`z \, \mathrm{se}(\hat{R}) \le e` holds when
:math:`\mathrm{se}(\hat{T}) \le e (F_A + T)^2 / (z F_A)`. The rates
:math:`p_h` and the total :math:`T` come from a pilot audit, with
:math:`p_h = (x_h + 1/2) / (n_h + 1)` for :math:`x_h` frauds in
:math:`n_h` audited rows, so that a stratum without audited frauds is not
planned with zero variance.

The normal interval relies on a large-sample approximation that is poor when
the audit finds few frauds; with none found, :math:`\widehat{\mathrm{se}} = 0`
and the interval collapses to the point estimate. The count of audited frauds
is reported so that this case is visible. Reviews of alerts and audits are
assumed to give the true label.

References
----------
Cochran, W. G. (1977). Sampling Techniques (3rd ed.). Wiley.

Horvitz, D. G., and Thompson, D. J. (1952). A generalization of sampling
without replacement from a finite universe. Journal of the American
Statistical Association, 47(260), 663-685.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm


@dataclass(frozen=True)
class MissedFraudEstimate:
    r"""Stratified estimate of the frauds among unflagged rows.

    Attributes
    ----------
    total
        Estimated number of missed frauds, :math:`\hat{T}`.
    standard_error
        Design-based standard error of ``total``.
    audit_frauds
        Frauds found in the audit sample.
    """

    total: float
    standard_error: float
    audit_frauds: int


def score_strata(scores: ArrayLike, n_strata: int) -> np.ndarray:
    """Assign rows to strata of approximately equal size by score quantile.

    Parameters
    ----------
    scores
        Scores of the rows to stratify.
    n_strata
        Requested number of strata. Fewer are returned when ties leave
        duplicate quantile edges.

    Returns
    -------
    numpy.ndarray
        Stratum index per row, from 0 for the lowest scores, with no empty
        stratum.
    """
    if n_strata < 1:
        raise ValueError("n_strata must be at least 1.")
    s = np.asarray(scores, dtype="float64")
    if s.ndim != 1:
        raise ValueError("scores must be a 1-D array.")
    if len(s) == 0:
        return np.zeros(0, dtype="int64")
    inner = np.unique(np.quantile(s, np.linspace(0, 1, n_strata + 1)[1:-1]))
    raw = np.searchsorted(inner, s, side="right")
    return np.unique(raw, return_inverse=True)[1].astype("int64")


def _bounded_targets(
    weights: np.ndarray, lower: np.ndarray, upper: np.ndarray, total: int
) -> np.ndarray:
    """Continuous allocation proportional to ``weights`` within bounds."""
    at_lower = np.zeros(len(weights), dtype=bool)
    at_upper = upper == 0
    target = np.zeros(len(weights))
    for _ in range(len(weights) + 1):
        free = ~(at_lower | at_upper)
        budget = total - lower[at_lower].sum() - upper[at_upper].sum()
        target = np.where(at_lower, lower, np.where(at_upper, upper, 0.0))
        if free.any():
            w = weights[free] if weights[free].sum() > 0 else upper[free]
            target[free] = budget * w / w.sum()
        below = free & (target < lower)
        above = free & (target > upper)
        if not (below | above).any():
            break
        at_lower |= below
        at_upper |= above
    return target


def allocate_sample(
    stratum_sizes: ArrayLike,
    sample_size: int,
    min_per_stratum: int = 2,
    stratum_std: ArrayLike | None = None,
) -> np.ndarray:
    r"""Allocate an audit sample across strata.

    Without ``stratum_std`` the allocation is proportional,
    :math:`n_h \propto N_h`. With anticipated standard deviations
    :math:`S_h` it is the Neyman allocation, :math:`n_h \propto N_h S_h`,
    which minimises the variance of :math:`\hat{T}` for a fixed :math:`n`
    when the :math:`S_h` are correct (Cochran, 1977, sec. 5.5). Each
    :math:`n_h` is kept between ``min(N_h, min_per_stratum)`` and
    :math:`N_h`, and rounding uses the largest remainder.

    Parameters
    ----------
    stratum_sizes
        Number of rows :math:`N_h` per stratum.
    sample_size
        Total audit size :math:`n`.
    min_per_stratum
        Floor on :math:`n_h`, applied up to :math:`N_h`.
    stratum_std
        Anticipated standard deviation of the label in each stratum.

    Returns
    -------
    numpy.ndarray
        Sample size :math:`n_h` per stratum, summing to ``sample_size``.
    """
    sizes = np.asarray(stratum_sizes, dtype="int64")
    if (sizes < 0).any():
        raise ValueError("Stratum sizes must be non-negative.")
    if sample_size > sizes.sum():
        raise ValueError("sample_size exceeds the number of rows.")
    lower = np.minimum(sizes, min_per_stratum)
    if lower.sum() > sample_size:
        raise ValueError(
            "sample_size is too small to give every stratum its minimum; "
            "use fewer strata."
        )
    weights = sizes.astype("float64")
    if stratum_std is not None:
        std = np.asarray(stratum_std, dtype="float64")
        if std.shape != sizes.shape or (std < 0).any():
            raise ValueError("stratum_std must be non-negative, one per stratum.")
        weights = weights * std
    target = _bounded_targets(weights, lower, sizes, sample_size)
    alloc = np.clip(np.floor(target).astype("int64"), lower, sizes)
    fraction = target - np.floor(target)
    while alloc.sum() < sample_size:
        room = np.where(alloc < sizes, fraction, -np.inf)
        h = int(np.argmax(room))
        alloc[h] += 1
        fraction[h] = -1.0
    while alloc.sum() > sample_size:
        slack = np.where(alloc > lower, fraction, np.inf)
        h = int(np.argmin(slack))
        alloc[h] -= 1
        fraction[h] = 2.0
    return alloc


def anticipated_std(scores: ArrayLike, strata: ArrayLike) -> np.ndarray:
    r"""Anticipated label standard deviation per stratum from the scores.

    With :math:`m_h` the mean score of stratum :math:`h`, the label is
    Bernoulli with standard deviation :math:`\sqrt{m_h (1 - m_h)}` when the
    scores are calibrated probabilities. Miscalibration changes only the
    efficiency of the allocation; the estimator stays unbiased.

    Parameters
    ----------
    scores
        Scores in [0, 1] of the rows to audit.
    strata
        Stratum index per row.

    Returns
    -------
    numpy.ndarray
        Anticipated standard deviation per stratum.
    """
    s = np.asarray(scores, dtype="float64")
    if ((s < 0) | (s > 1)).any():
        raise ValueError("Neyman allocation needs scores in [0, 1].")
    codes = np.asarray(strata, dtype="int64")
    counts = np.bincount(codes)
    means = np.bincount(codes, weights=s) / np.maximum(counts, 1)
    return np.sqrt(means * (1 - means))


def draw_audit_sample(
    strata: ArrayLike, allocation: ArrayLike, rng: np.random.Generator
) -> np.ndarray:
    """Draw a stratified simple random sample without replacement.

    Parameters
    ----------
    strata
        Stratum index per row.
    allocation
        Sample size per stratum, indexed by stratum.
    rng
        Random generator.

    Returns
    -------
    numpy.ndarray
        Sorted positions of the audited rows.
    """
    codes = np.asarray(strata)
    alloc = np.asarray(allocation, dtype="int64")
    picks = [
        rng.choice(np.flatnonzero(codes == h), size=int(n_h), replace=False)
        for h, n_h in enumerate(alloc)
        if n_h > 0
    ]
    if not picks:
        return np.zeros(0, dtype="int64")
    return np.sort(np.concatenate(picks))


def estimate_missed_frauds(
    y_audit: ArrayLike, audit_strata: ArrayLike, stratum_sizes: ArrayLike
) -> MissedFraudEstimate:
    """Horvitz-Thompson estimate of the frauds among the unflagged rows.

    Parameters
    ----------
    y_audit
        Binary labels of the audited rows.
    audit_strata
        Stratum index of each audited row.
    stratum_sizes
        Number of unflagged rows :math:`N_h` per stratum.

    Returns
    -------
    MissedFraudEstimate
        Estimated total, its standard error, and the audited fraud count.
    """
    y = np.asarray(y_audit, dtype="float64")
    codes = np.asarray(audit_strata, dtype="int64")
    sizes = np.asarray(stratum_sizes, dtype="float64")
    if y.shape != codes.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("y_audit must be binary and match audit_strata in length.")
    counts = np.bincount(codes, minlength=len(sizes)).astype("float64")
    if len(counts) > len(sizes) or (counts > sizes).any():
        raise ValueError("Audit counts exceed the stratum sizes.")
    if ((counts == 0) & (sizes > 0)).any():
        raise ValueError("Every non-empty stratum needs at least one audited row.")
    frauds = np.bincount(codes, weights=y, minlength=len(sizes))
    sampled = counts > 0
    means = np.zeros_like(sizes)
    means[sampled] = frauds[sampled] / counts[sampled]
    # Sample variance of a 0/1 variable: n / (n - 1) * p * (1 - p)
    variances = np.zeros_like(sizes)
    multi = counts > 1
    variances[multi] = (
        counts[multi] / (counts[multi] - 1) * means[multi] * (1 - means[multi])
    )
    census = counts == sizes
    if (sampled & ~multi & ~census).any():
        raise ValueError("A stratum with a single audited row has no variance.")
    fpc = np.ones_like(sizes)
    fpc[sampled] = 1 - counts[sampled] / sizes[sampled]
    variance = float(
        np.sum(
            sizes[sampled] ** 2 * fpc[sampled] * variances[sampled] / counts[sampled]
        )
    )
    return MissedFraudEstimate(
        total=float(np.sum(sizes * means)),
        standard_error=float(np.sqrt(variance)),
        audit_frauds=int(y.sum()),
    )


def recall_interval(
    alert_frauds: int, estimate: MissedFraudEstimate, confidence: float = 0.95
) -> tuple[float, float, float]:
    """Recall point estimate and interval from the missed-fraud estimate.

    Parameters
    ----------
    alert_frauds
        Frauds confirmed among the alerts, :math:`F_A`.
    estimate
        Output of :func:`estimate_missed_frauds`.
    confidence
        Nominal coverage of the interval.

    Returns
    -------
    tuple of float
        Estimated recall and the lower and upper ends of its interval, NaN
        when no fraud is either confirmed or estimated.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1.")
    z = float(norm.ppf((1 + confidence) / 2))
    upper_total = estimate.total + z * estimate.standard_error
    lower_total = max(
        estimate.total - z * estimate.standard_error, estimate.audit_frauds
    )

    def recall(missed: float) -> float:
        found = alert_frauds + missed
        return alert_frauds / found if found > 0 else float("nan")

    return recall(estimate.total), recall(upper_total), recall(lower_total)


def pilot_rates(
    y_audit: ArrayLike, audit_strata: ArrayLike, n_strata: int
) -> np.ndarray:
    """Fraud rate per stratum from a pilot audit, shrunk away from zero.

    Parameters
    ----------
    y_audit
        Binary labels of the audited rows.
    audit_strata
        Stratum index of each audited row.
    n_strata
        Number of strata.

    Returns
    -------
    numpy.ndarray
        :math:`(x_h + 1/2) / (n_h + 1)` per stratum, which is 1/2 for a
        stratum without audited rows.
    """
    y = np.asarray(y_audit, dtype="float64")
    codes = np.asarray(audit_strata, dtype="int64")
    if y.shape != codes.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("y_audit must be binary and match audit_strata in length.")
    if len(codes) and codes.max() >= n_strata:
        raise ValueError("audit_strata refers to a stratum beyond n_strata.")
    counts = np.bincount(codes, minlength=n_strata)
    frauds = np.bincount(codes, weights=y, minlength=n_strata)
    return (frauds + 0.5) / (counts + 1.0)


def recall_target_se(
    alert_frauds: int,
    missed_total: float,
    half_width: float,
    confidence: float = 0.95,
) -> float:
    r"""Standard error of the missed-fraud total that gives a recall half-width.

    Parameters
    ----------
    alert_frauds
        Frauds confirmed among the alerts, :math:`F_A`, at least 1.
    missed_total
        Anticipated number of missed frauds, :math:`T`.
    half_width
        Target half-width of the recall interval, in (0, 1).
    confidence
        Nominal coverage of the interval.

    Returns
    -------
    float
        Largest :math:`\mathrm{se}(\hat{T})` meeting the target to first
        order.
    """
    if alert_frauds < 1:
        raise ValueError("Planning on recall needs at least one confirmed alert.")
    if missed_total < 0:
        raise ValueError("missed_total must be non-negative.")
    if not 0 < half_width < 1:
        raise ValueError("half_width must lie strictly between 0 and 1.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1.")
    z = float(norm.ppf((1 + confidence) / 2))
    return half_width * (alert_frauds + missed_total) ** 2 / (z * alert_frauds)


def required_sample_size(
    stratum_sizes: ArrayLike,
    stratum_rates: ArrayLike,
    target_se: float,
    allocation: str = "neyman",
    min_per_stratum: int = 2,
) -> int:
    r"""Audit size for which the missed-fraud total has a target standard error.

    Parameters
    ----------
    stratum_sizes
        Number of unflagged rows :math:`N_h` per stratum.
    stratum_rates
        Anticipated fraud rate :math:`p_h` per stratum, such as the output of
        :func:`pilot_rates`.
    target_se
        Target standard error of :math:`\hat{T}`.
    allocation
        ``"neyman"`` (sizes proportional to :math:`N_h S_h`) or
        ``"proportional"``.
    min_per_stratum
        Floor on the audit size of each stratum, as in
        :func:`allocate_sample`.

    Returns
    -------
    int
        Required total audit size, rounded up, at least the sum of the
        per-stratum floors and at most the number of rows.
    """
    sizes = np.asarray(stratum_sizes, dtype="float64")
    rates = np.asarray(stratum_rates, dtype="float64")
    if sizes.shape != rates.shape or (sizes < 0).any():
        raise ValueError("stratum_sizes must be non-negative, one per rate.")
    if ((rates < 0) | (rates > 1)).any():
        raise ValueError("stratum_rates must lie in [0, 1].")
    if target_se <= 0:
        raise ValueError("target_se must be positive.")
    if allocation not in ("neyman", "proportional"):
        raise ValueError("allocation must be 'neyman' or 'proportional'.")
    finite = np.divide(sizes, sizes - 1, out=np.zeros_like(sizes), where=sizes > 1)
    variances = finite * rates * (1 - rates)
    within = float(np.sum(sizes * variances))
    if allocation == "neyman":
        numerator = float(np.sum(sizes * np.sqrt(variances))) ** 2
    else:
        numerator = float(sizes.sum()) * within
    n = numerator / (target_se**2 + within)
    floor = int(np.minimum(sizes, min_per_stratum).sum())
    return int(min(max(np.ceil(n - 1e-9), floor), sizes.sum()))


def audit_report(
    y_true: ArrayLike,
    y_score: ArrayLike,
    flagged: ArrayLike,
    sample_size: int,
    n_strata: int = 4,
    confidence: float = 0.95,
    seed: int = 0,
    min_per_stratum: int = 2,
    allocation: str = "neyman",
    target_half_width: float | None = None,
) -> dict[str, float | int]:
    """Audit the unflagged rows of a fold and estimate the policy's recall.

    Only the labels of the alerts and of the audited rows enter the estimate.
    The remaining labels are used for the observed values reported next to
    it, which exist in an offline evaluation only.

    Parameters
    ----------
    y_true
        Binary labels of the fold.
    y_score
        Scores of the fold, used to form the strata.
    flagged
        Alert decisions of the policy, 1 for an alert.
    sample_size
        Number of unflagged rows to audit, at least 2; capped at the number
        available.
    n_strata
        Requested number of score strata. Reduced when the sample cannot give
        each stratum ``min_per_stratum`` rows.
    confidence
        Nominal coverage of the recall interval.
    seed
        Seed of the audit draw.
    min_per_stratum
        Floor on the audit size of each stratum.
    allocation
        ``"neyman"`` (scores in [0, 1] anticipate the stratum standard
        deviations) or ``"proportional"``.
    target_half_width
        When set, the audit is also treated as a pilot, and the audit size
        under the same strata and allocation that gives a recall interval of
        this half-width is reported as ``planned_audit_size``.

    Returns
    -------
    dict
        Fold and audit sizes, the number of ``strata`` and the
        ``allocation`` used, ``alert_frauds``, ``audit_frauds``,
        ``missed_frauds_estimate`` and its ``missed_frauds_se``,
        ``unflagged_fraud_rate``, ``recall_estimate`` with
        ``recall_lower`` and ``recall_upper``, and the
        ``observed_missed_frauds`` and ``observed_recall``, followed by
        ``target_half_width`` and ``planned_audit_size`` when a target is
        given (NaN without a confirmed alert or an audit).
    """
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype="float64")
    alerts = np.asarray(flagged).astype(bool)
    if not (y.shape == s.shape == alerts.shape) or y.ndim != 1:
        raise ValueError("y_true, y_score, and flagged must be 1-D of equal length.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must be binary.")
    if sample_size < 2:
        raise ValueError("sample_size must be at least 2.")
    if allocation not in ("neyman", "proportional"):
        raise ValueError("allocation must be 'neyman' or 'proportional'.")
    if target_half_width is not None and not 0 < target_half_width < 1:
        raise ValueError("target_half_width must lie strictly between 0 and 1.")
    unflagged = np.flatnonzero(~alerts)
    n_audit = min(sample_size, len(unflagged))
    alert_frauds = int(y[alerts].sum())

    planned = float("nan")
    if n_audit == 0:
        estimate = MissedFraudEstimate(0.0, 0.0, 0)
        strata_used = 0
    else:
        strata_used = max(1, min(n_strata, n_audit // max(min_per_stratum, 1)))
        strata = score_strata(s[unflagged], strata_used)
        sizes = np.bincount(strata)
        strata_used = len(sizes)
        std = None
        if allocation == "neyman":
            std = anticipated_std(s[unflagged], strata)
        alloc = allocate_sample(sizes, n_audit, min_per_stratum, std)
        picked = draw_audit_sample(strata, alloc, np.random.default_rng(seed))
        estimate = estimate_missed_frauds(y[unflagged][picked], strata[picked], sizes)
        if target_half_width is not None and alert_frauds > 0:
            rates = pilot_rates(y[unflagged][picked], strata[picked], len(sizes))
            target_se = recall_target_se(
                alert_frauds, estimate.total, target_half_width, confidence
            )
            planned = required_sample_size(
                sizes, rates, target_se, allocation, min_per_stratum
            )

    recall, lower, upper = recall_interval(alert_frauds, estimate, confidence)
    observed_missed = int(y[~alerts].sum())
    positives = alert_frauds + observed_missed
    report: dict[str, float | int] = {
        "n": len(y),
        "flagged": int(alerts.sum()),
        "unflagged": len(unflagged),
        "audit_size": n_audit,
        "strata": strata_used,
        "allocation": allocation,
        "alert_frauds": alert_frauds,
        "audit_frauds": estimate.audit_frauds,
        "missed_frauds_estimate": estimate.total,
        "missed_frauds_se": estimate.standard_error,
        "unflagged_fraud_rate": (
            estimate.total / len(unflagged) if len(unflagged) else float("nan")
        ),
        "recall_estimate": recall,
        "recall_lower": lower,
        "recall_upper": upper,
        "confidence": confidence,
        "observed_missed_frauds": observed_missed,
        "observed_recall": alert_frauds / positives if positives else float("nan"),
    }
    if target_half_width is not None:
        report["target_half_width"] = target_half_width
        report["planned_audit_size"] = planned
    return report

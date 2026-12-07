import numpy as np
import pytest

from fraud_detection.evaluation.audit_sampling import (
    MissedFraudEstimate,
    allocate_sample,
    anticipated_std,
    audit_report,
    draw_audit_sample,
    estimate_missed_frauds,
    recall_interval,
    score_strata,
)


def _population(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    # Fraud probability rises with the score, as for a useful model
    rng = np.random.default_rng(seed)
    scores = rng.random(n)
    y = (rng.random(n) < 0.002 + 0.08 * scores**3).astype(int)
    return y, scores


def test_score_strata_are_ordered_and_balanced():
    scores = np.random.default_rng(0).random(1000)
    strata = score_strata(scores, 4)
    assert set(strata) == {0, 1, 2, 3}
    assert np.bincount(strata).min() >= 240
    for h in range(3):
        assert scores[strata == h].max() <= scores[strata == h + 1].min()


def test_score_strata_merge_tied_edges():
    strata = score_strata(np.r_[np.zeros(90), np.linspace(0.5, 1, 10)], 5)
    assert strata.max() < 4
    assert set(np.bincount(strata)) and np.bincount(strata).min() > 0


def test_allocation_is_proportional_and_respects_bounds():
    alloc = allocate_sample([100, 300, 600], 100)
    np.testing.assert_array_equal(alloc, [10, 30, 60])
    alloc = allocate_sample([1, 5, 994], 20, min_per_stratum=2)
    assert alloc.sum() == 20
    assert alloc[0] == 1 and alloc[1] >= 2
    assert (alloc <= [1, 5, 994]).all()


def test_allocation_rejects_infeasible_sizes():
    with pytest.raises(ValueError, match="exceeds"):
        allocate_sample([3, 3], 7)
    with pytest.raises(ValueError, match="fewer strata"):
        allocate_sample([50, 50, 50], 5, min_per_stratum=2)


def test_draw_follows_the_allocation_without_repeats():
    strata = np.repeat([0, 1, 2], [40, 30, 30])
    picked = draw_audit_sample(strata, [4, 3, 5], np.random.default_rng(1))
    assert len(np.unique(picked)) == len(picked) == 12
    np.testing.assert_array_equal(np.bincount(strata[picked]), [4, 3, 5])
    again = draw_audit_sample(strata, [4, 3, 5], np.random.default_rng(1))
    np.testing.assert_array_equal(picked, again)


def test_census_gives_the_exact_total_with_zero_variance():
    y, scores = _population(500, seed=2)
    strata = score_strata(scores, 3)
    estimate = estimate_missed_frauds(y, strata, np.bincount(strata))
    assert estimate.total == pytest.approx(y.sum())
    assert estimate.standard_error == 0.0


def test_variance_matches_a_hand_computation():
    # Stratum 0: N=10, sample [0, 1]; stratum 1: N=20, sample [1, 1, 0, 0]
    y = np.array([0, 1, 1, 1, 0, 0])
    strata = np.array([0, 0, 1, 1, 1, 1])
    estimate = estimate_missed_frauds(y, strata, [10, 20])
    assert estimate.total == pytest.approx(10 * 0.5 + 20 * 0.5)
    var = 10**2 * (1 - 2 / 10) * 0.5 / 2 + 20**2 * (1 - 4 / 20) * (1 / 3) / 4
    assert estimate.standard_error == pytest.approx(np.sqrt(var))
    assert estimate.audit_frauds == 3


def test_estimator_rejects_unsampled_strata():
    with pytest.raises(ValueError, match="at least one"):
        estimate_missed_frauds([0, 1], [0, 0], [10, 10])


def test_estimate_is_unbiased_and_interval_covers():
    y, scores = _population(4000, seed=3)
    strata = score_strata(scores, 4)
    sizes = np.bincount(strata)
    alloc = allocate_sample(sizes, 800)
    rng = np.random.default_rng(4)
    totals, covered = [], 0
    for _ in range(400):
        picked = draw_audit_sample(strata, alloc, rng)
        est = estimate_missed_frauds(y[picked], strata[picked], sizes)
        totals.append(est.total)
        covered += abs(est.total - y.sum()) <= 1.96 * est.standard_error
    assert np.mean(totals) == pytest.approx(y.sum(), rel=0.03)
    assert covered / 400 >= 0.9


def test_neyman_allocation_follows_size_times_std():
    alloc = allocate_sample([100, 100, 100], 60, stratum_std=[0.1, 0.2, 0.3])
    np.testing.assert_array_equal(alloc, [10, 20, 30])
    # A zero anticipated deviation still keeps the floor of two rows
    alloc = allocate_sample([100, 100], 40, stratum_std=[0.0, 0.5])
    np.testing.assert_array_equal(alloc, [2, 38])


def test_anticipated_std_from_mean_scores():
    std = anticipated_std([0.1, 0.1, 0.5, 0.5], [0, 0, 1, 1])
    np.testing.assert_allclose(std, [0.3, 0.5])
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        anticipated_std([1.5], [0])


def test_neyman_allocation_reduces_variance_on_calibrated_scores():
    rng = np.random.default_rng(5)
    p = rng.beta(0.3, 30, 6000)
    y = (rng.random(6000) < p).astype(int)

    def spread(n_strata: int, neyman: bool) -> float:
        strata = score_strata(p, n_strata)
        sizes = np.bincount(strata)
        std = anticipated_std(p, strata) if neyman else None
        alloc = allocate_sample(sizes, 600, stratum_std=std)
        draw_rng = np.random.default_rng(1)
        draws = [
            estimate_missed_frauds(y[q], strata[q], sizes).total
            for q in (draw_audit_sample(strata, alloc, draw_rng) for _ in range(400))
        ]
        return float(np.std(draws))

    assert spread(5, neyman=True) < 0.9 * spread(1, neyman=False)


def test_recall_interval_is_ordered_and_bounded_by_audited_frauds():
    estimate = MissedFraudEstimate(total=20.0, standard_error=10.0, audit_frauds=6)
    recall, lower, upper = recall_interval(80, estimate)
    assert recall == pytest.approx(80 / 100)
    assert lower < recall < upper
    # The lower total 20 - 19.6 is raised to the 6 frauds already found
    assert upper == pytest.approx(80 / 86)


def test_recall_is_nan_without_any_fraud():
    recall, lower, upper = recall_interval(0, MissedFraudEstimate(0.0, 0.0, 0))
    assert np.isnan(recall) and np.isnan(lower) and np.isnan(upper)


def test_audit_report_on_a_scored_fold():
    y, scores = _population(5000, seed=7)
    flagged = (scores >= 0.9).astype(int)
    report = audit_report(y, scores, flagged, sample_size=1000, seed=8)
    assert report["flagged"] == flagged.sum()
    assert report["audit_size"] == 1000
    assert report["observed_missed_frauds"] == y[flagged == 0].sum()
    assert report["observed_recall"] == pytest.approx(y[flagged == 1].sum() / y.sum())
    assert report["recall_lower"] <= report["recall_estimate"]
    assert report["recall_estimate"] <= report["recall_upper"]
    assert report["audit_frauds"] <= report["observed_missed_frauds"]


def test_audit_of_every_unflagged_row_is_exact():
    y, scores = _population(300, seed=9)
    flagged = (scores >= 0.8).astype(int)
    report = audit_report(y, scores, flagged, sample_size=10_000)
    assert report["audit_size"] == report["unflagged"]
    assert report["missed_frauds_estimate"] == pytest.approx(
        report["observed_missed_frauds"]
    )
    assert report["recall_estimate"] == pytest.approx(report["observed_recall"])


def test_audit_report_reduces_strata_for_small_samples():
    y, scores = _population(1000, seed=10)
    report = audit_report(y, scores, np.zeros(1000), sample_size=5, n_strata=8)
    assert report["strata"] == 2


def test_audit_report_validates_inputs():
    with pytest.raises(ValueError, match="at least 2"):
        audit_report([0, 1], [0.1, 0.9], [0, 1], sample_size=1)
    with pytest.raises(ValueError, match="equal length"):
        audit_report([0, 1], [0.1], [0, 1], sample_size=2)
    with pytest.raises(ValueError, match="allocation"):
        audit_report([0, 1], [0.1, 0.9], [0, 1], sample_size=2, allocation="x")

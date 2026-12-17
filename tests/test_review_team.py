import numpy as np
import pytest

from fraud_detection.evaluation.review_queue import simulate_queue, summarize_queue
from fraud_detection.evaluation.review_team import TEAM_METRICS, compare_team_sizes


def _fold(n_steps: int = 300, rows_per_step: int = 15, seed: int = 0):
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(1, n_steps + 1), rows_per_step)
    scores = rng.random(len(steps))
    y = (rng.random(len(steps)) < 0.1).astype(int)
    amount = rng.lognormal(10, 1, len(steps))
    types = np.where(rng.random(len(steps)) < 0.5, "TRANSFER", "CASH_OUT")
    return y, scores, steps, amount, types


def test_hand_computed_two_reviewers() -> None:
    # Each of two reviewers does one standard review per step
    durations = np.array([3.0, 1.0, 1.0, 1.0])
    arguments = (
        np.array([0, 1, 1, 0]),
        np.array([0.9, 0.8, 0.7, 0.6]),
        np.array([1, 1, 1, 4]),
        np.array([1.0, 10.0, 20.0, 1.0]),
        0.5,
        2,
        durations,
    )
    single = simulate_queue(*arguments)
    team = simulate_queue(*arguments, reviewers=2)
    assert single.alerts["review_step"].tolist() == [2.0, 2.0, 3.0, 4.0]
    # The long review keeps one reviewer busy to step 3, the other continues
    assert team.alerts["review_step"].tolist() == [3.0, 1.0, 2.0, 4.0]
    assert team.steps["backlog"].tolist() == [2, 1, 0, 0]
    assert team.steps["backlog_work"].tolist() == [3.0, 1.0, 0.0, 0.0]
    assert team.steps["exposed_fraud_amount"].tolist() == [20.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("reviewers", [2, 3, 6])
def test_equal_reviews_match_the_single_server(reviewers: int) -> None:
    # When c divides B, every reviewer completes B / c equal reviews per step
    y, scores, steps, amount, _ = _fold()
    single = simulate_queue(y, scores, steps, amount, 0.6, 6)
    team = simulate_queue(y, scores, steps, amount, 0.6, 6, reviewers=reviewers)
    assert team.alerts.equals(single.alerts)
    np.testing.assert_allclose(team.steps, single.steps, atol=1e-6)


def test_team_never_does_more_work_than_the_single_server() -> None:
    y, scores, steps, amount, _ = _fold()
    durations = np.random.default_rng(2).lognormal(-0.5, 1.0, len(y))
    profile = np.array([0] * 8 + [9] * 8 + [4] * 8)
    runs = [
        simulate_queue(
            y, scores, steps, amount, 0.7, profile, durations, reviewers=size
        )
        for size in (1, 4)
    ]
    work = [run.steps["backlog_work"].to_numpy() for run in runs]
    assert (work[1] >= work[0] - 1e-6).all()
    done = (runs[1].alerts["delay"] >= 0) & runs[1].alerts["review_step"].notna()
    assert done.sum() == runs[1].steps["reviewed"].sum()


def test_single_row_reproduces_the_plain_queue() -> None:
    y, scores, steps, amount, types = _fold(60)
    table = compare_team_sizes(y, scores, steps, amount, types, 0.7, 5, [4, 1, 2])
    assert table.index.tolist() == [1, 2, 4]
    plain = summarize_queue(simulate_queue(y, scores, steps, amount, 0.7, 5))
    for metric in TEAM_METRICS:
        assert table.loc[1, metric] == pytest.approx(plain[metric])
    assert table.loc[1, "delay_vs_single"] == 0
    assert table[["delay_vs_single_lower", "delay_vs_single_upper"]].isna().all().all()


def test_variable_review_times_favour_several_reviewers() -> None:
    y, scores, steps, amount, types = _fold()
    differences = [
        compare_team_sizes(
            y, scores, steps, amount, types, 0.7, 5, [5], cv=cv, n_draws=20
        ).loc[5, "delay_vs_single"]
        for cv in (0.3, 4.0)
    ]
    assert differences[0] > 0 > differences[1]


def test_draws_are_reproducible_and_ranges_ordered() -> None:
    y, scores, steps, amount, types = _fold(60)
    arguments = (y, scores, steps, amount, types, 0.7, 5, [3], {"TRANSFER": 2.0}, 1.0)
    table = compare_team_sizes(*arguments, n_draws=15, seed=4)
    assert table.equals(compare_team_sizes(*arguments, n_draws=15, seed=4))
    row = table.loc[3]
    assert (
        row["delay_vs_single_lower"]
        <= row["delay_vs_single"]
        <= row["delay_vs_single_upper"]
    )


def test_invalid_team_size_rejected() -> None:
    y, scores, steps, amount, types = _fold(5)
    for size in (0, 1.5, True):
        with pytest.raises(ValueError, match="reviewers"):
            simulate_queue(y, scores, steps, amount, 0.5, 5, reviewers=size)
    with pytest.raises(ValueError, match="n_draws"):
        compare_team_sizes(y, scores, steps, amount, types, 0.5, 5, [2], n_draws=0)

r"""Champion-challenger comparison of two training runs on the same test fold.

A challenger (a retrained, retuned, or re-featured model) replaces the
champion only if it is better on the same test rows. Two paired analyses are
reported.

**Alert decisions.** Let :math:`n_{10}` be the number of rows that the
champion classifies correctly and the challenger does not, and :math:`n_{01}`
the reverse. Under the null hypothesis that both rules have the same error
rate, :math:`n_{01} \mid n_{01} + n_{10} \sim \mathrm{Bin}(n_{01} + n_{10},
1/2)`, and the exact McNemar test (McNemar, 1947; Dietterich, 1998) gives the
two-sided p-value. The continuity-corrected statistic
:math:`(|n_{01} - n_{10}| - 1)^2 / (n_{01} + n_{10})` is reported as well. The
discordant rows are split into frauds caught by one rule only and false
alerts raised by one rule only, because the two kinds of error carry very
different costs and the test weighs them equally.

**Ranking.** The PR-AUC difference challenger minus champion receives a paired
block bootstrap interval over steps, with
:func:`fraud_detection.evaluation.uncertainty.paired_pr_auc_difference`.

The McNemar test treats rows as independent. Transactions of one step, and
the two legs of one fraud, are not, so its p-value is optimistic; the block
bootstrap interval does not rely on that assumption.

References
----------
Dietterich, T. G. (1998). Approximate statistical tests for comparing
supervised classification learning algorithms. Neural Computation, 10(7),
1895-1923.

McNemar, Q. (1947). Note on the sampling error of the difference between
correlated proportions or percentages. Psychometrika, 12(2), 153-157.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import binomtest

from fraud_detection.evaluation.metrics import pr_auc
from fraud_detection.evaluation.uncertainty import paired_pr_auc_difference

SCORE_COLUMNS: tuple[str, ...] = ("score", "alert")


@dataclass(frozen=True)
class McNemarResult:
    """Exact McNemar test on paired binary outcomes.

    Attributes
    ----------
    only_a, only_b
        Rows on which only rule A, or only rule B, is correct.
    statistic
        Continuity-corrected chi-square statistic, ``nan`` without discordant
        rows.
    p_value
        Exact two-sided binomial p-value; 1 without discordant rows.
    """

    only_a: int
    only_b: int
    statistic: float
    p_value: float


def mcnemar_test(correct_a: ArrayLike, correct_b: ArrayLike) -> McNemarResult:
    """Exact McNemar test of equal error rates on the same rows.

    Parameters
    ----------
    correct_a, correct_b
        Boolean indicators that rule A and rule B classify each row correctly.

    Returns
    -------
    McNemarResult
        Discordant counts, statistic, and p-value.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Both indicators must be 1-D and of equal length.")
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    if n == 0:
        return McNemarResult(0, 0, np.nan, 1.0)
    statistic = (abs(only_a - only_b) - 1) ** 2 / n
    p_value = binomtest(only_b, n, 0.5).pvalue
    return McNemarResult(only_a, only_b, float(statistic), float(p_value))


def align_runs(
    champion: pd.DataFrame,
    challenger: pd.DataFrame,
    target: str = "isFraud",
    time_column: str = "step",
) -> pd.DataFrame:
    """Join the per-row test scores of two runs and check they share rows.

    Parameters
    ----------
    champion, challenger
        ``test_scores.csv`` of each run, indexed by row, with the time column,
        the label, ``score``, and ``alert``.
    target
        Label column.
    time_column
        Step column.

    Returns
    -------
    pandas.DataFrame
        Rows in champion order with ``step``, the label, and the score and
        alert of each run suffixed ``_champion`` and ``_challenger``.

    Raises
    ------
    ValueError
        If the runs were scored on different rows, steps, or labels.
    """
    required = [time_column, target, *SCORE_COLUMNS]
    for name, frame in (("champion", champion), ("challenger", challenger)):
        missing = sorted(set(required) - set(frame.columns))
        if missing:
            raise ValueError(f"The {name} scores lack columns: {missing}.")
    if not champion.index.sort_values().equals(challenger.index.sort_values()):
        raise ValueError("The runs were evaluated on different test rows.")
    other = challenger.loc[champion.index]
    for column in (time_column, target):
        if not np.array_equal(champion[column].to_numpy(), other[column].to_numpy()):
            raise ValueError(f"The runs disagree on {column!r} for the same rows.")
    joined = champion[required].join(
        other[list(SCORE_COLUMNS)], lsuffix="_champion", rsuffix="_challenger"
    )
    return joined


def _run_summary(y: np.ndarray, scores: np.ndarray, alerts: np.ndarray) -> dict:
    flagged = alerts.astype(bool)
    tp = int((flagged & y).sum())
    return {
        "pr_auc": pr_auc(y, scores),
        "alerts": int(flagged.sum()),
        "tp": tp,
        "fp": int((flagged & ~y).sum()),
        "fn": int((~flagged & y).sum()),
        "recall": tp / y.sum() if y.sum() else np.nan,
        "precision": tp / flagged.sum() if flagged.sum() else np.nan,
    }


def compare_runs(
    joined: pd.DataFrame,
    target: str = "isFraud",
    time_column: str = "step",
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired comparison of champion and challenger on the same test rows.

    Parameters
    ----------
    joined
        Output of :func:`align_runs`.
    target
        Label column.
    time_column
        Step column, the bootstrap block.
    n_resamples
        Bootstrap replicates of the PR-AUC difference; 0 skips the bootstrap.
    confidence
        Coverage of the bootstrap interval.
    seed
        Seed of the bootstrap.

    Returns
    -------
    dict
        ``runs`` (metrics per run), ``discordant`` (frauds caught and false
        alerts raised by one run only), ``mcnemar`` (test on correctness),
        and ``pr_auc_difference`` (challenger minus champion, or ``None``).
    """
    y = joined[target].to_numpy().astype(bool)
    scores = {r: joined[f"score_{r}"].to_numpy() for r in ("champion", "challenger")}
    alerts = {
        r: joined[f"alert_{r}"].to_numpy().astype(bool)
        for r in ("champion", "challenger")
    }
    runs = {r: _run_summary(y, scores[r], alerts[r]) for r in scores}
    champ, chall = alerts["champion"], alerts["challenger"]
    discordant = {
        "frauds_caught_by_champion_only": int((y & champ & ~chall).sum()),
        "frauds_caught_by_challenger_only": int((y & ~champ & chall).sum()),
        "false_alerts_by_champion_only": int((~y & champ & ~chall).sum()),
        "false_alerts_by_challenger_only": int((~y & ~champ & chall).sum()),
    }
    test = mcnemar_test(champ == y, chall == y)
    result: dict[str, Any] = {
        "rows": len(y),
        "frauds": int(y.sum()),
        "runs": runs,
        "discordant": discordant,
        "mcnemar": {
            "correct_champion_only": test.only_a,
            "correct_challenger_only": test.only_b,
            "statistic": test.statistic,
            "p_value": test.p_value,
        },
        "pr_auc_difference": None,
    }
    if n_resamples > 0:
        paired = paired_pr_auc_difference(
            y.astype(int),
            scores["challenger"],
            scores["champion"],
            joined[time_column],
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
        result["pr_auc_difference"] = {
            "estimate": paired.interval.estimate,
            "lower": paired.interval.lower,
            "upper": paired.interval.upper,
            "std_error": paired.interval.std_error,
            "n_valid": paired.interval.n_valid,
            "share_not_positive": paired.share_not_positive,
        }
    return result

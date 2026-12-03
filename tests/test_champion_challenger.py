import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.compare_runs import check_same_data, render_markdown
from fraud_detection.evaluation.champion_challenger import (
    align_runs,
    compare_runs,
    mcnemar_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _scores(score, alert, label=None, steps=None, index=None) -> pd.DataFrame:
    n = len(score)
    return pd.DataFrame(
        {
            "step": steps if steps is not None else np.repeat([1, 2], n // 2),
            "isFraud": label if label is not None else [1, 0] * (n // 2),
            "score": score,
            "alert": alert,
        },
        index=pd.Index(index if index is not None else range(n), name="row"),
    )


def test_mcnemar_counts_and_exact_p_value():
    a = np.array([1, 1, 1, 1, 0, 0, 1, 1], dtype=bool)
    b = np.array([0, 0, 0, 1, 1, 0, 1, 1], dtype=bool)
    result = mcnemar_test(a, b)
    assert (result.only_a, result.only_b) == (3, 1)
    # Two-sided exact binomial test with 1 success in 4 trials
    assert result.p_value == pytest.approx(0.625)
    assert result.statistic == pytest.approx(0.25)


def test_mcnemar_without_discordant_rows():
    same = np.array([True, False, True])
    result = mcnemar_test(same, same)
    assert result.p_value == 1.0
    assert np.isnan(result.statistic)


def test_align_runs_follows_the_champion_order():
    champion = _scores([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0])
    challenger = champion.iloc[::-1].assign(score=[0.3, 0.7, 0.4, 0.6])
    joined = align_runs(champion, challenger)
    assert list(joined.index) == [0, 1, 2, 3]
    assert joined["score_challenger"].tolist() == [0.6, 0.4, 0.7, 0.3]


def test_align_runs_rejects_different_rows_or_labels():
    champion = _scores([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0])
    with pytest.raises(ValueError, match="different test rows"):
        align_runs(
            champion, _scores([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0], index=[4, 5, 6, 7])
        )
    relabelled = champion.assign(isFraud=[0, 0, 1, 0])
    with pytest.raises(ValueError, match="isFraud"):
        align_runs(champion, relabelled)
    with pytest.raises(ValueError, match="lack columns"):
        align_runs(champion, champion.drop(columns="alert"))


def test_compare_runs_discordance_and_bootstrap():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.2).astype(int)
    steps = np.repeat(np.arange(40), 10)
    strong = np.clip(0.6 * y + rng.normal(0.2, 0.15, n), 0, 1)
    weak = np.clip(0.2 * y + rng.normal(0.3, 0.2, n), 0, 1)
    champion = _scores(weak, (weak >= 0.45).astype(int), y, steps)
    challenger = _scores(strong, (strong >= 0.45).astype(int), y, steps)
    result = compare_runs(align_runs(champion, challenger), n_resamples=200)
    d = result["discordant"]
    runs = result["runs"]
    assert (
        runs["challenger"]["tp"] - runs["champion"]["tp"]
        == d["frauds_caught_by_challenger_only"] - d["frauds_caught_by_champion_only"]
    )
    assert result["mcnemar"]["p_value"] < 0.01
    diff = result["pr_auc_difference"]
    assert diff["estimate"] == pytest.approx(
        runs["challenger"]["pr_auc"] - runs["champion"]["pr_auc"]
    )
    assert diff["lower"] > 0
    assert "Exact McNemar test" in render_markdown(result)


def test_runs_on_different_data_are_refused():
    with pytest.raises(ValueError, match="synthetic"):
        check_same_data({"synthetic_data": True}, {"synthetic_data": False})
    with pytest.raises(ValueError, match="digests"):
        check_same_data({"data_sha256": "a"}, {"data_sha256": "b"})
    check_same_data({"data_sha256": None}, {"data_sha256": "b"})


def test_cli_compares_two_training_runs(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["resampling"] = {"method": "class_weight", "sampling_strategy": 0.1}
    raw["evaluation"]["bootstrap_resamples"] = 0
    runs = {}
    for name, depth in (("champion", 2), ("challenger", 4)):
        raw["model"]["params"] = {"n_estimators": 30, "max_depth": depth, "n_jobs": 1}
        config = tmp_path / f"{name}.yaml"
        config.write_text(yaml.safe_dump(raw))
        runs[name] = tmp_path / name
        args = ["--config", str(config), "--synthetic-rows", "8000"]
        assert cli.main(["train", *args, "--output", str(runs[name])]) == 0
    scores = pd.read_csv(runs["champion"] / "test_scores.csv", index_col="row")
    assert list(scores.columns) == ["step", "isFraud", "score", "alert"]
    out = tmp_path / "comparison"
    code = cli.main(
        [
            "compare-runs",
            "--champion",
            str(runs["champion"]),
            "--challenger",
            str(runs["challenger"]),
            "--resamples",
            "50",
            "--output",
            str(out),
        ]
    )
    assert code == 0
    record = json.loads((out / "champion_challenger.json").read_text())
    assert record["rows"] == len(scores)
    assert record["synthetic_data"] is True
    assert (out / "champion_challenger.md").is_file()

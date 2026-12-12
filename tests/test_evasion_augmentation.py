import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fraud_detection import cli
from fraud_detection.config import load_config
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.evasion_augmentation import (
    MODELS,
    RANDOM_MODELS,
    AugmentationSettings,
    augmentation_from_config,
    generalisation_grid,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"n_estimators": 40, "max_depth": 3, "n_jobs": 1}


@pytest.fixture(scope="module")
def config():
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    evaluation = replace(config.evaluation, bootstrap_resamples=200)
    return replace(
        config, model=replace(config.model, params=PARAMS), evaluation=evaluation
    )


@pytest.fixture(scope="module")
def log() -> pd.DataFrame:
    return generate_paysim_like(n_rows=4_000, fraud_rate=0.02, n_steps=60, seed=5)


@pytest.fixture(scope="module")
def output(log, config):
    settings = AugmentationSettings(parts=3, steps=2, test_parts=3, test_steps=2)
    return augmentation_from_config(log, config, settings)


def test_every_model_is_scored_on_both_test_logs(output):
    table = output.table
    assert table.index.names == ["test_log", "model"]
    assert list(table.index) == [
        (log, model) for log in ("clean", "evasion") for model in MODELS
    ]
    assert table["events"].nunique() == 1
    assert (table["events"] > 0).all()


def test_difference_is_the_gap_in_event_recall(output):
    table = output.table
    assert table.xs("reference", level="model")["recall_difference"].isna().all()
    for log in ("clean", "evasion"):
        rows = table.loc[log]
        gap = rows["event_recall"] - rows.loc["reference", "event_recall"]
        for model in ("augmented", "augmented_weighted"):
            assert rows.loc[model, "recall_difference"] == pytest.approx(gap[model])
            assert (
                rows.loc[model, "lower"] - 1e-12
                <= rows.loc[model, "recall_difference"]
                <= rows.loc[model, "upper"] + 1e-12
            )
            assert 0 <= rows.loc[model, "share_not_positive"] <= 1


def test_weighting_changes_the_fit(output):
    thresholds = output.thresholds
    assert thresholds["augmented"] != thresholds["augmented_weighted"]


def test_copies_and_thresholds_are_reported(output):
    assert output.copies > 0
    assert set(output.thresholds) == set(MODELS)


def test_without_resamples_no_interval_is_computed(log, config):
    evaluation = replace(config.evaluation, bootstrap_resamples=0)
    plain = replace(config, evaluation=evaluation)
    settings = AugmentationSettings(parts=2)
    table = augmentation_from_config(log, plain, settings).table
    assert "lower" not in table.columns
    augmented = table.drop(index="reference", level="model")
    assert augmented["recall_difference"].notna().all()


@pytest.fixture(scope="module")
def grid(log, config):
    settings = AugmentationSettings(parts=3, steps=2)
    return generalisation_grid(log, config, settings, (1, 3), (1, 2))


def test_grid_scores_every_model_on_every_test_edit(grid):
    table = grid.table
    assert table.index.names == ["test_parts", "test_steps", "test_delay", "model"]
    assert list(table.index) == [
        (m, s, 0, model) for m in (1, 3) for s in (1, 2) for model in MODELS
    ]
    assert table["events"].nunique() == 1


def test_grid_cells_match_the_single_comparison(grid, output):
    trained = grid.table.loc[(3, 2, 0)]
    single = output.table.loc["evasion"]
    pd.testing.assert_frame_equal(trained, single, check_names=False)
    clean = grid.table.loc[(1, 1, 0)]
    pd.testing.assert_frame_equal(clean, output.table.loc["clean"], check_names=False)
    assert grid.thresholds == output.thresholds


def test_one_test_part_leaves_the_log_unedited(grid):
    table = grid.table
    pd.testing.assert_frame_equal(table.loc[(1, 1, 0)], table.loc[(1, 2, 0)])


def test_grid_rejects_empty_or_invalid_edits(log, config):
    settings = AugmentationSettings(parts=2)
    with pytest.raises(ValueError, match="empty"):
        generalisation_grid(log, config, settings, (), (1,))
    with pytest.raises(ValueError, match="at least 1"):
        generalisation_grid(log, config, settings, (0, 2), (1,))
    with pytest.raises(ValueError, match="empty"):
        generalisation_grid(log, config, settings, (2,), (1,), ())
    with pytest.raises(ValueError, match="non-negative"):
        generalisation_grid(log, config, settings, (2,), (1,), (-1,))


def test_grid_crosses_test_delays(log, config):
    settings = AugmentationSettings(parts=3, steps=2, delay=2)
    grid = generalisation_grid(log, config, settings, (3,), (2,), (0, 2))
    assert list(grid.table.index.unique("test_delay")) == [0, 2]
    single = augmentation_from_config(
        log,
        config,
        replace(settings, test_parts=3, test_steps=2, test_delay=2),
    )
    pd.testing.assert_frame_equal(
        grid.table.loc[(3, 2, 2)], single.table.loc["evasion"], check_names=False
    )


def test_random_edits_add_two_models(log, config, output):
    settings = AugmentationSettings(
        parts=3, steps=2, test_parts=3, test_steps=2, random_parts=(2, 3, 4)
    )
    mixed = augmentation_from_config(log, config, settings)
    models = (*MODELS, *RANDOM_MODELS)
    assert list(mixed.table.index) == [
        (log_name, model) for log_name in ("clean", "evasion") for model in models
    ]
    assert set(mixed.thresholds) == set(models)
    assert mixed.random_copies > 0 and output.random_copies == 0
    fixed = mixed.table.drop(index=list(RANDOM_MODELS), level="model")
    pd.testing.assert_frame_equal(fixed, output.table)
    random_rows = mixed.table.xs("augmented_random", level="model")
    assert random_rows["recall_difference"].notna().all()


def test_delayed_copies_add_cash_outs_and_edit_the_test_log(log, config, output):
    settings = AugmentationSettings(
        parts=3, steps=2, test_parts=3, test_steps=2, delay=2, test_delay=2
    )
    delayed = augmentation_from_config(log, config, settings)
    assert delayed.copies > output.copies
    assert delayed.table.index.equals(output.table.index)
    clean = delayed.table.xs("clean", level="test_log")
    reference = output.table.xs("clean", level="test_log")
    # The reference model and the clean log do not depend on the copies
    assert clean.loc["reference", "event_recall"] == pytest.approx(
        reference.loc["reference", "event_recall"]
    )
    mixed = augmentation_from_config(
        log, config, replace(settings, random_parts=(2, 3), random_delays=(0, 2))
    )
    assert mixed.random_copies > 0


def test_cli_writes_outputs(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["evaluation"]["bootstrap_resamples"] = 100
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    options = ["--parts", "4", "--steps", "2", "--test-parts", "8"]
    assert cli.main(["evasion-augmentation", *options, *args]) == 0
    run = json.loads((out / "evasion_augmentation_run.json").read_text())
    assert run["synthetic_data"] is True
    assert run["settings"] == {
        "parts": 4,
        "steps": 2,
        "test_parts": 8,
        "test_steps": 2,
        "cap": None,
        "random_parts": [],
        "random_steps": [],
        "delay": 0,
        "test_delay": 0,
        "random_delays": [],
    }
    assert run["training_copies"] > 0
    table = pd.read_csv(out / "evasion_augmentation.csv", index_col=[0, 1])
    assert list(table.index.names) == ["test_log", "model"]
    assert len(table) == 2 * len(MODELS)
    markdown = (out / "evasion_augmentation.md").read_text()
    assert markdown.startswith("| test_log | model |")


def test_cli_writes_the_grid(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text())
    raw["model"]["params"] = PARAMS
    raw["evaluation"]["bootstrap_resamples"] = 0
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw))
    out = tmp_path / "evasion"
    args = ["--config", str(config), "--synthetic-rows", "30000", "--output", str(out)]
    options = ["--parts", "4", "--steps", "2", "--grid-parts", "1", "4", "8"]
    options += ["--random-parts", "2", "8"]
    assert cli.main(["evasion-augmentation", *options, *args]) == 0
    run = json.loads((out / "evasion_augmentation_grid_run.json").read_text())
    assert run["grid"] == {
        "test_parts": [1, 4, 8],
        "test_steps": [2],
        "test_delays": [0],
    }
    assert run["settings"] == {
        "parts": 4,
        "steps": 2,
        "cap": None,
        "random_parts": [2, 8],
        "random_steps": [],
        "delay": 0,
        "random_delays": [],
    }
    assert run["random_training_copies"] > 0
    table = pd.read_csv(out / "evasion_augmentation_grid.csv", index_col=[0, 1, 2, 3])
    names = ["test_parts", "test_steps", "test_delay", "model"]
    assert list(table.index.names) == names
    assert len(table) == 3 * (len(MODELS) + len(RANDOM_MODELS))
    assert not (out / "evasion_augmentation.csv").exists()

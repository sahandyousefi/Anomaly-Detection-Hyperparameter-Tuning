# Contributing

This document describes how to set up a development environment, the conventions the code follows, and the checks a change must pass. The statistical protocol that every change must preserve is in [docs/methodology.md](docs/methodology.md); the module layout is in [docs/architecture.md](docs/architecture.md).

## Development environment

Python 3.10 or later is required. CI runs on 3.10 and 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Install the extras that the part of the code you are changing needs, for example `pip install -e ".[dev,tune,serve]"`, or `make install-all` for all of them. Tests that need a missing extra are skipped, so run the suite with the relevant extras installed before opening a pull request.

## Checks

```bash
make lint      # ruff check and ruff format --check
make test      # pytest
make check     # both, as in CI
make smoke     # tune, train-tuned, and evaluate end to end on synthetic data
```

A change is ready when `make check` passes with the extras it touches installed and, for changes to training, tuning, or evaluation, when `make smoke` completes.

## Code conventions

- Formatting and linting are done by ruff with its default line length of 88. The rule set is in `pyproject.toml` and includes pydocstyle with the NumPy convention for everything under `src/`.
- Every public module, class, and function has a docstring. Functions with more than one non-obvious argument use NumPy-style `Parameters` and `Returns` sections. Mathematical notation in docstrings uses `:math:` roles in raw strings and follows the symbols defined in `docs/methodology.md`.
- Type hints are required on public functions. Use `from __future__ import annotations` and built-in generics (`list[str]`, `X | None`).
- Comments explain why, not what. A comment that restates the next line should be removed.
- Optional dependencies (LightGBM, CatBoost, Optuna, PyTorch, MLflow, FastAPI) are imported only by the modules that need them, and those modules are imported lazily by the rest of the package, so that `import fraud_detection` and the core commands work with the base install. A new heavy dependency goes into an extra in `pyproject.toml`, not into `dependencies`.
- New model families implement the interface in `fraud_detection.models.base`: a fit function with the signature `fit(train, X_validation, y_validation, params, seed)` returning an object with `predict_scores(X)`, registered in `MODEL_REGISTRY`. If the family needs an optional dependency, add it to `MODEL_DEPENDENCIES` in `fraud_detection.evaluate`.
- Configuration lives in `configs/default.yaml` and is read through the typed dataclasses in `fraud_detection.config`. Validate new settings in `__post_init__` and raise `ConfigError` with a message that names the setting.

## Methodological rules

These rules protect the validity of reported results. A change that breaks one of them is a bug, even if all tests pass.

1. Features use only information available at the time of the transaction. Account aggregates use transactions with strictly smaller `step`, and no feature uses labels.
2. Splits are chronological on `step`. No row of a later period may enter an earlier one.
3. Rebalancing is applied to the training fold only. Validation and test folds keep the observed prevalence.
4. Hyperparameters, early stopping, calibration, and thresholds are chosen without the test period. The test period is scored once, after every choice is fixed.
5. The real PaySim file is never committed and never used in tests. Tests use `fraud_detection.data.synthetic.generate_paysim_like` or hand-built fixtures.
6. Numbers reported in documentation come from a recorded run. Runs on synthetic data are labelled as such and are not presented as PaySim results.

## Tests

- Place tests in `tests/test_<module>.py`. Keep them fast: use a few thousand synthetic rows and small model settings.
- For a new feature, add a fixture-based test with a hand-computed expected value, and extend the leakage tests in `tests/test_leakage.py` if the feature uses account history. Point-in-time features are also covered by the Hypothesis properties in `tests/test_point_in_time_properties.py`, which run with every enabled feature group.
- For a new model family, add a test that fits it on synthetic data, checks the shape and range of `predict_scores`, and checks that a fixed seed reproduces the scores.
- Guard tests that need an optional dependency with `pytest.importorskip`.

## Commits and pull requests

- One logical change per commit. Write the subject in the imperative mood and keep it under 72 characters, for example `Add PSI drift for categorical features`. Use the body to explain why the change is needed when that is not obvious.
- Update `ROADMAP.md` in the same commit when a roadmap item is completed.
- If a change alters the feature set, the feature schema version of new artifacts changes as well. State this in the pull request, since previously trained artifacts will no longer accept the new inputs.
- Update the relevant documentation (`README.md`, `docs/`, the model card) in the same pull request as the behaviour it describes.

# Architecture

This document describes how data moves through the package, from the raw PaySim log to a scored alert, and which module owns each stage. The statistical design behind each stage (why features are point-in-time, why thresholds come from validation) is in [methodology.md](methodology.md).

## Pipeline

```mermaid
flowchart TD
    raw[("Raw log<br/>data/raw/*.csv")]
    synth["Synthetic generator<br/>data/synthetic.py"]
    pin["Content hash pin<br/>data/versioning.py"]
    load["Schema-validated load<br/>data/load.py"]
    feats["Point-in-time features<br/>features/build.py, features/network.py,<br/>features/sequence.py"]
    split["Chronological split on step<br/>data/split.py"]
    resample["Rebalance training fold only<br/>data/resample.py"]
    tune["Optuna search, time-series folds<br/>tuning/, tune.py"]
    fit["Fit model family<br/>models/"]
    thr["Threshold on validation<br/>evaluation/thresholds.py"]
    test["Single test evaluation<br/>evaluation/metrics.py"]
    cmp["Model comparison<br/>evaluate.py"]
    explain["SHAP, reason codes<br/>explain/"]
    art[("Scoring artifact<br/>model, feature schema, manifest")]
    track[("MLflow run<br/>tracking/")]
    api["HTTP scoring service<br/>serving/api.py"]
    batch["Offline batch scoring<br/>serving/batch.py"]
    drift["PSI and KS drift report<br/>monitoring/drift.py"]

    raw --> pin
    raw --> load
    synth --> feats
    load --> feats
    feats --> split
    split -->|train| resample
    split -->|train + validation| tune
    tune -->|best_params.yaml| fit
    resample --> fit
    split -->|validation| fit
    fit --> thr
    split -->|validation| thr
    thr --> test
    split -->|test| test
    fit --> cmp
    fit --> explain
    thr --> art
    test --> track
    art --> api
    art --> batch
    art --> drift
    explain --> api
    explain --> batch
```

Arrows show data dependencies, and edge labels name the period or file that is passed on. The test period enters only at the evaluation step, after the model, its hyperparameters, and its threshold are fixed.

## Stages

| Stage | Module | Input | Output |
|---|---|---|---|
| Data pinning | `data.versioning` | Raw CSV | `data/<stem>.manifest.json` with SHA-256, size, row and column counts |
| Loading | `data.load` | Raw CSV | Typed `DataFrame` with validated columns |
| Synthetic data | `data.synthetic` | Row count, seed | PaySim-shaped `DataFrame` for tests and CI |
| Feature construction | `features.build`, `features.sequence` | Full chronological log | Row-level, point-in-time, balance, and history columns |
| Split | `data.split` | Feature table | Train, validation, and test periods by `step` |
| Rebalancing | `data.resample` | Training period | Undersampled, SMOTE, or weighted training fold |
| Tuning | `tuning.optuna_search`, `tuning.nested_cv`, `tune` | Training and validation periods | Optuna study, `best_params.yaml`, study figures |
| Model fitting | `models.*` behind `models.base.FraudModel` | Rebalanced training fold, validation fold | Fitted model exposing `predict_scores` |
| Thresholding | `evaluation.thresholds` | Validation scores and labels | Threshold $t^\ast$ by cost or target recall |
| Evaluation | `evaluation.metrics`, `evaluation.calibration` | Test scores, $t^\ast$ | PR-AUC, ROC-AUC, cost, confusion counts, Brier score |
| Comparison | `evaluation.model_comparison`, `evaluate` | Candidate families | Table sorted by validation PR-AUC |
| Explanation | `explain.*` | Fitted model, feature rows | SHAP values, reason codes, importance and stability reports |
| Packaging | `serving.artifact` | Model, features, $t^\ast$, account state | `model.pkl`, `feature_schema.json`, `manifest.json`, optional `account_state.pkl` |
| Tracking | `tracking.mlflow_run`, `tracking.pyfunc_model` | Run outputs | MLflow parameters, metrics, artifacts, pyfunc model |
| Online scoring | `serving.api`, `serving.schemas` | JSON transactions with history | Score, alert, reason codes |
| Offline scoring | `serving.batch` | CSV window and earlier history | Scored CSV and labelled-batch metrics |
| Monitoring | `monitoring.drift`, `monitoring.change_detection` | Reference and current periods | Per-feature and score PSI and KS, Page-Hinkley alarms on the per-step alert rate and mean score |

## Command-line entry points

The console script `fraud-detection` (`fraud_detection.cli`) exposes one subcommand per stage that a user runs directly. Each reads the same configuration file, so a change in `configs/default.yaml` applies to every stage.

| Command | Purpose | Main outputs |
|---|---|---|
| `data pin`, `data verify` | Record or check the content hash of the raw file | Manifest in `data/` (tracked, unlike `data/raw/`) |
| `tune` | Hyperparameter search on the tuning period | `best_params.yaml`, study database, figures |
| `train` | Fit, threshold, and evaluate one model | `metrics.json`, `split_summary.csv`, `test_segments.csv`, `test_intervals.csv`, `validation_test_drift.csv`, `figures/`, `artifact/` |
| `evaluate` | Compare model families on identical folds | Comparison table (CSV and Markdown) |
| `backtest` | Refit, threshold, and evaluate at successive rolling origins | Per-window table and its spread (CSV and Markdown) |
| `retraining` | Score the last steps with a static model, with models refitted on a schedule, and with refits triggered by score drift | Per-window and per-policy tables (CSV and Markdown) |
| `label-delay` | Refit with the labels of the latest training steps withheld, dropped, relabelled, or reweighted | Test metrics per delay (CSV and Markdown) |
| `feedback-loop` | Refit on a labelling period in which only alerts and a stratified audit are labelled, against full labels | `feedback_loop.csv`, paired differences, `feedback_loop_run.json` |
| `evasion` | Edit fraudulent test rows (amount splitting within one step or across steps, delayed cash-out, spread splitting combined with a delayed cash-out, routing through a chain of intermediate accounts, collection of several thefts by one receiving account, or a network of thefts that share both, with one or several parallel chains), rebuild features, and score at the fixed threshold; `best-response` scores a grid of combined edits and picks the cheapest evading edit per event; `shared-mule` and `mule-network` add the account-level PR-AUC of the receiving-account ranking; with `--ablate`, repeat with each of the balance, network, second-order network, or window feature groups disabled; with `--window-steps` alone, repeat per window length of the transfer aggregates | `evasion_<strategy>.csv` and `.md`, `evasion_<strategy>_run.json`, `evasion_best_response_events.csv` for the best response, or the same files with a `_feature_ablation` or `_window_ablation` suffix |
| `evasion-augmentation` | Fit without, with, and with $1/k$-weighted split and spread copies of the training-fold fraud transfers, optionally with delayed cash-outs (one fixed edit, and optionally edits drawn per transfer), and compare clean and evasion test event recall with a paired block bootstrap; with `--grid-parts`, `--grid-steps`, and `--grid-delays`, score the same models on a grid of test edits $(m', s', d')$ | `evasion_augmentation.csv` and `.md`, `evasion_augmentation_run.json`, or the same files with a `_grid` suffix |
| `routing-augmentation` | Fit without, with, and with $1 / (r (k + 1))$-weighted copies of the training thefts routed through mule networks, and compare event recall on a grid of routed test logs with a paired block bootstrap; with `--best-response`, give each group of test thefts the routing of the grid that exposes the fewest thefts against each model | `routing_augmentation.csv` and `.md`, `routing_augmentation_run.json`, and with the best response `routing_best_response.csv` and `.md`, `routing_best_response_run.json`, `routing_best_response_groups.csv` |
| `iterated-response` | Alternate the best response of the training-fold fraud events, probed against detectors cross-fitted on blocks of the training fold, with refits on copies of the evading thefts (accumulated or replaced per round, unweighted or weighted $1/k$); score each round's detector on the test fold under the best response, with a paired block bootstrap interval against round 0 and the alert count on the unedited log | `iterated_response.csv` and `.md`, `iterated_response_run.json` |
| `report` | Collect the outputs of a training run, and of `backtest`, `label-delay`, `retraining`, and the evasion commands when given, into one document; the evasion tables keep the event-level columns and the settings of each run | `report.md` |
| `score` | Score a file offline with a saved artifact | Scored rows, summary, optional metrics |
| `drift` | Compare feature and score distributions between periods and detect changes step by step | `drift.csv`, `step_series.csv`, `change_points.csv`, `drift.md`, `summary.json` |

The `Makefile` chains these commands (`make tune train-tuned evaluate`) and runs the same chain on synthetic data in CI (`make smoke`).

## Design decisions

**One feature path for training and scoring.** The HTTP service and the `score` command call the same feature builder as training, on raw transactions plus the account history that precedes them. The service can instead hold that history as an incremental account state (`features.state`), whose features agree with the batch builder on the same log; a property test with Hypothesis checks this agreement on random logs and random request boundaries. The artifact stores the ordered feature list and dtypes, and its version is a digest of that content; a request whose features do not match is rejected rather than coerced. This removes the most common source of training and serving skew in tabular models.

**A single model interface.** Every family implements `fit(train, X_validation, y_validation, params, seed)` and `predict_scores(X)`. Thresholding, evaluation, explanation, tuning, and packaging depend only on this interface, so a new family needs one module and an entry in `models.base.MODEL_REGISTRY`.

**Optional dependencies by stage.** The core install covers data, features, XGBoost, evaluation, and SHAP. LightGBM and CatBoost (`gbm`), Optuna (`tune`), PyTorch (`dl`), MLflow (`track`), and FastAPI (`serve`) are extras. Modules import them lazily and tests skip when they are absent, which keeps the CI install small.

**Provenance in every output.** A training run writes the model parameters, rebalancing settings, seed, package version, library versions, and the SHA-256 of the raw file into `metrics.json`, and the seed, package version, and data hash into the artifact manifest. Runs on generated data are marked `synthetic_data: true`, so their numbers cannot be mistaken for PaySim results.

## Limitations

- Point-in-time features require the earlier transactions of each account at scoring time. With a stored account state the service keeps them in memory in one process; the state is not shared across replicas, is not persisted while the service runs, and absorbs a retried request twice, since transactions are not deduplicated by identifier. Memory grows with the number of accounts and of distinct sender-receiver pairs.
- Feature construction runs in memory with pandas. The full PaySim log (6.36 million rows) fits on a workstation, but a larger log would need a chunked or out-of-core implementation of the account aggregates.
- The artifact is a pickled model. It is portable only across compatible versions of the model library; `metrics.json` records the versions used in training, but loading does not check them.

# Transaction Fraud Detection on PaySim

[![CI](https://github.com/sahandyousefi/Anomaly-Detection-Hyperparameter-Tuning/actions/workflows/ci.yml/badge.svg)](https://github.com/sahandyousefi/Anomaly-Detection-Hyperparameter-Tuning/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python package for detecting fraudulent mobile money transactions in the PaySim simulation (Lopez-Rojas et al., 2016). It builds point-in-time account features without lookahead, evaluates every model on a chronological split at the observed fraud prevalence, tunes hyperparameters with Optuna on time-series folds, chooses the alert threshold by expected misclassification cost on a validation period, and attaches SHAP-based reason codes to each alert. The same feature code is used for training, offline batch scoring, and an HTTP scoring service.

The project started as a single Kaggle notebook. That notebook had several methodological defects (Section 3), and its reported metrics are withdrawn. It is kept unchanged in `notebooks/00_original_exploration.ipynb` as a record.

## Contents

1. [Problem formulation](#1-problem-formulation)
2. [Data](#2-data)
3. [Corrections to the original analysis](#3-corrections-to-the-original-analysis)
4. [Method](#4-method)
5. [Results](#5-results)
6. [Installation](#6-installation)
7. [Usage](#7-usage)
8. [Project structure](#8-project-structure)
9. [Testing and continuous integration](#9-testing-and-continuous-integration)
10. [Limitations](#10-limitations)
11. [Documentation](#11-documentation)
12. [References](#references)

## 1. Problem formulation

Each transaction $i$ has a feature record $x_i$, a label $y_i \in \{0, 1\}$, and an hourly time index $\tau_i$. The goal is a score $s(x)$ and a threshold $t$ such that the alert rule $\hat{y}(x) = \mathbf{1}\{s(x) \ge t\}$ minimises the misclassification cost

$$
C(t) = c_{FN} \, FN(t) + c_{FP} \, FP(t)
$$

on transactions that occur after the training period. The default costs are $c_{FP} = 1$ and $c_{FN} = 25$: one missed fraud costs as much as 25 reviews of legitimate transactions. Two properties of the data drive the design. Fraud is rare (prevalence $\pi \approx 1.3 \times 10^{-3}$), so all metrics are computed at the observed class ratio. The data are ordered in time, so every feature, split, tuning fold, and evaluation respects that order. The full formulation and notation are in [docs/methodology.md](docs/methodology.md).

## 2. Data

PaySim is an agent-based simulation of a mobile money service, calibrated on aggregated logs of a real operator. The public release (Kaggle `ealaxi/paysim1`) contains 6,362,620 transactions over 743 hourly steps, of which 8,213 are labelled fraudulent.

| Column | Description |
|---|---|
| `step` | Hour index of the simulation, 1 to 743 |
| `type` | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, or `TRANSFER` |
| `amount` | Transaction amount |
| `nameOrig`, `nameDest` | Originator and destination account; destinations starting with `M` are merchants |
| `oldbalanceOrg`, `newbalanceOrig` | Originator balance before and after the transaction |
| `oldbalanceDest`, `newbalanceDest` | Destination balance before and after the transaction |
| `isFraud` | Label |
| `isFlaggedFraud` | Output of the simulator's rule (transfers above 200,000); used only as a baseline |

Fraud occurs only in `TRANSFER` and `CASH_OUT`: a compromised account transfers its balance to a mule account, which then cashes it out. The raw file is not stored in the repository. Download instructions and the content-hash pinning procedure are in [data/README.md](data/README.md). Tests, notebooks, and CI use a synthetic generator with the same schema and fraud mechanism (`fraud_detection.data.synthetic.generate_paysim_like`).

## 3. Corrections to the original analysis

The original notebook reported 94.3 percent accuracy and 0.86 fraud recall. These figures are not valid estimates of out-of-sample performance, for the following reasons:

| Defect in the notebook | Consequence | Correction in the package |
|---|---|---|
| Engineered features were added after undersampling, and the split used the resampled frame without them | None of the engineered features reached the model | Features are built first, the table is split, and only the training fold is rebalanced |
| `is_transfer` and `is_cashout` were computed after label encoding of `type` | Both flags were constant at 0 | Type flags are built from the raw strings |
| Account aggregates were computed on the full log before splitting | Training rows used test-period information | Aggregates use only strictly earlier transactions of the same account |
| Random 80/20 split | Future transactions informed the model of past ones | Chronological 70/15/15 split on `step` |
| Metrics on an undersampled test set | Precision overstated relative to the real class ratio | Validation and test folds keep the observed prevalence |
| Threshold of 0.15 set by hand; no search | Operating point and hyperparameters not optimised | Threshold chosen on validation by cost or target recall; Optuna search on time-series folds |

## 4. Method

### Features

All features are row-level or point-in-time, and none uses labels, so they are computed once on the chronological log before splitting.

- **Row-level:** type indicators, cyclic hour of day, merchant-destination flag, $\log(1 + a_i)$, and an amount bin that includes the 200,000 rule limit.
- **Point-in-time account aggregates:** for originator and destination, the count, mean, and standard deviation of earlier amounts and the time since the previous transaction, computed over $P(i) = \{ j : u(j) = u(i),\ \tau_j < \tau_i \}$. The ratio of the amount to the originator's prior mean is added.
- **Point-in-time network features:** the number of distinct earlier senders to the destination, the share of its earlier inflows that were transfers, and the number of earlier inflows (all, and transfers only) to the originator, which marks accounts that receive money and then pay it out. Switched by `features.network_features`.
- **Second-order network features:** the number of distinct accounts two transfers upstream of the originator and of the destination, along paths whose second hop does not precede the first. They register several victims behind one intermediate account. Switched by `features.second_order_network`, off by default.
- **Windowed transfer aggregates:** the count and sum of transfers sent by the originator and received by the destination in the $h$ steps before the current one, which register a burst of small transfers that a whole-history mean dilutes. Enabled by `features.window_steps` $= h > 0$; the account-state store of the scoring service keeps only the last $h$ steps per account for them.
- **Pass-through features:** the share of the transfer inflow of the last $h$ steps that an account has sent on by transfer or cash-out, with outflow matched only to earlier inflow, and the steps since the account last received a transfer, for originator and destination. They describe an account that forwards what it receives. Enabled by `features.pass_through_steps` $= h > 0$.
- **Balance reconciliation residuals:** the difference between the recorded new balance and the balance implied by the old balance and the amount, for both accounts. They are strongly predictive in PaySim, partly because of how the simulator records balances, and can be switched off with `features.balance_features: false` for an ablation.
- **Account histories:** optionally, the $L$ most recent earlier transactions of each account as lag columns, used by the GRU model.

### Split and class imbalance

The step range is cut into training, validation, and test periods of 70, 15, and 15 percent of the distinct steps. The validation period sets early stopping and the threshold; the test period is scored once, after all choices are made. Rebalancing (random undersampling, SMOTE (Chawla et al., 2002), or class weighting) is applied to the training fold only.

### Models

All families share one interface, `fit(train, X_validation, y_validation, params, seed)` returning an object with `predict_scores(X)`, so thresholding, evaluation, explanation, and serving code are model-agnostic.

| Family | Implementation | Labels used |
|---|---|---|
| Rule baselines | `isFlaggedFraud`; transfers above 200,000 | No |
| Linear | L2-regularised logistic regression | Yes |
| Gradient boosting | XGBoost (Chen and Guestrin, 2016), LightGBM (Ke et al., 2017), CatBoost (Prokhorenkova et al., 2018) | Yes |
| Outlier detection | Isolation Forest (Liu et al., 2008), Local Outlier Factor (Breunig et al., 2000) | Legitimate rows only |
| Reconstruction | Autoencoder and variational autoencoder (Kingma and Welling, 2014) in PyTorch | Legitimate rows only |
| Neural classifiers | MLP with focal loss (Lin et al., 2017); GRU over account histories (Cho et al., 2014) | Yes |
| Hybrid | XGBoost on the features plus a cross-fitted autoencoder reconstruction error | Yes |

### Hyperparameter optimisation

Optuna (Akiba et al., 2019) with the TPE sampler searches each booster's space on the training and validation periods only. The tuning period is divided into $K + 1$ consecutive blocks, fold $k$ trains on blocks $1, \dots, k$ and is scored on block $k + 1$, and the objective is the mean fold average precision. A median pruner stops weak trials early, and studies persist in SQLite. A nested procedure runs an independent search inside each outer fold to estimate the optimism of the selected configuration.

### Thresholds and evaluation

PR-AUC (average precision) is the primary metric, reported with the prevalence $\pi$, its value for a random scorer. ROC-AUC is also reported but is uninformative at this prevalence (Saito and Rehmsmeier, 2015). The threshold $t^\ast$ is chosen on validation by one of four rules (`evaluation.threshold_strategy`):

- `cost`: the minimiser of $C(t)$;
- `target_recall`: the highest threshold that meets a target recall;
- `amount_cost`: the minimiser of a cost in which a missed fraud costs its amount and each alert a fixed review cost;
- `conformal_recall`: a split-conformal order statistic of the validation fraud scores, whose expected test recall is at least the target under exchangeability (Vovk et al., 2005; Angelopoulos and Bates, 2023).

The test fold is scored once at $t^\ast$. The tables below list the questions the evaluation addresses, with the method and the output of each. Definitions, formulas, and assumptions are in section 9 of [docs/methodology.md](docs/methodology.md). Intervals come from a block bootstrap that resamples whole steps, with paired replicates for comparisons between models or policies. Two analyses differ: the audit interval is design-based, and the review-queue ranges describe random review times with the alerts held fixed. `fraud-detection report` collects the results of a run in one document.

**Detection at the threshold.** Written by `fraud-detection train`; names in the last column are keys of `metrics.json` or files next to it.

| Question | Method | Output |
|---|---|---|
| How well are frauds ranked and flagged? | PR-AUC, recall at fixed precision, precision at fixed recall, and cost relative to the cheaper trivial policy | `test`, `test_intervals.csv` |
| How much does the choice of the threshold add to the uncertainty? | Threshold choice repeated on resampled validation steps | `threshold_uncertainty.csv` |
| Where does detection differ? | Metrics per transaction type, amount band, account history, and presence of the accounts in training | `test_segments.csv` |
| Does it hold for accounts not seen in training? | Recall on new against seen destinations, with the interval of the difference | `new_accounts` |
| How many thefts are caught? | Detection per fraud event (a transfer and its cash-out) and share of the stolen amount in detected events | `event_level` |
| Which receiving accounts are mules? | Accounts ranked by the maximum, mean, or noisy-or of their transaction scores, or by suspicion propagated downstream along transfers in time order; account-level PR-AUC and R-precision | `account_ranking` |
| How good is the threshold under other costs and fraud rates? | Cost curves (Drummond and Holte, 2006) | `cost_curve`, `figures/` |
| Are the scores calibrated? | Brier score, expected calibration error, and reliability diagram | `test`, `figures/` |

**Operation without full labels and with limited review capacity.** Also written by `fraud-detection train`. The review analyses require `evaluation.review_capacity`, a budget of $B$ alerts per hourly step.

| Question | Method | Output |
|---|---|---|
| What is the fraud rate of an unlabelled period? | EM prior-shift estimate on calibrated scores (Saerens et al., 2002) | `prior_shift` |
| Should the threshold follow that rate? | Cost-optimal Bayes rule at the estimated rate against the fixed $t^\ast$ | `threshold_adaptation.csv` |
| What recall can be claimed from reviewed alerts? | Stratified random audit of unflagged rows (Horvitz and Thompson, 1952), and the audit size for a target interval width (Cochran, 1977) | `audit` |
| What is lost if only $k \le B$ alerts per step are worked? | Threshold rule capped at the $k$ highest scores of each step, $k$ chosen on validation | `capacity` |
| How long do alerts wait if none is dropped? | Simulated review queue: backlog, delay, and fraud amount waiting | `capacity.queue` |
| Which alerts should be worked first? | Queue ordered by arrival, by score, or by expected loss, the order that minimises the expected exposure when reviews take equal time (Smith, 1956) | `capacity.review_orders` |
| What does a limit on the waiting time cost? | Expected-loss order in which alerts older than $g$ steps go first, with exposure and maximum delay per $g$ | `capacity.waiting_bounds` |
| Should the threshold account for the queue it creates? | Threshold minimising misclassification cost plus a cost per amount-step of delay, against the cost-optimal threshold on the test fold | `capacity.queue_thresholds` |
| How far does that threshold rest on the assumed delay cost and budget? | The same choice over a grid of both | `capacity.queue_sensitivity` |
| Should threshold, order, and maximum wait be chosen together? | Exact minimum of the cost with delay over all three on validation, against $t^\ast$ worked first in, first out, with a block bootstrap interval of the test difference | `capacity.joint_policy` |
| Do shifts, review times, and team size matter? | Queue under an hour-of-day budget, unequal review times, and several reviewers (Harchol-Balter, 2013) | `capacity.profiles`, `capacity.review_times`, `capacity.team_sizes` |

**Stability, comparison, and training choices.** Each row is a command that refits the model or compares finished runs.

| Question | Method | Command |
|---|---|---|
| Which model family is best? | Same folds for every family, with paired intervals of the PR-AUC difference from the selected model | `evaluate` |
| Is a new run better than the one in use? | Exact McNemar test on the alert decisions (McNemar, 1947; Dietterich, 1998) and paired interval of the PR-AUC difference | `compare-runs` |
| Are the results stable over time? | Rolling-origin backtest | `backtest` |
| How often should the model be refitted? | Static model against scheduled and drift-triggered refits, with the pooled cost difference and its interval | `retraining` |
| What does label delay cost? | Labels of the latest training steps withheld: rows dropped, kept as legitimate, or reweighted (Elkan and Noto, 2008) | `label-delay` |
| Should costs enter training or only the threshold? | Amount-proportional example weights (Zadrozny et al., 2003) against threshold-only costs (Elkan, 2001) | `cost-weighting` |
| What happens when only reviewed alerts are labelled? | Refits on reviewed rows, on unreviewed rows taken as legitimate, and on audit-weighted rows, against full labels (Lakkaraju et al., 2017) | `feedback-loop` |

**Evasion.** The fraudulent test rows are edited, the point-in-time features are rebuilt, and event recall is measured at the threshold chosen on unedited validation data.

| Question | Method | Command |
|---|---|---|
| Does a fixed edit hide thefts? | Amount splitting within a step or across steps, delayed cash-out, and their combination | `evasion --strategy amount-splitting`, `spread-splitting`, `delayed-cash-out`, `spread-and-delay` |
| Does laundering through other accounts hide them? | Chains of intermediate accounts, one receiving account for several thefts, and networks that combine both, with one or several parallel chains in equal or Dirichlet-distributed parts | `evasion --strategy mule-chain`, `shared-mule`, `mule-network` |
| What can a fraudster who probes the detector hide? | Cheapest evading edit per event within a budget | `evasion --strategy best-response` |
| Which features carry the detection? | Same test with a feature group disabled or a different aggregation window | `evasion --ablate`, `evasion --window-steps` |
| Does training on edited copies help? | Copies of training frauds, fixed or drawn edits, with optional $1/k$ weights, tested on a grid of edits | `evasion-augmentation` |
| Does training on laundered copies help? | Copies of training thefts routed through mule networks, tested on a grid of networks | `routing-augmentation` |
| Does it help against a network that picks its routing? | Routing of each group of thefts that exposes the fewest of them, cheapest first, against the model with and without copies | `routing-augmentation --best-response` |
| Does the gain survive an adversary who adapts? | Best response and refit in alternation (Dalvi et al., 2004) | `iterated-response` |

### Explanations

TreeSHAP values (Lundberg and Lee, 2017) give global importance, dependence and interaction plots, and local waterfall plots. Permutation importance on PR-AUC is compared with the SHAP ranking, and ranking stability is measured across seeds and time folds. Each alert carries up to $k$ reason codes: SHAP values are summed over feature groups and the groups with the largest positive contribution are rendered as fixed codes with a short description.

### Serving and monitoring

`fraud-detection train` writes a self-contained artifact: the model, an ordered feature schema versioned by content digest, and a manifest with the threshold and provenance. A FastAPI service and an offline `score` command rebuild features from raw transactions with the training code and reject inputs that do not match the schema. Drift between periods is measured per feature and for the score with the population stability index and the two-sample Kolmogorov-Smirnov statistic. The same command runs a two-sided Page-Hinkley test (Page, 1954; Hinkley, 1971) on the per-step alert rate and mean score, standardised by the reference steps, and reports the step of the first alarm in the monitored period. The number of PSI bins and the Page-Hinkley allowance and threshold are set in the `monitoring` section of `configs/default.yaml`, which the drift command, the validation-to-test drift of `train`, and the drift-triggered retraining policy all read. The data flow is shown in [docs/architecture.md](docs/architecture.md).

## 5. Results

Results to be filled from a full PaySim run. Each number will be reported with the configuration, the package version, and the SHA-256 of the data file, all of which `fraud-detection train` writes to `metrics.json`.

| Model | Validation PR-AUC | Test PR-AUC | Test recall at $t^\ast$ | Test precision at $t^\ast$ | Normalised cost |
|---|---|---|---|---|---|
| `isFlaggedFraud` rule | to be filled | to be filled | to be filled | to be filled | to be filled |
| Logistic regression | to be filled | to be filled | to be filled | to be filled | to be filled |
| XGBoost, default settings | to be filled | to be filled | to be filled | to be filled | to be filled |
| XGBoost, tuned | to be filled | to be filled | to be filled | to be filled | to be filled |
| XGBoost, tuned, no balance features | to be filled | to be filled | to be filled | to be filled | to be filled |
| Isolation Forest | to be filled | to be filled | to be filled | to be filled | to be filled |
| Autoencoder | to be filled | to be filled | to be filled | to be filled | to be filled |
| Hybrid autoencoder and XGBoost | to be filled | to be filled | to be filled | to be filled | to be filled |

The table is produced by

```bash
make data            # download and pin the PaySim file
make tune            # Optuna search, writes artifacts/tuning/best_params.yaml
make train-tuned     # refit with the tuned parameters
make evaluate        # all model families on the same folds
```

Runs with `SYNTHETIC_ROWS=n` use generated data, are marked `synthetic_data: true` in their outputs, and do not estimate performance on PaySim.

## 6. Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/sahandyousefi/Anomaly-Detection-Hyperparameter-Tuning.git
cd Anomaly-Detection-Hyperparameter-Tuning
pip install -e ".[dev]"
```

The core install covers data handling, features, XGBoost, evaluation, and SHAP. Heavier components are optional extras:

| Extra | Contents | Needed for |
|---|---|---|
| `gbm` | LightGBM, CatBoost | Alternative boosters |
| `tune` | Optuna | `tune`, nested evaluation |
| `dl` | PyTorch | Autoencoders, MLP, GRU, hybrid model |
| `track` | MLflow | Experiment tracking |
| `serve` | FastAPI, Pydantic, Uvicorn | HTTP scoring service |

`make install-all` installs every extra.

## 7. Usage

All commands read `configs/default.yaml` unless `--config` is given. Add `--synthetic-rows 50000` to any training, tuning, evaluation, or backtest command to run on generated data.

```bash
fraud-detection data pin                     # record the SHA-256 of the raw file
fraud-detection train --output artifacts/model
fraud-detection tune --output artifacts/tuning --n-trials 50
fraud-detection train --params artifacts/tuning/best_params.yaml --output artifacts/model_tuned
fraud-detection evaluate --output artifacts/evaluation
fraud-detection backtest --windows 4 --test-steps 48 --output artifacts/backtest
fraud-detection label-delay --delays 0 24 48 96 --treatment drop --output artifacts/label_delay
fraud-detection retraining --cadences 0 24 72 -1 --horizon-steps 144 --output artifacts/retraining
fraud-detection cost-weighting --clip-quantile 0.99 --output artifacts/cost_weighting
fraud-detection feedback-loop --labelling-share 0.4 --output artifacts/feedback_loop
fraud-detection evasion --strategy amount-splitting --parts 1 2 4 8 --output artifacts/evasion
fraud-detection evasion --strategy delayed-cash-out --delays 0 1 6 24 --output artifacts/evasion
fraud-detection evasion --strategy spread-splitting --parts 2 4 8 --steps 1 2 4 --output artifacts/evasion
fraud-detection evasion --strategy spread-splitting --window-steps 0 6 24 --output artifacts/evasion
fraud-detection evasion --strategy spread-splitting --ablate balance network window --window-steps 6 \
    --output artifacts/evasion
fraud-detection evasion --strategy spread-and-delay --parts 4 8 --steps 1 4 --delays 0 1 6 \
    --output artifacts/evasion
fraud-detection evasion --strategy best-response --parts 2 4 8 --steps 1 2 4 --delays 0 1 6 \
    --output artifacts/evasion
fraud-detection evasion --strategy mule-chain --hops 0 1 2 4 --steps 1 3 --output artifacts/evasion
fraud-detection evasion --strategy shared-mule --thefts 1 2 4 8 --output artifacts/evasion
fraud-detection evasion --strategy mule-network --thefts 1 4 --hops 0 2 --steps 1 3 --chains 1 2 \
    --output artifacts/evasion
fraud-detection evasion --strategy mule-network --thefts 4 --hops 1 --chains 2 4 \
    --concentration 0.5 2 inf --output artifacts/evasion
fraud-detection routing-augmentation --thefts 4 --hops 2 --steps 3 --output artifacts/evasion
fraud-detection routing-augmentation --thefts 4 --hops 2 --steps 3 --grid-thefts 4 \
    --grid-hops 0 1 2 --grid-steps 1 3 --best-response --output artifacts/evasion
fraud-detection iterated-response --parts 2 4 8 --steps 1 4 --delays 0 1 6 --rounds 3 \
    --weighted-copies --output artifacts/evasion
fraud-detection evasion-augmentation --parts 4 --steps 2 --output artifacts/evasion
fraud-detection evasion-augmentation --parts 4 --steps 2 --delay 6 --random-parts 2 4 8 \
    --random-delays 0 1 6 --output artifacts/evasion
fraud-detection evasion-augmentation --parts 4 --steps 2 --random-parts 2 4 8 \
    --random-steps 1 2 4 --grid-parts 1 2 4 8 --grid-steps 1 2 4 --grid-delays 0 6 \
    --output artifacts/evasion
fraud-detection compare-runs --champion artifacts/model --challenger artifacts/model_tuned
fraud-detection report --run artifacts/model --backtest artifacts/backtest \
    --label-delay artifacts/label_delay \
    --retraining artifacts/retraining --evasion artifacts/evasion  # writes artifacts/model/report.md
fraud-detection score --artifact artifacts/model/artifact \
    --input data/raw/PS_20174392719_1491204439457_log.csv --start-step 650
fraud-detection drift --help
```

`make help` lists the equivalent Makefile targets. `make smoke` runs tuning, tuned training, and evaluation end to end on synthetic data.

### Scoring service

```bash
make train SYNTHETIC_ROWS=50000    # or make train on the real file
make serve                         # http://127.0.0.1:8000, docs at /docs
```

```bash
curl -s http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{
  "transactions": [{"transaction_id": "t1", "step": 400, "type": "TRANSFER",
    "amount": 181000.0, "nameOrig": "C1305486145", "nameDest": "C553264065",
    "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0, "newbalanceDest": 0.0}],
  "history": []
}'
```

The response holds the score, the alert decision at the stored threshold, and reason codes for flagged transactions. `GET /health` reports the loaded artifact and `GET /schema` its feature schema. Point-in-time features need the earlier transactions of the accounts involved. An artifact trained with `fraud-detection train --account-state` carries the account state after the training log; the service then builds these features from the state, absorbs each scored request into it, and rejects a request whose step is earlier than the latest absorbed step (status 409). Without a stored state, or when a request supplies it, the earlier transactions are passed in `history`, which leaves any stored state unchanged. `make docker-up` runs the same service in a container with the artifact mounted read-only.

### Experiment tracking

```bash
pip install -e ".[track]"
fraud-detection train --track --run-name baseline
```

Parameters, metrics, tags with the data digest and package version, the run outputs, and optionally an MLflow pyfunc model are logged to the tracking URI in `configs/default.yaml` or `MLFLOW_TRACKING_URI`.

### Notebooks

| Notebook | Content |
|---|---|
| `00_original_exploration.ipynb` | Original analysis, kept unchanged as a record |
| `01_exploratory_analysis.ipynb` | Class balance, fraud by type and time, amounts, account recurrence, balance fields |
| `02_modeling_walkthrough.ipynb` | Split, training, threshold selection, evaluation, and explanations through the package API |

Notebooks 01 and 02 run on the PaySim file when it is present and on synthetic data otherwise; the test suite executes both on synthetic data.

## 8. Project structure

```
|-- configs/default.yaml        run configuration
|-- data/README.md              download, pinning, and directory conventions
|-- docs/
|   |-- architecture.md         data flow and module responsibilities
|   |-- methodology.md          problem statement, notation, evaluation protocol
|   |-- model_card.md           intended use, metrics, limitations
|-- notebooks/                  exploratory and walkthrough notebooks
|-- src/fraud_detection/
|   |-- cli.py                  fraud-detection console script
|   |-- train.py, tune.py, evaluate.py, report.py
|   |-- backtest.py, label_delay.py, retraining.py, cost_weighting.py, compare_runs.py,
|   |   feedback_loop.py, evasion.py, evasion_augmentation.py, routing_augmentation.py,
|   |   iterated_response.py
|   |-- data/                   loading, split, resampling, cost weights, synthetic data,
|   |                           pinning
|   |-- features/               row-level, point-in-time, network, window, and history features
|   |-- models/                 common interface and model families
|   |-- tuning/                 Optuna search, nested evaluation, study plots
|   |-- evaluation/             metrics, costs, thresholds, calibration, comparison
|   |-- explain/                SHAP, reason codes, importance comparison, stability
|   |-- tracking/               MLflow logging and pyfunc wrapper
|   |-- serving/                artifact, FastAPI service, batch scoring
|   |-- monitoring/             PSI and KS drift, Page-Hinkley change detection
|-- tests/                      unit, leakage, integration, and notebook tests
|-- Dockerfile, docker-compose.yml, Makefile, pyproject.toml
```

## 9. Testing and continuous integration

```bash
make check      # ruff lint, format check, and pytest
```

The tests use the synthetic generator and hand-built fixtures, never the real file. They include leakage tests (aggregates must not depend on later rows; test rows must never enter training), property-based tests with Hypothesis that change, drop, or reorder the rows after a cutoff step and require the features of earlier rows to stay identical, feature correctness on fixtures with known answers, threshold and cost arithmetic, artifact round trips, API contract tests, and execution of the notebooks. Tests that need an optional dependency are skipped when it is not installed. GitHub Actions runs lint on Python 3.12, and the tests and `make smoke` on Python 3.10 and 3.12.

## 10. Limitations

- PaySim is a simulation with a single scripted fraud pattern. Performance on it is an optimistic reference for real, adaptive fraud.
- The balance residuals partly encode how the simulator records balances. Results should be read together with the ablation that removes them.
- The test period covers a few days and a limited number of frauds. Test metrics should be read with the block bootstrap intervals of `fraud_detection.evaluation.uncertainty`, which resample whole steps.
- Labels are assumed known for the whole training period; real fraud labels arrive with delay.
- Test metrics include accounts that also appear in training. The training run reports the metrics separately for destinations absent from the training fold, with an interval of the recall difference, but the headline metrics cover all test rows.
- Evasion is simulated by editing fraudulent rows with five fixed strategies and two combinations of them (spread splitting with a delayed cash-out, and shared accounts with mule chains); PaySim fraud itself does not adapt to the detector. The simulated networks use chains of equal length, with equal parts or parts drawn from a symmetric Dirichlet distribution of assumed concentration, and training with routed copies is tested on networks from the same scheme. The best response over routings picks one routing per group from a finite grid and assumes that groups do not affect each other's detection. The iterated best response lets the adversary respond to refitted models through a cross-fitted probe, without a guarantee of convergence, and its budget does not include routing. The propagated account score uses an assumed decay and only the transfers of the evaluated fold.
- The default cost of a missed fraud does not depend on the amount. The amount-weighted alternative assumes that missed funds are not recovered and uses an assumed review cost.
- The review-capacity policy treats each hourly step as a separate review period. The first-in, first-out queue carries alerts over, and the hour-of-day profile moves capacity between hours under a fixed daily budget, assuming, for the alert-matched profile, a daily alert cycle that carries over from validation to test. Unequal review times follow an assumed distribution. Review orders and parallel reviewers are simulated separately, with identical reviewers, and the expected-loss order assumes calibrated scores. The threshold chosen together with its queue, and the joint choice of threshold, order, and maximum wait, depend on an assumed cost of delay; the sensitivity grid covers the threshold but not the joint policy.
- The planned audit size uses a first-order approximation and the stratum fraud rates of one pilot audit.
- Point-in-time features require each account's earlier transactions at scoring time.

## 11. Documentation

- [docs/methodology.md](docs/methodology.md): formal problem statement, feature definitions, tuning and evaluation protocol, assumptions.
- [docs/architecture.md](docs/architecture.md): pipeline diagram, stage-to-module mapping, design decisions.
- [docs/model_card.md](docs/model_card.md): model card following Mitchell et al. (2019).
- [data/README.md](data/README.md): dataset source, download, and content-hash pinning.
- [ROADMAP.md](ROADMAP.md): planned and completed work.

## References

Angelopoulos, A. N., and Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4), 494-591.

Akiba, T., Sano, S., Yanase, T., Ohta, T., and Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2623-2631.

Breunig, M. M., Kriegel, H.-P., Ng, R. T., and Sander, J. (2000). LOF: Identifying density-based local outliers. *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data*, 93-104.

Chawla, N. V., Bowyer, K. W., Hall, L. O., and Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321-357.

Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.

Cho, K., van Merrienboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., and Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *Proceedings of EMNLP 2014*, 1724-1734.

Cochran, W. G. (1977). *Sampling Techniques* (3rd ed.). Wiley.

Dalvi, N., Domingos, P., Mausam, Sanghai, S., and Verma, D. (2004). Adversarial classification. *Proceedings of the 10th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 99-108.

Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7), 1895-1923.

Drummond, C., and Holte, R. C. (2006). Cost curves: An improved method for visualizing classifier performance. *Machine Learning*, 65(1), 95-130.

Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence*, 973-978.

Elkan, C., and Noto, K. (2008). Learning classifiers from only positive and unlabeled data. *Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 213-220.

Harchol-Balter, M. (2013). *Performance Modeling and Design of Computer Systems: Queueing Theory in Action*. Cambridge University Press.

Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests. *Biometrika*, 58(3), 509-523.

Horvitz, D. G., and Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, 47(260), 663-685.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.

Kingma, D. P., and Welling, M. (2014). Auto-encoding variational Bayes. *International Conference on Learning Representations*.

Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., and Mullainathan, S. (2017). The selective labels problem: Evaluating algorithmic predictions in the presence of unobservables. *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 275-284.

Lin, T.-Y., Goyal, P., Girshick, R., He, K., and Dollar, P. (2017). Focal loss for dense object detection. *Proceedings of the IEEE International Conference on Computer Vision*, 2980-2988.

Liu, F. T., Ting, K. M., and Zhou, Z.-H. (2008). Isolation forest. *Proceedings of the 8th IEEE International Conference on Data Mining*, 413-422.

Lopez-Rojas, E. A., Elmir, A., and Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud detection. *Proceedings of the 28th European Modeling and Simulation Symposium*, 249-255.

Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153-157.

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., and Gebru, T. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 220-229.

Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100-115.

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., and Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *Advances in Neural Information Processing Systems 31*.

Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21-41.

Saito, T., and Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.

Smith, W. E. (1956). Various optimizers for single-stage production. *Naval Research Logistics Quarterly*, 3(1-2), 59-66.

Vovk, V., Gammerman, A., and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.

Zadrozny, B., Langford, J., and Abe, N. (2003). Cost-sensitive learning by cost-proportionate example weighting. *Proceedings of the 3rd IEEE International Conference on Data Mining*, 435-442.

## License

MIT. See [LICENSE](LICENSE).

## Author

Sahand Yousefi
[GitHub](https://github.com/sahandyousefi) | [LinkedIn](https://www.linkedin.com/in/sahand-yousefi/)

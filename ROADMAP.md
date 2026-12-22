# Roadmap

This file tracks the planned refactor of the project from a single exploratory notebook into a tested, reproducible fraud detection codebase. Items are completed in order. Each item is scoped to one focused commit.

## Target layout

```
Anomaly-Detection-Hyperparameter-Tuning/
|-- .github/workflows/ci.yml
|-- configs/
|   |-- default.yaml
|-- data/
|   |-- README.md                  # download instructions; raw data is not tracked
|-- docs/
|   |-- architecture.md
|   |-- methodology.md
|   |-- model_card.md
|   |-- figures/
|-- notebooks/
|   |-- 00_original_exploration.ipynb
|   |-- 01_exploratory_analysis.ipynb
|   |-- 02_modeling_walkthrough.ipynb
|-- reports/
|   |-- figures/
|-- src/fraud_detection/
|   |-- __init__.py
|   |-- config.py
|   |-- cli.py                     # fraud-detection console script
|   |-- reproducibility.py         # global seeding, environment capture
|   |-- train.py                   # config-driven training and evaluation run
|   |-- tune.py                    # config-driven hyperparameter search
|   |-- evaluate.py                # config-driven model comparison
|   |-- backtest.py                # config-driven rolling-origin backtest
|   |-- label_delay.py             # config-driven label-delay experiment
|   |-- retraining.py              # config-driven retraining-cadence simulation
|   |-- cost_weighting.py          # config-driven cost-weighted training experiment
|   |-- compare_runs.py            # champion-challenger comparison of two runs
|   |-- feedback_loop.py           # config-driven selective-labels experiment
|   |-- evasion.py                 # config-driven evasion stress tests
|   |-- evasion_augmentation.py    # training with evasion copies against the reference
|   |-- routing_augmentation.py    # training with copies routed through mule networks
|   |-- iterated_response.py       # config-driven iterated best response
|   |-- report.py                  # Markdown report of a training run
|   |-- data/                      # load.py, split.py, resample.py, synthetic.py,
|   |                              # versioning.py, cost_weights.py
|   |-- features/                  # build.py, network.py, sequence.py, state.py,
|   |                              # window.py, pass_through.py
|   |-- models/                    # base.py, baselines.py, gbm.py, unsupervised.py,
|   |                              # autoencoder.py, neural.py, feedforward.py,
|   |                              # sequence.py, hybrid.py
|   |-- tuning/                    # optuna_search.py, study_plots.py, nested_cv.py
|   |-- evaluation/                # metrics.py, thresholds.py, calibration.py,
|   |                              # resampling_comparison.py, model_comparison.py,
|   |                              # uncertainty.py, segments.py, backtest.py,
|   |                              # label_delay.py, capacity.py, prior_shift.py,
|   |                              # cost_sensitive.py, champion_challenger.py,
|   |                              # threshold_adaptation.py, retraining.py,
|   |                              # review_queue.py, cost_curves.py,
|   |                              # audit_sampling.py, selective_labels.py,
|   |                              # events.py, evasion.py, augmentation.py,
|   |                              # account_ranking.py, capacity_profile.py,
|   |                              # iterated_response.py, new_accounts.py,
|   |                              # review_times.py, review_order.py, review_team.py,
|   |                              # threshold_uncertainty.py, bounded_waiting.py,
|   |                              # queue_threshold.py, queue_sensitivity.py,
|   |                              # joint_policy.py, joint_policy_choice.py
|   |-- explain/                   # shap_analysis.py, local_explanations.py,
|   |                              # reason_codes.py, importance_comparison.py,
|   |                              # stability.py
|   |-- monitoring/                # drift.py, change_detection.py
|   |-- tracking/                  # mlflow_run.py, pyfunc_model.py
|   |-- serving/                   # artifact.py, api.py, schemas.py, batch.py
|-- tests/
|-- .dockerignore
|-- Dockerfile
|-- docker-compose.yml
|-- Makefile
|-- pyproject.toml
|-- CONTRIBUTING.md
|-- LICENSE
|-- README.md
|-- ROADMAP.md
```

## Known issues in the original notebook

These issues drive Phase 1 and must be fixed before any new results are reported.

- Engineered features are created after undersampling, and the split uses `X_resampled`, so none of the engineered features reach the model.
- `is_transfer` and `is_cashout` are computed after label encoding of `type`, so both are always 0.
- Per-account aggregates (`orig_avg_amount`, `orig_tx_std`, `dest_tx_count`, and others) are computed on the full dataset before the split, which leaks test information into training.
- The split is random rather than time-based, although `step` is a time index.
- Metrics are reported on an undersampled test set, which overstates precision relative to the real class ratio.
- The 0.15 threshold is fixed by hand, and no actual hyperparameter search is performed.
- The README states that engineered features improved performance. That claim must be corrected once Phase 1 is complete.

## Phase 0: Project foundation


## Phase 1: Correct data pipeline


## Phase 2: Modeling and evaluation


## Phase 3: Hyperparameter optimization


## Phase 4: Unsupervised and deep learning anomaly detection


## Phase 5: Explainability


## Phase 6: Experiment tracking and reproducibility


## Phase 7: Serving and monitoring


## Phase 8: Documentation


## Phase 9: Statistical evaluation and robustness

The test period of PaySim covers a few days and a limited number of frauds, so point estimates of test metrics are noisy, and the model card asks for segment-level and drift-aware analyses. This phase adds the inference and the experiments needed to interpret results from a full run.


## Phase 10: Operational decisioning and feature extensions

Phases 0 to 9 deliver a single scored threshold evaluated with uncertainty. A review team works under a fixed capacity, the label rate of a new period is unknown at scoring time, and the main PaySim fraud pattern (a transfer to an intermediate account followed by a cash-out) is visible only through the relations between accounts. This phase adds the decision policies, features, and comparisons that address these points.


## Phase 11: Serving fidelity and adaptive decisions

Two gaps remain between the offline protocol and operation. The scoring service rebuilds point-in-time features from a batch of raw transactions, so a single incoming transaction cannot be scored without its account history, and nothing tests that online and offline features agree. The decision threshold is fixed on validation, although the fraud rate and the score distribution of later periods move, and labels arrive late. This phase adds an incremental feature state, decision rules with stated guarantees or explicit adaptation, and monitoring that detects when the conditions of the threshold choice no longer hold.


## Phase 12: Operating policy under delay, drift, and limited capacity

Phase 11 measures each operational factor on its own: the change detector runs on two fixed files, the label-delay experiment refits once, the retraining simulation assumes labels are known at every refit, and the capacity policy treats each step as an independent review period. This phase combines them into one operating policy and documents the evidence behind it.


## Phase 13: Selective labels and evasion

All earlier experiments assume that every transaction eventually receives a label. In operation, labels come mostly from reviewed alerts, so frauds that the model misses are rarely observed, recall cannot be measured from reviewed cases alone, and a model retrained on reviewed cases learns from a sample selected by its predecessor. Fraudsters also adapt to the features that flag them. This phase adds design-based estimation from a random audit of unflagged traffic, a simulation of the selective-labels feedback loop, and stress tests against two simple evasion strategies.


## Phase 14: Event-level evaluation and evasion-robust features

The evasion stress tests count a fraud event as detected when any of its rows is flagged, while every other result in the project is computed per row. A review team works events, not rows: a transfer and its cash-out are one theft, and a second alert on the same event adds review cost without adding recovery. The stress tests also show which evasions the point-in-time features cannot see by construction, such as parts of a transfer spread over consecutive steps. This phase reports results per event, adds features and training procedures aimed at the evasions found, and moves from transaction scores to a ranking of receiving accounts.


## Phase 15: Generalisation of evasion defences and account-level uncertainty

Phase 14 trains on one evasion edit and tests on the same edit, which is the most favourable case, and leaves open whether a gain comes from the new pattern or from the extra positive weight of the copies. The stress tests apply one strategy at a time, although an adversary can combine them, and the account ranking is reported without a sampling interval. This phase separates the two effects of augmentation, measures how far it generalises to edits it was not trained on, combines strategies, and adds intervals at the account level.


## Phase 16: Best-response evasion and robustness reporting

Every stress test so far applies one edit to all fraud events and reports the share still detected, which describes a fraudster who uses a fixed strategy. A fraudster who can probe the detector chooses, for each theft, the cheapest edit that avoids an alert, so the relevant quantity is the share of events that no edit in a budget can hide. The augmentation grid is also limited to splitting and spreading, the balance-residual ablation recommended in the model card has to be run by hand, and the evasion tables are not part of the run report. This phase adds a per-event best response, extends augmentation to delayed cash-outs, generalises the feature ablation, and brings the robustness results into the report.


## Phase 17: Adaptive adversary, mule chains, and review operations

Several limitations stated in the methodology remain open. The best response is computed against a fixed model, and no experiment lets the adversary respond to the augmented model. Event pairing and the evasion edits assume that every theft passes through one receiving account, whereas real mule networks chain several accounts. The audit estimate is reported for a given sample size, with no rule for choosing that size, and review capacity is constant across the hours of the day. The test metrics also do not separate accounts the model saw in training from new ones, which matters because the same mule account can appear on both sides of a fold boundary.


## Phase 18: Mule networks over time, separation of seen accounts, and adversarial training controls

The limitations recorded after Phase 17 point to the next gaps. Mule chains are simulated within one step, whereas laundering through intermediate accounts usually takes several hours, during which the point-in-time features of later hops can see the earlier ones; and several thefts are often routed through one mule, which the account ranking and the window aggregates should exploit. The training-overlap segments show how much test recall comes from accounts seen in training, but no headline metric excludes them. The iterated best response accumulates unweighted copies, so a gain after round 0 cannot be attributed to adaptation rather than to extra positive weight, and its cost on legitimate traffic is not reported per round. Review times are assumed equal in the queue simulation.


## Phase 19: Decision uncertainty and review order

The intervals reported so far hold the decision threshold fixed, so they leave out the part of the test variation that comes from choosing the threshold on a short validation period with few frauds. The retraining simulation compares policies by pooled cost without any interval. On the review side, the queue is worked in order of arrival by a single server, although a team can order alerts by expected loss and has several reviewers. The stress tests on mule chains and shared mules are run separately, whereas laundering networks combine them. This phase addresses these points and restructures the evaluation section of the README, which has grown into one paragraph.


## Phase 20: Joint review policy and laundering networks

Phase 19 compares review orders, team sizes, and review times one at a time, and its priority orders leave low-priority alerts waiting without a bound. The threshold is still chosen without regard to the queue it creates. The mule-network stress test uses one chain per group of thefts, shows that fan-in is invisible at the account that cashes out, and is run against models that never saw a routed theft in training. This phase combines the review decisions into one policy chosen on validation, and extends features and training to laundering networks.



## Phase 21: Joint policy choice and account-level tracing of networks

Phase 20 prices the delay of the review queue at one assumed cost and chooses the threshold for a given review order, so the order, the maximum wait, and the threshold are still not chosen together, and the result has no interval. On the network side, the routing of the stress tests is fixed in advance, the parts of a split theft are equal, and the second-order features reach one intermediate account back. The ranking of receiving accounts uses the scores of received rows only, so it cannot follow funds along a chain. This phase chooses the review policy as a whole, measures its sensitivity and sampling variation, and adds features, an adversary, and a ranking that follow the flow of funds.



## Phase 22: Assumed settings of the account and review policies, and adaptive networks

The limitations recorded after Phase 21 leave several assumed settings without a measured effect. The propagated account score fixes the decay $\gamma$ and the hops within a step, and starts every account at zero suspicion at the beginning of the evaluated fold, so an account funded by a flagged transfer just before the test period is not traced. The sensitivity grid covers the queue-aware threshold but not the joint review policy, whose interval also leaves out the variation of its choice on validation. On the adversary side, the routing best response moves once against each model, and the networks use chains of equal length. This phase measures these settings, carries suspicion across the fold boundary, and lets the network organiser and the detector respond to each other.

- [ ] Iterated best response over routings: alternate the best routing of the training groups against the current model and a refit with copies routed as chosen, for $R$ rounds, with the probe cross-fitted as in the iterated best response, and report the test group and event recall under the best routing per round
- [ ] `docs/methodology.md`, model card, and README sections on the Phase 22 additions, with their assumptions

## Requires the PaySim file

These items need the real dataset, which is not available in CI. They are run locally and are not part of the ordered phases.

- [ ] Fill the results tables of `README.md` and `docs/model_card.md` from a full PaySim run, with the configuration, package version, and data digest of each number

## Completed

Completed items are moved here with the date.

- [x] 2026-11-19: Add `.gitignore`, `LICENSE` (MIT), and `pyproject.toml` with package metadata and pinned dependency ranges
- [x] 2026-11-19: Move the original notebook to `notebooks/00_original_exploration.ipynb` and add `data/README.md` with dataset download instructions
- [x] 2026-11-19: Create `src/fraud_detection/` package layout with `__init__.py`
- [x] 2026-11-19: Add `configs/default.yaml` holding paths, seeds, split settings, and model parameters
- [x] 2026-11-19: Add a config loader (`config.py`) with typed dataclasses
- [x] 2026-11-19: Add a synthetic PaySim-like data generator (`data/synthetic.py`) for tests and CI, since the real dataset is not stored in the repo
- [x] 2026-11-20: Add `ruff` and `pre-commit` configuration
- [x] 2026-11-20: Add GitHub Actions workflow running lint and tests on push
- [x] 2026-11-20: `data/load.py`: schema-validated CSV loader with memory-efficient dtypes
- [x] 2026-11-20: `data/split.py`: time-based train, validation, and test split on `step`
- [x] 2026-11-20: `features/build.py`: transaction-level features (type flags from raw strings, hour of day, merchant flag, amount bins)
- [x] 2026-11-20: `features/build.py`: point-in-time account aggregates computed only from prior transactions, no lookahead
- [x] 2026-11-21: Balance-based features (`errorBalanceOrig`, `errorBalanceDest`) with an ablation flag
- [x] 2026-11-21: Apply resampling to the training fold only, after feature construction
- [x] 2026-11-21: Unit tests for leakage: aggregates must not use future rows, and test rows must never appear in training
- [x] 2026-11-21: Unit tests for feature correctness on hand-built fixtures
- [x] 2026-11-21: `evaluation/metrics.py`: PR-AUC, ROC-AUC, recall at fixed precision, precision at fixed recall
- [x] 2026-11-21: Cost-based evaluation with configurable false-negative and false-positive costs
- [x] 2026-11-22: Threshold selection on the validation set only, by cost minimization or a target recall
- [x] 2026-11-22: Baseline models: logistic regression and a rule-based baseline reproducing `isFlaggedFraud`
- [x] 2026-11-22: XGBoost training module with early stopping on the validation fold
- [x] 2026-11-22: Common model interface (`models/base.py`) with a LightGBM alternative
- [x] 2026-11-22: CatBoost alternative behind the common model interface
- [x] 2026-11-23: Class weighting (`scale_pos_weight`) compared against undersampling and SMOTE
- [x] 2026-11-23: Probability calibration (isotonic and Platt) with reliability plots and Brier score
- [x] 2026-11-23: `train.py` CLI entry point driven by config
- [x] 2026-11-23: Optuna study for XGBoost with time-series cross-validation and PR-AUC objective
- [x] 2026-11-23: Pruning with median pruner and persistent study storage (SQLite)
- [x] 2026-11-23: Search spaces for LightGBM and CatBoost
- [x] 2026-11-24: Optimization history, parameter importance, and slice plots saved to `reports/figures/`
- [x] 2026-11-24: Nested evaluation so the final test fold is never seen during tuning
- [x] 2026-11-24: Isolation Forest and Local Outlier Factor baselines trained on legitimate transactions only
- [x] 2026-11-24: PyTorch tabular autoencoder with reconstruction-error scoring
- [x] 2026-11-24: Variational autoencoder variant
- [x] 2026-11-25: Point-in-time account transaction histories as lag columns (`features/sequence.py`), the input of the sequence model
- [x] 2026-11-25: Sequence model (GRU) over each account's transaction history, consuming the history columns
- [x] 2026-11-25: Feed-forward network with focal loss for supervised comparison
- [x] 2026-11-25: Hybrid model: autoencoder reconstruction error as a feature for gradient boosting
- [x] 2026-11-25: Unified comparison table across supervised, unsupervised, and hybrid approaches
- [x] 2026-11-26: `explain/shap_analysis.py`: global SHAP summary, dependence plots, and interaction values
- [x] 2026-11-26: Local explanations for individual flagged transactions (waterfall plots)
- [x] 2026-11-26: Reason-code generator mapping top SHAP contributions to human-readable alert reasons
- [x] 2026-11-26: Permutation importance compared against SHAP rankings
- [x] 2026-11-26: Explanation stability check across seeds and folds
- [x] 2026-11-27: MLflow tracking for parameters, metrics, artifacts, and models
- [x] 2026-11-27: Deterministic seeding across NumPy, scikit-learn, XGBoost, and PyTorch
- [x] 2026-11-27: `tune` command: Optuna search on the training and validation periods, writing `best_params.yaml` for `train --params`
- [x] 2026-11-27: `evaluate` command: unified model comparison table on the configured folds
- [x] 2026-11-27: `Makefile` targets for data, train, tune, evaluate, and test
- [x] 2026-11-27: DVC or a documented data-versioning approach for the PaySim file
- [x] 2026-11-28: Model artifact packaging with a versioned feature schema
- [x] 2026-11-28: Pydantic request and response models with input validation
- [x] 2026-11-28: FastAPI scoring service returning score, decision, and reason codes
- [x] 2026-11-28: API tests with the FastAPI test client
- [x] 2026-11-28: Dockerfile and `docker-compose.yml`
- [x] 2026-11-28: Data drift and score drift monitoring (PSI and KS) with a report script
- [x] 2026-11-29: Batch scoring script for offline evaluation
- [x] 2026-11-29: `docs/methodology.md`: formal problem statement, notation, evaluation protocol, and references to the PaySim, XGBoost, SHAP, Optuna, Isolation Forest, and focal loss papers
- [x] 2026-11-29: Rewrite the notebook as a clean walkthrough that imports from the package, part 1: `notebooks/01_exploratory_analysis.ipynb` (class balance, fraud by type and time, amounts, account recurrence, balance fields, fold sizes), executed in the test suite on synthetic data
- [x] 2026-11-29: Rewrite the notebook as a clean walkthrough that imports from the package, part 2: `notebooks/02_modeling_walkthrough.ipynb` (split, training, threshold selection, evaluation, and explanations through the package API)
- [x] 2026-11-29: Model card covering intended use, data, metrics, limitations, and fairness notes
- [x] 2026-11-30: Architecture diagram for the pipeline
- [x] 2026-11-30: Rewrite README with corrected methodology; real-data results are placeholders until a full PaySim run (tracked under Requires the PaySim file)
- [x] 2026-11-30: `CONTRIBUTING.md` and docstrings for the public API
- [x] 2026-11-30: `evaluation/uncertainty.py`: block bootstrap confidence intervals for test PR-AUC, recall, precision, and normalised cost, resampling whole steps to respect within-hour dependence
- [x] 2026-11-30: Paired block bootstrap for the PR-AUC difference between two models scored on the same test fold, added to the model comparison output
- [x] 2026-12-01: `evaluation/segments.py`: test metrics by transaction type, amount band, and account-history availability, with fraud counts per cell
- [x] 2026-12-01: Amount-weighted cost (a missed fraud costs its amount, a review costs a fixed amount) as an alternative threshold objective
- [x] 2026-12-01: Rolling-origin backtest: retrain at successive cutoffs and report metrics per test window, to show how stable performance is over time
- [x] 2026-12-01: Label-delay experiment: withhold the labels of the most recent training steps and measure the change in test PR-AUC
- [x] 2026-12-01: Training run writes the inputs of the run report: block bootstrap intervals of the test metrics (`test_intervals.csv`) and validation-to-test drift of every feature and of the score (`validation_test_drift.csv`)
- [x] 2026-12-02: `fraud-detection report`: assemble the metrics, intervals, segment tables, and drift of a training run, plus backtest and label-delay tables when present, into one Markdown file
- [x] 2026-12-02: Figures in the run report: precision-recall curve with the operating point and reliability diagram of the test fold, written by `train` and linked from `report.md`
- [x] 2026-12-02: Alert-capacity policy: flag the top $k$ scores per step under a review budget, choose $k$ on validation, and report recall and precision at the budget
- [x] 2026-12-02: Point-in-time network features: distinct senders to the destination, share of its inflows that are transfers, and earlier inflows (all and transfers) to the originator, which mark accounts that pay out money they received, from earlier rows only, with an ablation flag
- [x] 2026-12-03: Label-free estimate of the test-period fraud rate by the EM prior-shift adjustment of Saerens et al. (2002), compared with the observed rate
- [x] 2026-12-03: Example-dependent cost-sensitive training, part 1: cost-proportionate training weights from the amount (Zadrozny et al., 2003), capped at a quantile of the fraud amounts and passed to every supervised model through the training fold
- [x] 2026-12-03: Example-dependent cost-sensitive training, part 2: `cost-weighting` command comparing amount-weighted training with cost handling at the threshold only (Elkan, 2001) on the same folds, with test cost and a paired bootstrap interval of the difference
- [x] 2026-12-03: Champion-challenger comparison of two training runs on the same test fold: McNemar test on the alert decisions and paired block bootstrap of the PR-AUC difference
- [x] 2026-12-03: Property-based tests (Hypothesis) for point-in-time features: changing or reordering later rows never changes the features of earlier rows
- [x] 2026-12-04: Incremental account-state store that updates the point-in-time features one step at a time, with a property test that streaming and batch features agree on the same log
- [x] 2026-12-04: Account-state scoring, part 1: state snapshot versioned with the scoring artifact: `train --account-state` replays the full log, and the manifest records the digest, open step, and number of accounts, checked at load time
- [x] 2026-12-04: Account-state scoring, part 2: scoring service backed by the account-state store, so a request carries only the incoming transactions, with the state advanced by scored transactions under a lock
- [x] 2026-12-04: Class-conditional split-conformal threshold: the threshold is an order statistic of the validation fraud scores, so that expected recall on an exchangeable test period is at least $1 - \alpha$ (Vovk et al., 2005; Angelopoulos and Bates, 2023), with realised recall reported per backtest window
- [x] 2026-12-04: Threshold adaptation under estimated prior shift: posteriors adjusted to the EM estimate of the new period, the cost-optimal threshold re-derived from them, and test cost compared with the fixed validation threshold
- [x] 2026-12-05: Sequential change detection (Page-Hinkley test, Page, 1954) on the per-step alert rate and mean score, added to the drift command and evaluated on synthetic logs with an injected shift
- [x] 2026-12-05: Positive-unlabelled correction for delayed labels (Elkan and Noto, 2008) as a third treatment in the label-delay experiment
- [x] 2026-12-05: Retraining-cadence simulation: a static model against retraining every $h$ steps over the backtest horizon, with cost and PR-AUC per window
- [x] 2026-12-05: Label delay inside the retraining simulation: each refit trains and validates on labels matured $d$ steps before its origin
- [x] 2026-12-06: Drift-triggered retraining: refit when a Page-Hinkley alarm on the per-step mean score fires, compared with scheduled cadences on cost and number of refits
- [x] 2026-12-06: `monitoring` section in `configs/default.yaml` (PSI bins, Page-Hinkley allowance and threshold) read by the drift command and the retraining simulation
- [x] 2026-12-06: Review queue with carry-over: alerts beyond the per-step capacity wait in a first-in, first-out backlog; report backlog length, review delay, and fraud amount exposed while waiting
- [x] 2026-12-06: Cost curves (Drummond and Holte, 2006) of the selected model on the test fold, with normalised expected cost across operating conditions
- [x] 2026-12-06: `fraud-detection report --retraining`: the retraining policy table in the run report
- [x] 2026-12-06: Model card section on monitoring and retraining: alarms, retraining policy, and the evidence each relies on
- [x] 2026-12-07: `evaluation/audit_sampling.py`: stratified random audit of unflagged transactions, with the Horvitz-Thompson estimate of missed frauds, its design-based variance, and the implied recall interval of the alert policy
- [x] 2026-12-07: Audit estimate in the training run: a seeded audit sample of the unflagged test rows under `evaluation.audit_sample_size`, with estimated and observed recall in `metrics.json` and the run report
- [x] 2026-12-07: Selective-labels feedback loop, part 1: `evaluation/selective_labels.py` simulates a labelling period in which only alerts and an audit sample are labelled, and refits on reviewed alerts only, on all rows with unreviewed rows taken as legitimate, on alerts plus the inverse-probability-weighted audit sample, and on all labels
- [x] 2026-12-07: Selective-labels feedback loop, part 2: `feedback-loop` command writing test PR-AUC, cost, and recall per treatment, with a paired bootstrap interval against the fully labelled refit
- [x] 2026-12-08: Evasion stress test, amount splitting: each fraudulent transfer of the test fold is split into $m$ transfers below a cap, point-in-time features are rebuilt, and recall at the validation threshold is reported per $m$
- [x] 2026-12-08: Evasion stress test, delayed cash-out: the cash-out of each transfer-then-cash-out pair is delayed by $d$ steps, and recall at the validation threshold is reported per $d$
- [x] 2026-12-08: `docs/methodology.md` and model card sections on audit sampling, selective labels, and the evasion results, with their assumptions
- [x] 2026-12-08: Event-level metrics in the training run: event recall, recall of the stolen amount, and the share of events flagged on the transfer hop, at the test threshold, in `metrics.json` and the run report
- [x] 2026-12-09: Evasion stress test, spread splitting: the parts of each split transfer are placed on $s$ consecutive steps, so that later parts can see earlier ones through the point-in-time features, and event recall is reported per $(m, s)$
- [x] 2026-12-09: Rolling-window account aggregates, part 1: count and sum of outgoing transfers per originator and of incoming transfers per destination over the last $h$ steps, point-in-time, behind `features.window_steps`, with property tests
- [x] 2026-12-09: Rolling-window account aggregates, part 2: maintain the window aggregates in the account-state store, with a property test that streaming and batch features agree
- [x] 2026-12-09: Rolling-window account aggregates, part 3: ablation of the window features under amount splitting and spread splitting, with event recall per setting and per window length
- [x] 2026-12-10: Evasion-augmented training, part 1: `evaluation/augmentation.py` adds split and spread copies of the training-fold fraud transfers, with point-in-time features rebuilt on the edited log, to the training fold only; paired block bootstrap of an event recall difference
- [x] 2026-12-10: Evasion-augmented training, part 2: `evasion-augmentation` command fitting the model with and without the copies, and comparing clean and evasion test event recall through a paired bootstrap over steps
- [x] 2026-12-10: Receiving-account ranking: aggregate transaction scores per destination account into an account score, and evaluate the ranking of mule accounts (accounts that received a fraudulent transfer) with account-level PR-AUC on the test fold
- [x] 2026-12-10: `docs/methodology.md` and model card sections on event-level evaluation, the new features, augmentation, and the account ranking, with their assumptions
- [x] 2026-12-10: Copy weighting: give each part of a split training transfer the weight $1/k$, so that each transfer adds the weight of one row, and compare weighted and unweighted augmentation with the reference model
- [x] 2026-12-11: Generalisation grid: augmentation with one training edit $(m, s)$ evaluated on a grid of test edits $(m', s')$, with the event recall difference and its paired interval per cell
- [x] 2026-12-11: Randomised training edits: draw $m$ and $s$ per training transfer from given sets, and evaluate on the same grid as the fixed edits
- [x] 2026-12-11: Combined evasion: spread splitting together with a delayed cash-out, scored at the fixed threshold, with event recall per $(m, s, d)$
- [x] 2026-12-11: Block bootstrap intervals for the account ranking: resample the steps of each account's first received transfer, with the paired difference in account-level PR-AUC of each aggregation from `max`
- [x] 2026-12-11: `docs/methodology.md` and model card sections on copy weighting, the generalisation grid, combined evasion, and the account-level intervals, with their assumptions
- [x] 2026-12-12: Best-response evasion: for each test fraud event, the cheapest edit $(m, s, d)$ in a given budget under which none of its rows is flagged at the fixed threshold, ordered by the number of parts and then by the delay; report event recall under the best response and the distribution of the cheapest edit, computed from logs in which all events take the same edit
- [x] 2026-12-12: Delayed cash-out copies in augmentation, part 1: a training delay $d$ (fixed or drawn per transfer) applied to the paired cash-outs, with the moved cash-outs added to the copies, and a cash-out delay $d'$ for the evasion test log
- [x] 2026-12-12: Delayed cash-out copies in augmentation, part 2: the generalisation grid extended to test edits $(m', s', d')$
- [x] 2026-12-12: Feature-group ablation for the stress tests: repeat a strategy with the balance residuals, the network features, or the window aggregates disabled, one refit per setting, in one table; `--window-steps` becomes a special case
- [x] 2026-12-12: `fraud-detection report --evasion DIR`: add the stress-test, best-response, augmentation, and grid tables found in an evasion directory to the run report, with their run settings
- [x] 2026-12-12: `docs/methodology.md` and model card sections on the best response, delayed-cash-out augmentation, and the feature-group ablation, with their assumptions
- [x] 2026-12-13: Training-overlap segmentation: test metrics by whether the originator and the destination appeared in the training fold, added to `test_segments.csv`, to separate the detection of new accounts from accounts seen in training
- [x] 2026-12-13: Audit sample-size planning: the audit size needed for a target half-width of the recall interval, from the stratified Horvitz-Thompson variance with a pilot estimate of the missed-fraud rate per stratum (Cochran, 1977), with Neyman allocation across strata
- [x] 2026-12-13: Shift-dependent review capacity, part 1: `evaluation/capacity_profile.py` with an hour-of-day capacity profile under the same daily budget (alert-matched or operator weights), used by the capped rule and the review queue, and compared with the flat budget on recall, backlog, and review delay
- [x] 2026-12-13: Shift-dependent review capacity, part 2: profile comparison in the training run under `evaluation.review_capacity_profile`, with the alert-matched weights taken from the validation alerts, written to `metrics.json` and the run report
- [x] 2026-12-14: Mule-chain evasion: route each fraudulent transfer through $k$ intermediate accounts before the cash-out, rebuild point-in-time features, extend event pairing to chains, and report event recall per $k$
- [x] 2026-12-14: Iterated best response, part 1: alternate between the best response of the training-fold fraud events against the current model and a refit with those edits added as augmentation copies, for $R$ rounds; the fraudster's probe is cross-fitted over $K$ contiguous training blocks, since an in-sample best response finds almost no evading edit
- [x] 2026-12-14: Iterated best response, part 2: command reporting test event recall under the best response after each round, with a paired bootstrap interval against round 0
- [x] 2026-12-14: `docs/methodology.md`, model card, and README sections on the training-overlap segments, audit planning, the capacity profile, mule chains, and the iterated best response, with their assumptions; README limitations brought up to date
- [x] 2026-12-14: Multi-step mule chains: place the $k + 1$ hops of a routed transfer on $s$ consecutive steps ending at the step of the transfer, clamped to the first test step, and report event recall per $(k, s)$ in the `mule-chain` strategy
- [x] 2026-12-15: Chain pairing across steps: link a fraudulent inflow to an outflow of the same account up to $g$ steps later in `fraud_events`, with a test that the multi-step chains form one event each
- [x] 2026-12-15: Shared mules: route $q$ thefts of the test fold through one receiving account (fan-in), and report event recall and account-level PR-AUC of the receiving-account ranking per $q$
- [x] 2026-12-15: New-account test metrics: recall, precision, PR-AUC, and event recall on the test rows whose destination does not appear in the training fold, with a paired block bootstrap interval of the recall difference between new and seen destinations, in `metrics.json` and the run report
- [x] 2026-12-15: Iterated best response controls: optional $1/k$ weighting of the copies and a variant that replaces rather than accumulates the copies of earlier rounds, with the test alert count on the clean log reported per round
- [x] 2026-12-16: Heterogeneous review times: review durations drawn per alert from a configurable distribution (fixed, or depending on the transaction type) in the review queue, with backlog and delay compared with equal review times
- [x] 2026-12-16: `docs/methodology.md`, model card, and README sections on the Phase 18 additions, with their assumptions
- [x] 2026-12-16: Threshold uncertainty: block bootstrap of the threshold choice over the validation steps for every threshold strategy, with intervals of test recall, precision, and normalised cost that separate the variation of the threshold, of the test period, and of both, written by the training run
- [x] 2026-12-16: Intervals for the retraining policies: paired block bootstrap over the steps of the horizon for the pooled cost difference of each policy from the static model, conditional on the fitted models
- [x] 2026-12-17: Review order: alerts worked by score or by expected loss (calibrated score times amount) instead of by arrival, under the same budget, compared on the delay of frauds and the fraud amount waiting
- [x] 2026-12-17: Parallel reviewers: $c$ reviewers with a rate of $B / c$ each in the review queue with unequal review times, compared with the single server of rate $B$
- [x] 2026-12-17: Mule networks: route $q$ thefts through a shared chain of $k$ intermediate accounts over $s$ steps, and report event recall and the ranking of receiving accounts
- [x] 2026-12-17: Restructure the evaluation section of the README into a table of questions, methods, and outputs, with the details left to `docs/methodology.md`
- [x] 2026-12-17: `docs/methodology.md`, model card, and README sections on the Phase 19 additions, with their assumptions
- [x] 2026-12-17: Loss-rate order: with review times that depend on the transaction type, rank waiting alerts by expected loss per unit of expected review time, and compare with the expected-loss order under the same review times
- [x] 2026-12-19: Bounded waiting: a priority order in which alerts older than $g$ steps go first, with the exposure and the maximum delay reported per $g$ between the expected-loss and the first-in, first-out order
- [x] 2026-12-19: Threshold choice under the queue: choose the threshold on validation by misclassification cost plus a cost per amount-step of delay, with the review queue simulated at each candidate, and compare with the unconstrained threshold on the test fold
- [x] 2026-12-19: Second-order network features: point-in-time number of distinct accounts two hops upstream of the originator and the destination, switched by a feature group, with leakage tests and the incremental state of the scoring service
- [x] 2026-12-19: Networks that split and merge: route each theft through $r$ parallel chains that end at one receiving account, as a further parameter of the `mule-network` strategy
- [x] 2026-12-19: Routed copies in evasion-augmented training: copies of training-fold thefts routed through chains, evaluated on a grid of $(q, k, s)$ against the unaugmented model
- [x] 2026-12-19: `docs/methodology.md`, model card, and README sections on the Phase 20 additions, with their assumptions
- [x] 2026-12-20: Sensitivity of the queue-aware threshold: grid over the cost of delay $\lambda$ and the capacity $B$, with the chosen threshold, recall, and both cost terms per cell on validation and test
- [x] 2026-12-20: Joint review policy: choose the threshold, the review order, and the maximum wait together on validation under the cost with delay, and compare with the threshold $t^\ast$ worked first in, first out on the test fold, with a block bootstrap interval of the difference
- [x] 2026-12-20: Pass-through features: point-in-time share of an account's transfer inflow of the last $h$ steps that it has sent on, and the steps since its last inflow, switched by a feature group, with leakage tests and the incremental state of the scoring service
- [x] 2026-12-20: Unequal parts in split networks: parts drawn from a Dirichlet distribution with a concentration parameter, as a further setting of the `mule-network` strategy, with equal parts as the limit
- [x] 2026-12-21: Best response over routings, part 1: for each group of thefts, the cheapest routing $(k, s, r)$ in a budget that raises no alert, or the routing that exposes the fewest thefts when none does, with the group recall and the event recall under that choice
- [x] 2026-12-21: Best response over routings, part 2: `fraud-detection routing-augmentation --best-response`, the best routing of every group against the model with and without routed copies, with a paired block bootstrap interval of the event recall difference and the tables in the run report
- [x] 2026-12-21: Account ranking along transfers: propagate transaction scores over the point-in-time transfer graph to accounts downstream of a flagged account, and compare the ranking with the received-row aggregations on clean and routed test logs
- [x] 2026-12-21: `docs/methodology.md`, model card, and README sections on the Phase 21 additions, with their assumptions
- [x] 2026-12-21: Decay grid of the propagated score: `--decays` for the `shared-mule` and `mule-network` strategies and the training run, with the account-level PR-AUC per $\gamma$ next to $\gamma = 0$ (the maximum), on clean and routed test logs
- [x] 2026-12-22: Suspicion carried into the fold: start the propagation from the suspicion that the transfers of the preceding fold leave on each account, scored by the same model, and compare with the cold start on the test fold
- [x] 2026-12-22: Joint policy over the sensitivity grid: the joint choice of threshold, order, and maximum wait repeated for every $(\lambda, B)$ of the grid, with the test cost difference from $t^\ast$ worked first in, first out per cell
- [x] 2026-12-22: Choice variation of the joint policy: block bootstrap of the validation steps for the choice of $(t, v, g)$, with the test cost of the policy chosen on each replicate, so that the interval includes the variation of the choice
- [x] 2026-12-22: Chains of unequal length, part 1: the number of intermediate accounts of each chain of a split network drawn uniformly from $\{k, \dots, k + d\}$, once per chain, as a further setting `--hop-spread` of the `mule-network` strategy
- [x] 2026-12-22: Chains of unequal length, part 2: the spread $d$ as a setting of the routed copies of `routing-augmentation` and of its test routings

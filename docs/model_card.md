# Model card: PaySim transaction fraud scorer

The structure follows Mitchell et al. (2019). Definitions of the metrics and of the evaluation protocol are in [methodology.md](methodology.md).

## Model details

| Field | Value |
|---|---|
| Developer | Sahand Yousefi |
| Package version | 0.1.0 (`fraud_detection`) |
| Model type | Gradient boosted trees (XGBoost, Chen and Guestrin, 2016) on tabular transaction features; LightGBM, CatBoost, neural, and unsupervised alternatives behind the same interface |
| Output | Score $s(x) \in [0, 1]$, binary alert $\mathbf{1}\{s(x) \ge t^\ast\}$, and up to $k$ reason codes per alert |
| Decision threshold | Chosen on the validation period by minimising $c_{FN} FN + c_{FP} FP$, with $c_{FP} = 1$, $c_{FN} = 25$ by default |
| Training procedure | Point-in-time features on the full log, chronological 70/15/15 split on `step`, rebalancing of the training fold only, early stopping on validation PR-AUC, optional Optuna search on the training and validation periods |
| Artifact | `model.pkl`, `feature_schema.json` (versioned by content digest), `manifest.json` (model digest, threshold, provenance), optional `account_state.pkl` (point-in-time account state after the training log, written by `train --account-state`, digest in the manifest) |
| License | MIT |

The score is a probability only after calibration. With the default undersampling of the training fold, raw scores overstate the fraud probability by roughly the effective positive weight of the sampler; the prior-shift correction or a Platt calibrator fitted on validation restores the base rate.

## Intended use

**Primary use.** Ranking mobile money transactions in the PaySim simulation for review, and studying how modelling choices (features, rebalancing, model family, threshold rule) affect detection at a fixed review cost.

**Intended users.** Data scientists and model reviewers evaluating fraud detection methods on a public benchmark.

**Out of scope.**

- Automated blocking or reversal of real payments. The model has been trained and evaluated on simulated data only.
- Use on transaction logs with a different schema, currency scale, or fraud mechanism without retraining and revalidation.
- Decisions about individuals. Scores describe transactions, and reason codes describe model behaviour, not a finding of fraud.

## Factors

PaySim records no customer attributes (age, gender, location, income), so performance cannot be disaggregated by demographic group. The factors that can be evaluated from the log are:

- **transaction type**, since fraud occurs only in `TRANSFER` and `CASH_OUT`;
- **amount band**, using the fixed bins of the feature builder, including the 200,000 limit of the simulator rule;
- **account history**, i.e. whether the originator or destination has earlier transactions; point-in-time features are missing for first-seen accounts;
- **time**, through the per-period evaluation and drift monitoring.

## Metrics

| Metric | Role |
|---|---|
| PR-AUC (average precision) | Primary ranking metric and tuning objective; compared with the prevalence $\pi$, the expected value for a random scorer |
| Recall at precision 0.5, 0.8, 0.9; precision at recall 0.5, 0.8, 0.9 | Operating points relevant to alert queues |
| Misclassification cost $C(t^\ast)$ and normalised cost | Decision quality at the validation-chosen threshold; normalised by the cheaper trivial policy |
| Brier score, Brier skill, expected calibration error | Quality of probabilities after calibration |
| ROC-AUC | Reported for completeness; uninformative at low prevalence |

Every metric is computed at the observed class ratio of the fold. The test period is scored once, after the model and threshold are fixed.

## Training and evaluation data

PaySim (Lopez-Rojas et al., 2016): 6,362,620 simulated transactions over steps 1 to 743, of which 8,213 are fraudulent. The file is pinned by SHA-256 digest (`data/README.md`). The training, validation, and test periods are the first 70 percent, the next 15 percent, and the last 15 percent of the steps. Because activity is concentrated early in the simulated month, the test period holds a smaller share of rows than of steps.

The column `isFlaggedFraud` is excluded from the features and used only as a rule baseline.

## Quantitative analyses

Results to be filled from a full PaySim run, with the configuration, package version, and data digest recorded for each number. The analyses to report are:

1. validation and test PR-AUC, recall at fixed precision, and cost at $t^\ast$ for the rule baselines, the logistic regression, and each model family;
2. the same metrics with `features.balance_features: false`;
3. the nested-evaluation estimate of PR-AUC and the optimism of the hyperparameter search;
4. test metrics by transaction type, amount band, and account history availability, with the number of frauds in each cell;
5. reliability diagrams and Brier scores before and after calibration;
6. PSI and KS drift of features and scores between the training and test periods.

Numbers produced on synthetic data (`--synthetic-rows`, or the notebooks without the PaySim file) come from the generator in `fraud_detection.data.synthetic` and are not estimates of these quantities.

## Ethical considerations

- **False positives** delay or block legitimate payments and fall on customers who did nothing wrong. The cost ratio $c_{FN} / c_{FP} = 25$ is an assumption; it should be set from the actual review cost and loss per fraud of the operator, and the threshold re-derived.
- **Uneven alert rates.** Alert rates can differ across segments such as first-seen accounts and high amount bands, and item 4 of the quantitative analyses measures this. Without demographic data it is not possible to test whether such segments correlate with protected groups in a real population; that test is a precondition for any deployment on real data.
- **Explanations.** Reason codes are derived from SHAP contributions (Lundberg and Lee, 2017) and are stable across model versions. They state which inputs raised the score, not why a transaction is fraudulent, and should not be presented to customers as a finding.
- **Data.** PaySim is synthetic and contains no personal data.

## Caveats and recommendations

- The fraud mechanism of PaySim is a single scripted pattern (transfer to a mule, then cash-out). Performance on it is an optimistic reference for real, adaptive fraud.
- Balance reconciliation residuals separate the classes partly because of how the simulator records balances. Results should always be read together with the ablation that disables them.
- The test period covers a few days and a limited number of frauds, so differences in test PR-AUC between models need confidence intervals before they are interpreted.
- Point-in-time features require the earlier transactions of each account at scoring time. A scoring service without that history produces features that differ from training.
- The threshold assumes the validation and test periods have similar score distributions and prevalence. Score PSI above 0.25 or a sustained change in alert rate calls for re-selecting the threshold or retraining.
- Fraud labels are assumed known for the entire training period. Under label delay, the training window must end before the labels are complete.

## References

Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.

Lopez-Rojas, E. A., Elmir, A., and Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud detection. *Proceedings of the 28th European Modeling and Simulation Symposium*, 249-255.

Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., and Gebru, T. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 220-229.

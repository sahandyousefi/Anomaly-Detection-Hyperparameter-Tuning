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
- **training overlap**, i.e. whether the originator or destination appears in the training fold, which separates the detection of new accounts from the recognition of accounts the model was fitted on;
- **time**, through the per-period evaluation and drift monitoring.

## Metrics

| Metric | Role |
|---|---|
| PR-AUC (average precision) | Primary ranking metric and tuning objective; compared with the prevalence $\pi$, the expected value for a random scorer |
| Recall at precision 0.5, 0.8, 0.9; precision at recall 0.5, 0.8, 0.9 | Operating points relevant to alert queues |
| Misclassification cost $C(t^\ast)$ and normalised cost | Decision quality at the validation-chosen threshold; normalised by the cheaper trivial policy |
| Brier score, Brier skill, expected calibration error | Quality of probabilities after calibration |
| ROC-AUC | Reported for completeness; uninformative at low prevalence |
| Event recall, recall of the stolen amount, alerts per detected event | Detection per theft (a transfer and its cash-out) rather than per row, and the review work spent on events already caught |
| Account-level PR-AUC and R-precision | Ranking of receiving accounts by aggregated transaction scores, for mule identification; compared with the mule share among the candidates |

Every metric is computed at the observed class ratio of the fold. The test period is scored once, after the model and threshold are fixed.

## Training and evaluation data

PaySim (Lopez-Rojas et al., 2016): 6,362,620 simulated transactions over steps 1 to 743, of which 8,213 are fraudulent. The file is pinned by SHA-256 digest (`data/README.md`). The training, validation, and test periods are the first 70 percent, the next 15 percent, and the last 15 percent of the steps. Because activity is concentrated early in the simulated month, the test period holds a smaller share of rows than of steps.

The column `isFlaggedFraud` is excluded from the features and used only as a rule baseline.

## Quantitative analyses

Results to be filled from a full PaySim run, with the configuration, package version, and data digest recorded for each number. The analyses to report are:

1. validation and test PR-AUC, recall at fixed precision, and cost at $t^\ast$ for the rule baselines, the logistic regression, and each model family;
2. the same metrics with `features.balance_features: false`;
3. the nested-evaluation estimate of PR-AUC and the optimism of the hyperparameter search;
4. test metrics by transaction type, amount band, account history availability, and training overlap, with the number of frauds in each cell;
5. reliability diagrams and Brier scores before and after calibration;
6. PSI and KS drift of features and scores between the training and test periods;
7. event recall, recall of the stolen amount, and alerts per detected event at $t^\ast$;
8. account-level PR-AUC and R-precision of the receiving-account ranking for each aggregation, the propagated score included, with the number of candidates and mules;
9. recall, precision, PR-AUC, and event recall at $t^\ast$ on test rows whose destination is absent from the training fold, and the recall difference from the other rows with its block bootstrap interval.

Numbers produced on synthetic data (`--synthetic-rows`, or the notebooks without the PaySim file) come from the generator in `fraud_detection.data.synthetic` and are not estimates of these quantities.

## Monitoring and retraining

Monitoring compares a current period with a reference period: the validation period, on which the threshold was chosen, in the training run, and a reference file of transactions in the `drift` command. The settings below are those of the `monitoring` and `evaluation` sections of `configs/default.yaml`; the definitions are in sections 9 and 11 of [methodology.md](methodology.md).

### Alarms

| Alarm | Statistic and default trigger | Labels needed | Evidence behind the trigger | Response |
|---|---|---|---|---|
| Score and feature drift | PSI over 10 reference-quantile bins, read as moderate from 0.1 and significant from 0.25; KS statistic $D$ reported alongside | No | Conventional cut-offs (Siddiqi, 2006), not a test; the validation-to-test values of every run are in `validation_test_drift.csv` | Significant score PSI: re-select the threshold or refit; significant feature PSI: check the upstream data before acting on the score |
| Change in the per-step alert rate or mean score | Two-sided Page-Hinkley test (Page, 1954; Hinkley, 1971) with $\delta = 0.5$ and $\lambda = 5$ in reference standard deviations | No | Alarms raised inside the reference period are false by construction and are reported as such; detection of an injected shift, and the absence of an upward alarm on an unshifted log, are checked on synthetic data in the test suite | First alarm step localises the change; in the drift-triggered policy, an alarm on the mean score schedules a refit |
| Fraud rate of the new period | EM estimate of the prior (Saerens et al., 2002) on Platt-calibrated scores, compared with the validation rate | No | The estimate and its error against the observed test rate are recorded in `metrics.json` for every run | Re-derive the cost-optimal threshold at the estimated rate (threshold adaptation) |
| Review backlog | Backlog and review delay of the first-in, first-out queue under the configured budget, flat or allocated by hour of the day | No (labels only for the delay of frauds) | Simulated on the test fold when `evaluation.review_capacity` is set, with the hour-of-day profile of `evaluation.review_capacity_profile` compared with the flat budget, and unequal review times (`evaluation.review_time_by_type`, `evaluation.review_time_cv`) compared with equal ones, teams of `evaluation.review_team_sizes` reviewers compared with a single server, and the queue worked by arrival, score, expected loss, expected loss with a maximum wait (`evaluation.review_max_waits`), or expected loss per unit of review time; a threshold that also prices the delay of its queue (`evaluation.review_delay_cost`) is compared with $t^\ast$ | A growing backlog means the threshold raises more alerts than the team can work: raise the threshold, the capacity, or move capacity to the hours where alerts arrive. If the backlog cannot be removed, work the alerts by expected loss with a maximum wait |
| Realised performance | Recall, precision, and cost of matured labels per window | Yes, after the label delay | Block bootstrap intervals of the test metrics give the expected sampling spread | Compare with the interval of the test fold before treating a drop as real |

The label-free alarms respond to any change of the score distribution. A rise in the fraud rate moves the mean score as much as a change of the transaction mix does, so an alarm does not by itself show that the model has degraded.

### Retraining policy

`fraud-detection retraining` compares, over the last steps of the log, a static model, refits every $r$ steps, and refits triggered by a Page-Hinkley alarm on the mean score of the model in force. Each refit trains and validates only on labels that have matured $d$ steps before its origin. The policy is chosen by pooled misclassification cost over the horizon, with the number of refits as the tie-breaker, since each refit has an operational cost that the simulation does not price. The cost difference of each policy from the static model is read with its interval; an interval that contains zero means that the horizon does not show a saving from refitting. A refitted model replaces the one in use only after `fraud-detection compare-runs` on a common test period: an exact McNemar test on the alert decisions (McNemar, 1947) and a paired block bootstrap interval of the PR-AUC difference.

The cadence, label delay, and alarm settings to adopt are to be filled from a full PaySim run, together with the policy table that `fraud-detection report --retraining` renders.

### Limits of the evidence

- The PaySim log spans about thirty days, so the horizon holds only a few refits. The interval of each cost difference from the static model is a paired block bootstrap over the steps of the horizon with the fitted models held fixed; it leaves out the variation of training and of the refit times, and it is not adjusted for the number of policies.
- The fraud mechanism of PaySim does not change over the month. The simulation measures how threshold and model variance accumulate between refits, not how fast a policy adapts to new fraud patterns.
- The Page-Hinkley defaults are set in reference standard deviations and checked on synthetic logs. Their false-alarm rate on real traffic depends on the step-to-step variability of the reference period, which is short.
- The label delay $d$ is an assumption. Chargeback and investigation times are not recorded in PaySim.
- The review budget, the relative review time per transaction type, the coefficient of variation of the review times (1.0 by default), the team sizes (2 and 4 by default), the maximum waits (6 and 24 steps by default), and the cost of delay ($10^{-6}$ per unit of amount and step by default, with $10^{-7}$ and $10^{-5}$ in the sensitivity grid) are also assumptions. Reviewers are identical, and the order of review is compared for a single server, with review times that depend at most on the transaction type.

## Labels, audit, and evasion

The metrics above use the labels of every test row. Two conditions of operation are not represented by them: most labels come from reviewed alerts, so frauds the model misses are rarely labelled (Lakkaraju et al., 2017), and fraudsters change their behaviour in response to the detector (Dalvi et al., 2004). The procedures below address each condition; their definitions are in section 9 of [methodology.md](methodology.md).

| Analysis | Command or output | Question answered | Main assumption |
|---|---|---|---|
| Audit estimate of recall | `metrics.json` (`audit`) and the run report, with `evaluation.audit_sample_size` set | What recall the alert policy achieves when only alerts and a stratified random audit of unflagged rows are labelled | Audits are random within score strata and return the true label |
| Audit size planning | `metrics.json` (`audit`, `planned_audit_size`) with `evaluation.audit_target_half_width` set | How many unflagged rows the next audit needs for a recall interval of a given half-width, with the current audit as pilot | The missed-fraud rate per stratum of the next period resembles the pilot's; first-order (delta-method) approximation |
| Selective-labels feedback loop | `fraud-detection feedback-loop` | How much a refit loses when it learns from reviewed alerts only, from all rows with unreviewed rows taken as legitimate, or from alerts plus the inverse-probability-weighted audit, against a refit on full labels | One labelling period; the incumbent threshold is the one in force |
| Amount splitting | `fraud-detection evasion --strategy amount-splitting` | How event recall at the fixed threshold changes when each fraudulent transfer is split into $m$ parts, optionally below a cap | Legitimate traffic, stolen amount, and victim balance unchanged |
| Delayed cash-out | `fraud-detection evasion --strategy delayed-cash-out` | How event recall changes when the cash-out follows the transfer by $d$ steps | As above; delays past the last test step are truncated and counted |
| Spread splitting | `fraud-detection evasion --strategy spread-splitting` | How event recall changes when the $m$ parts of a transfer are placed on $s$ consecutive steps, so that later parts see earlier ones | As for amount splitting; parts before the first test step are compressed onto it and counted |
| Spread splitting with a delayed cash-out | `fraud-detection evasion --strategy spread-and-delay` | How event recall changes when the parts of a transfer are spread over $s$ steps and its cash-out is delayed by $d$ steps, per $(m, s, d)$ | As for the two edits alone; compressed parts and truncated delays are counted together |
| Best response | `fraud-detection evasion --strategy best-response` | Which share of events no edit $(m, s, d)$ in a given budget can hide at the fixed threshold, and which edit is the cheapest for each event, ordered by parts, then delay, then steps | Detection of an event does not depend on the edits of the others; the adversary is limited to the budget and the model is fixed |
| Mule chain | `fraud-detection evasion --strategy mule-chain` | How event recall at the fixed threshold changes when each theft is routed through $k$ intermediate accounts with no prior history before reaching the account that cashes out, with the hops in one step or spread over $s$ steps | The last hop stays in the step of the original transfer; ledgers at both ends unchanged; hops before the first test step are compressed onto it and counted |
| Shared mule | `fraud-detection evasion --strategy shared-mule` | How event recall at the fixed threshold and the ranking of receiving accounts change when $q$ consecutive thefts are collected by one account, which builds up a history | Groups are formed in time order; steps, amounts, and balance columns unchanged; the mule share, and with it the chance level of the account-level PR-AUC, falls with $q$ |
| Mule network | `fraud-detection evasion --strategy mule-network` | How event recall and the ranking of receiving accounts change when $q$ thefts share a chain of $k$ intermediate accounts and the account that cashes out, with the hops spread over $s$ steps, against each of the two edits alone, and when each theft is split over $r$ parallel chains that merge at that account (`--chains`), in equal parts or in shares drawn from a symmetric Dirichlet distribution (`--concentration`) | As for the mule chain and the shared mule; chains of equal length, an assumed concentration, and each theft passed on in full before the next one arrives |
| Feature-group ablation | `fraud-detection evasion --ablate balance network window`, with `second_order` added when that group is enabled | Which feature group carries detection of an edit, from one refit per group disabled | One refit per setting; differences on the unedited log are part of the result |
| Window ablation | `fraud-detection evasion --window-steps` | Whether transfer counts and sums over the last $h$ steps restore detection of split and spread transfers | One refit per $h$; differences on the unedited log are part of the result |
| Evasion-augmented training | `fraud-detection evasion-augmentation` | Whether adding split and spread copies of the training frauds, optionally with delayed cash-outs (`--delay`, `--random-delays`), raises event recall on the edited test log, at what cost on the clean log and in alerts, with the copies unweighted or weighted $1/k$ | The test edit equals the training edit unless set otherwise; the adversary does not respond to the augmented model |
| Generalisation grid | `fraud-detection evasion-augmentation --grid-parts --grid-steps --grid-delays` | Whether the gain of a fixed training edit, or of edits drawn per transfer (`--random-parts`), holds on test edits $(m', s', d')$ the copies did not contain | Test edits are limited to splitting, spreading, and delaying the cash-out; one set of models and thresholds for all cells |
| Training with routed copies | `fraud-detection routing-augmentation` | Whether adding copies of the training thefts routed through mule networks $(q, k, s, r)$ raises event recall on test logs routed with each setting of a grid, against the model without copies, with the copies unweighted or weighted $1 / (r (k + 1))$ | The adversary does not respond to the augmented model; training and test networks come from the same routing scheme |
| Best response over routings | `fraud-detection routing-augmentation --best-response` | Which share of groups of thefts, and of thefts, remains detected when the organiser of each group picks from the grid the routing $(k', s', r')$ that exposes the fewest thefts, cheapest first, against the model with and against the model without routed copies, with a paired interval of the difference | Groups do not affect each other's detection; a finite budget ordered by intermediate accounts, then chains, then steps; one move against each fitted model |
| Iterated best response | `fraud-detection iterated-response` | How the test event recall under the best response changes when the detector is refitted, round after round, with copies of the training thefts that evaded it, with a paired interval against round 0 and the alerts and precision on the unedited test fold; `--weighted-copies` and `--replace-copies` limit the positive weight the copies add | The fraudster probes a detector cross-fitted without the theft's block of the training fold; a heuristic with no convergence guarantee |
| Receiving-account ranking | `metrics.json` (`account_ranking`) and the run report | How well aggregated transaction scores rank mule accounts among the receivers of a transfer, with block bootstrap intervals and the paired difference of each aggregation from the maximum; the propagated score passes suspicion downstream along transfers in time order | Mule labels come from test labels; accounts paid by a mule receive a fraudulent row; accounts are independent across the steps of their first received transfer; the decay $\gamma = 0.8$ and the limit of 8 hops within a step are assumed |

**Audit sample size.** The estimate is design-based (Horvitz and Thompson, 1952; Cochran, 1977). The default audit of 2,000 unflagged test rows in 4 score strata is an assumed budget. The interval of the estimated recall is a normal approximation that is unreliable when the audit finds few frauds, so the audited fraud count is reported with it. With the default target half-width of 0.05, the run also reports the audit size that would reach that half-width, using the current audit as a pilot; it should be read as an order of magnitude for the next audit rather than a guarantee.

**Results.** To be filled from a full PaySim run: the estimated and observed test recall with the audit interval; the feedback-loop table with the paired differences from `full_labels`; event, transfer-hop, and cash-out-hop recall per $m$ (with and without the 200,000 cap), per $d$, per $(m, s)$, and per $(m, s, d)$, with each feature group disabled in turn; the event recall under the best response with the distribution of the cheapest edit; event recall per number of intermediate accounts $k$ and number of steps $s$ of the mule chain; event recall and account-level PR-AUC with the mule share per number of thefts $q$ collected by one account; the same quantities per $(q, k, s, r)$ of the mule network, with and without the second-order and pass-through features, and per concentration of unequal parts; the event recall difference of training with routed copies per test setting, and the group and event recall under the best routing with their paired difference; the test event recall under the best response after each round of the iterated best response, with its paired difference from round 0; the event recall difference of evasion-augmented training (fixed and drawn edits, unweighted and weighted) on the clean log and on each cell of the test-edit grid, with its paired interval; the account-level PR-AUC of each aggregation, the propagated score included, with its interval and the paired difference from the maximum; and the queue-aware threshold over the grid of delay costs and budgets, and the joint review policy with the interval of its cost difference from $t^\ast$ worked first in, first out. Synthetic runs of these commands check that the code works and are not estimates of these quantities.

**Reading the evasion results.** Splitting moves the parts of a transfer across the amount bins and below the limit of the simulator's flag rule, but the destination balances of every part are still recorded as zero, so `dest_balances_zero` and the destination residual mark each part as they marked the whole transfer. A small drop in event recall can therefore reflect reliance on this simulator pattern rather than resistance to evasion in general, and the test should be repeated with the balance group disabled (`--ablate balance`). A delayed cash-out lets the point-in-time network features of the cash-out see the funding transfer, which can increase detection of that hop. None of the stress tests refits the model. The best response is the closest to an adversary who probes the threshold: its event recall is at most that of every fixed edit in the budget, and the gap between the two shows how much of the apparent robustness to each fixed edit comes from events that another edit would hide. Its result depends on the budget and on the cost order, which should be reported with it.

**Reading the augmentation and account results.** A positive event recall difference on the diagonal of the grid, where the test edit equals the training edit, shows that the augmented model has learnt that edit; resistance to other edits is read from the off-diagonal cells, and a gain that holds there only for the drawn edits favours training on a mixture. A change on the clean log can come from the extra positive weight of the copies (each split transfer adds $k$ fraudulent rows) as much as from the new pattern; the $1/k$-weighted model separates the two, and the alert counts show what either costs. The grid covers splitting, spreading, and delaying the cash-out, so a gain on it says nothing about edits outside that family. Delayed cash-out copies label a cash-out that follows a fraudulent inflow as fraudulent, which can raise the scores of legitimate cash-outs after large incoming transfers; the alert count on the clean log is the check. The account ranking scores receivers of transfers only and inherits the event pairing of the simulator; a high account-level PR-AUC on PaySim says that the transaction scores of mules stand out, not that the ranking would find chained mule networks, which the mule-network stress test measures separately. For the routed copies, the cell with $q' = 1$ and $k' = 0$ is the clean log when $r' = 1$: its alert count shows whether the model has learnt to flag transfers from accounts without history, which many legitimate accounts also are. The account-level intervals hold the model fixed and treat accounts first funded in different steps as independent, so they are too narrow when mules share a chain. The propagated score gains where the first hop of a theft is flagged and the later hops are not; on the clean log its difference from the maximum shows how much suspicion leaks to legitimate accounts paid by falsely flagged ones. Under the best response over routings, a group that no routing hides keeps the routing that exposes the fewest thefts, so the group recall and the event recall answer different questions: whether a network is noticed at all, and how many of its thefts are.

**Reading the mule-chain, iterated, and segment results.** The mule chain keeps the victim's ledger on the first hop and the receiving account's on the last, so a detector that still flags the first hop is responding to the victim side of the theft, and one that flags only the cash-out is responding to the receiving account. A drop in event recall as $k$ grows shows reliance on the direct link between victim and mule. With a shared mule, a rise in event recall as $q$ grows shows that the detector uses the history of the receiving account, and a flat recall shows that it does not; the account-level PR-AUC is read against the mule share of its own row. In the mule network, the rows with $q = 1$ or $k = 0$ give the two edits alone, so the effect of the combination is the part of the change that neither edit shows by itself. Fan-in is visible only at the first intermediate account, so a detector that relies on the number of distinct senders can flag that account and still rank the account that cashes out low. With $r$ parallel chains, the receiving account has up to $r$ senders again, while every hop carries a smaller amount, so a change in recall with $r$ mixes the two effects; the rows with $k = 0$ show the effect of the smaller amounts alone. The second-order features (`features.second_order_network`) restore the view of the fan-in one account further down the chain, which the `second_order` ablation isolates. The iterated best response reports one row per round: a rise of the best-response recall after round 0 with an interval above zero shows that the refits close edits the fraudster used, provided that it remains with `--weighted-copies --replace-copies` and that `clean_alerts` does not rise with it. An unchanged clean event recall shows that this does not cost detection of unedited thefts. A run that stops at round 0 means that the cross-fitted probe found no training theft it could hide, which is a statement about the probe and the budget, not proof of robustness on the test fold, where the round-0 best response can still hide events. In the training-overlap segments, a test recall that is much higher in the `dest_only` and `both` cells than in `none` means that the detector partly recognises receiving accounts it was fitted on, which a real deployment cannot count on for new mules.

**Reading the results on new accounts and the review queue.** The recall on destinations absent from training describes the accounts that a deployment meets for the first time. Its difference from the recall on seen destinations mixes the effect of having been in the training fold with differences in activity between the two groups, and it should be read as an expected level and not as a causal effect. In the review queue, a mean delay under random review times well above the equal-time delay means that the budget leaves little slack: the same number of alerts with the same expected work waits longer because single long reviews hold back those behind them. A negative `delay_vs_single` for a team of $c$ reviewers, with a range below zero, means that working in parallel removes part of that effect; a positive value means that the slower single reviews cost more than they save. In the comparison of review orders, `exposure_vs_arrival` below one is the share of the fraud amount times delay that remains when alerts are worked by priority. The expected-loss order is optimal in expectation only for calibrated scores and equal review times; with times that depend on the transaction type, `loss_rate` is the order to compare it with. Either should be read next to the calibration metrics of the same run, and next to the maximum delay, which shows how long low-priority alerts are left waiting. The rows with a maximum wait $g$ show how much of the reduction in exposure is kept when that delay is limited. In the comparison of thresholds, `queue_aware` has the lower total cost on validation by construction, so only the test rows are evidence; an equal pair of thresholds means that, at this budget and cost of delay, the queue does not change the choice. The result depends on the assumed cost of delay, and the sensitivity grid over $\lambda$ and the budget shows where the sign of the test difference changes; a gain that holds over the whole grid is the condition for changing the threshold in use. The joint policy is cheaper than its reference on validation by construction, since the reference policy lies in the set over which it is chosen, so only the test difference and its interval are evidence, and the interval leaves out the variation of the choice on validation.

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
- Test metrics include accounts that also appear in the training fold. The recall on new destinations (`new_accounts` in `metrics.json`) is the figure to use for accounts the model has not seen, with its interval, since the number of frauds in that group can be small.
- Recall measured on reviewed alerts alone overstates the recall of the policy, because missed frauds are not reviewed. A random audit of unflagged transactions is required to estimate it, and retraining on reviewed alerts without the audit weights can reinforce the misses of the incumbent.
- Fraud labels are assumed known for the entire training period of a single training run. The retraining simulation and the label-delay experiment measure the effect of a delay of $d$ steps; the delay itself must be set from the operator's chargeback and investigation times.

## References

Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.

Cochran, W. G. (1977). *Sampling Techniques* (3rd ed.). Wiley.

Dalvi, N., Domingos, P., Mausam, Sanghai, S., and Verma, D. (2004). Adversarial classification. *Proceedings of the 10th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 99-108.

Goodfellow, I. J., Shlens, J., and Szegedy, C. (2015). Explaining and harnessing adversarial examples. *International Conference on Learning Representations*.

Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests. *Biometrika*, 58(3), 509-523.

Horvitz, D. G., and Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, 47(260), 663-685.

Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., and Mullainathan, S. (2017). The selective labels problem: Evaluating algorithmic predictions in the presence of unobservables. *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 275-284.

Lopez-Rojas, E. A., Elmir, A., and Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud detection. *Proceedings of the 28th European Modeling and Simulation Symposium*, 249-255.

Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153-157.

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., and Gebru, T. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 220-229.

Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100-115.

Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21-41.

Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.

Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., and Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 23-30.

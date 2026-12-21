# Methodology

This document states the prediction problem, the notation used across the package, and the protocol by which models are built, tuned, thresholded, and evaluated. Module docstrings in `src/fraud_detection/` give the implementation details; this document describes the design and the reasons for it.

## 1. Problem statement

Let $\mathcal{D} = \{(x_i, y_i, \tau_i)\}_{i=1}^{n}$ be a transaction log, where $x_i$ is the record of transaction $i$ (type, amount, originator and destination account, balances), $y_i \in \{0, 1\}$ is the fraud label, and $\tau_i \in \{1, \dots, T\}$ is the hourly step at which the transaction occurs. The task is to learn a scoring function $s : \mathcal{X} \to \mathbb{R}$, with higher values meaning more likely fraud, and a decision threshold $t$, such that the alert rule

$$
\hat{y}(x) = \mathbf{1}\{ s(x) \ge t \}
$$

minimises the expected misclassification cost on transactions that occur after the training period.

Two properties of the data shape the protocol.

1. **Rarity.** The fraud prevalence $\pi = P(Y = 1)$ is of the order of $10^{-3}$. Metrics and thresholds are therefore computed at the observed prevalence, never on a rebalanced sample.
2. **Time order.** A deployed model scores transactions that happen after the data it was trained on. Every feature, split, tuning fold, and evaluation respects this order.

### Notation

| Symbol | Meaning |
|---|---|
| $\tau_i$ | Hourly step of transaction $i$ |
| $u(i)$ | Account of transaction $i$ in a given role (originator or destination) |
| $a_i$ | Transaction amount |
| $\pi$ | Fraud prevalence of a fold |
| $s(x)$ | Fraud score; a probability only after calibration |
| $t$ | Decision threshold |
| $TP(t), FP(t), FN(t)$ | Confusion counts of the rule $s(x) \ge t$ |
| $c_{FP}, c_{FN}$ | Unit costs of a false alert and of a missed fraud |
| $\theta$ | Hyperparameters of a model family |

## 2. Data

PaySim (Lopez-Rojas et al., 2016) is an agent-based simulation of a mobile money service, calibrated on aggregated logs of a real operator. The public release covers steps 1 to 743 (about 31 days) and 6,362,620 transactions, of which 8,213 are labelled fraudulent. Fraud occurs only in `TRANSFER` and `CASH_OUT` transactions: a compromised account transfers its balance to a mule account, which then cashes it out. The column `isFlaggedFraud` is the output of the simulator's own rule (transfers above 200,000) and fires on 16 rows; it is kept out of the features and used only as a baseline.

The raw file is not stored in the repository. Its SHA-256 digest is pinned in a committed manifest (`fraud-detection data pin`), and every run on the real file records the digest with its results, so a reported number can be traced to the bytes it was computed from. Tests and CI use a synthetic generator (`fraud_detection.data.synthetic.generate_paysim_like`) that reproduces the schema and the transfer-then-cash-out mechanism, not the distributions of the release.

## 3. Corrections to the original analysis

The exploratory notebook (`notebooks/00_original_exploration.ipynb`) is kept as a record. Its results are not comparable with those of this package, because of the following defects:

- engineered features were added after undersampling and never reached the model;
- the type flags were computed after label encoding and were constant;
- per-account aggregates were computed on the full log, so training rows saw test-period information;
- the split was random, although `step` is a time index;
- metrics were reported on an undersampled test set, which inflates precision;
- the threshold of 0.15 was set by hand, and no hyperparameter search was run.

Each item is addressed by a section below.

## 4. Feature construction

All features are either row-level or point-in-time, and none uses labels. They are therefore built once on the full chronological log and the table is split afterwards; a row in a later fold sees exactly the history that would have been available when it was scored.

**Row-level features.** Indicators of the two fraud-bearing types, built from the raw type strings; hour of day $h_i = (\tau_i - 1) \bmod 24$ with the cyclic encoding $(\sin 2\pi h_i / 24, \cos 2\pi h_i / 24)$; a merchant-destination flag; $\log(1 + a_i)$; and an ordinal amount bin with fixed edges, one of which is the 200,000 limit of the simulator rule.

**Point-in-time account aggregates.** For transaction $i$ and an account role, let

$$
P(i) = \{ j : u(j) = u(i),\ \tau_j < \tau_i \}
$$

be the earlier transactions of the same account. The features are $|P(i)|$, the mean and population standard deviation of $\{a_j\}_{j \in P(i)}$, and $\tau_i - \max_{j \in P(i)} \tau_j$, each missing when $P(i)$ is empty, plus the ratio of $a_i$ to the originator's prior mean. The inequality is strict: transactions in the same step are excluded because PaySim records no order within an hour, and the transfer and cash-out of one fraud event share a step.

**Point-in-time network features.** The fraud pattern of PaySim moves money in two hops, a transfer from the victim to an intermediate account and a cash-out from that account, and single-account aggregates see each hop separately. With `features.network_features` enabled, four label-free features describe relations between accounts. Writing $o(j)$ and $d(j)$ for the originator and destination of transaction $j$, and $I(u, \tau) = \{ j : d(j) = u,\ \tau_j < \tau \}$ for the earlier inflows of account $u$, they are

$$
\big|\{ o(j) : j \in I(d(i), \tau_i) \}\big|, \qquad
\frac{\sum_{j \in I(d(i), \tau_i)} \mathbf{1}\{\text{type}_j = \texttt{TRANSFER}\}}{|I(d(i), \tau_i)|}, \qquad
|I(o(i), \tau_i)|, \qquad
\sum_{j \in I(o(i), \tau_i)} \mathbf{1}\{\text{type}_j = \texttt{TRANSFER}\},
$$

that is, the number of distinct earlier senders to the destination, the share of the destination's earlier inflows that were transfers (missing when there are none), and the number of earlier inflows, all and transfers only, to the account that is now paying out. The last two are non-zero for an account that received money and later sends it on. The same strict inequality on $\tau$ applies, so a transfer and a cash-out in the same step do not see each other. Originator identifiers rarely recur in the public PaySim release, so the originator-side counts are expected to be sparse there; their contribution is measured by ablation rather than assumed.

**Second-order network features.** The features above see one hop. When several thefts are collected by one account and passed on through a chain, every later account receives from a single sender and the fan-in is lost. With `features.second_order_network` enabled, two features look one transfer further back. For an account $u$ and a step $\tau$, let

$$
U_2(u, \tau) = \{ w : \exists\, v \text{ with transfers } w \to v \text{ at } \tau_1 \text{ and } v \to u \text{ at } \tau_2,\ \tau_1 \le \tau_2 < \tau,\ w, v, u \text{ distinct} \}.
$$

Row $i$ receives $|U_2(o(i), \tau_i)|$ and $|U_2(d(i), \tau_i)|$. The condition $\tau_1 \le \tau_2$ keeps only paths along which money sent by $w$ can have reached $u$; a tie is allowed because both hops are often made in one step. Only transfers count as hops, since PaySim moves money between customer accounts through no other type. The features recover a fan-in that lies one intermediate account behind the paying account and no further. The account-state store keeps, per account, the set of its transfer senders and the set $U_2$, and extends $U_2(u)$ when $v \to u$ is committed, so an inflow of $v$ that arrives later counts only after the next transfer from $v$ to $u$. The tests compare the batch features with an enumeration of all paths and with the streaming state. The store grows with the number of distinct pairs in $U_2$. The group is off by default, because its contribution on PaySim has not been measured, and the ablation of section 9 covers it (`second_order`).

**Balance reconciliation residuals.** With $s_i = -1$ for `CASH_IN` and $s_i = 1$ otherwise,

$$
e^{orig}_i = b^{new}_{orig,i} - (b^{old}_{orig,i} - s_i a_i), \qquad
e^{dest}_i = b^{new}_{dest,i} - (b^{old}_{dest,i} + s_i a_i).
$$

A consistent ledger gives zero on both sides. These residuals separate fraud very well in PaySim, largely because the simulator often records zero destination balances for fraudulent transfers. They are switched by `features.balance_features` so that their contribution can be measured by ablation and reported separately; a model that depends on them describes the simulator more than fraud behaviour.

**Account histories.** With `features.history_length` $L > 0$, the $L$ most recent earlier transactions of each account (same strict inequality on $\tau$) are appended as lag columns. They are the input of the GRU model and can be used by tree models as ordinary features.

**Windowed transfer aggregates.** The account aggregates and network features above summarise the whole history of an account. A transfer split into parts on consecutive steps leaves a short burst of transfers between two accounts, which a whole-history mean dilutes. With `features.window_steps` $h > 0$, four features count and sum the transfers of the last $h$ steps. For an account $u$ and a step $\tau$, let

$$
W_u(\tau) = \{ j : \text{type}_j = \texttt{TRANSFER},\ u_j = u,\ \tau - h \le \tau_j < \tau \},
$$

where $u_j$ is the originator of $j$ for the originator features and its destination for the destination features. Row $i$ receives $|W_{o(i)}(\tau_i)|$ and $\sum_{j \in W_{o(i)}(\tau_i)} a_j$ on the originator side, and the same two quantities for $d(i)$ on the destination side. The same-step exclusion applies. The scoring service keeps the same sums in its account-state store, and a property test checks that streaming and batch features agree on random logs. The default $h = 0$ disables the group; its effect under evasion is measured by the window ablation of section 9.

**Pass-through features.** A mule receives a transfer and sends the amount on soon after, and none of the features above relates the inflow of an account to its later outflow. With `features.pass_through_steps` $h > 0$ (`fraud_detection.features.pass_through`), let $a_\tau$ be the amount account $u$ received by transfer in step $\tau$ and $b_\tau$ the amount it sent by transfer or cash-out, for $\tau \in [t - h, t - 1]$. Outflow is matched to earlier inflow through the amount not yet passed on,

$$
P_\tau = \max(P_{\tau - 1} + a_\tau - b_\tau,\ 0), \qquad P_{t - h - 1} = 0, \qquad
q_u(t) = 1 - \frac{P_{t - 1}}{\sum_\tau a_\tau} \in [0, 1],
$$

with the inflow of a step counted before its outflow. $q_u(t)$ is zero when nothing was sent on after the inflow, one when all of it was, and missing without transfer inflow in the window. Row $i$ receives $q_{o(i)}(\tau_i)$ and $q_{d(i)}(\tau_i)$, and the number of steps since each of the two accounts last received a transfer, without a limit on the age. The same-step exclusion applies, so an account that receives and sends within one step shows the pattern only at later steps. Amounts are fungible, so money sent from a balance held before the window counts as passed on. Transfers of an account to itself are left out. The account-state store keeps the inflow and outflow of the last $h$ steps per account, and the streaming and batch features are compared by the same property test. The group is named `pass_through` in the feature-group ablation, and the default $h = 0$ disables it.

## 5. Chronological split

The step range $[\tau_{min}, \tau_{max}]$ is cut into training, validation, and test periods of 70, 15, and 15 percent of the distinct steps, in that order, with an optional embargo of `gap_steps` between periods. Fractions refer to steps, not rows; PaySim activity is concentrated early in the month, so row shares differ from step shares.

The validation period has two roles, both low-dimensional: the early-stopping round of iterative learners and the decision threshold. The test period is scored once, after every choice has been made.

## 6. Class imbalance

Rebalancing is applied to the training fold only, after the split and after feature construction. The validation and test folds keep the observed prevalence, so that PR-AUC, precision, and cost refer to the class ratio the model will face. Three methods are available, compared on the validation fold with everything else held fixed:

- random undersampling of negatives to a target ratio $r = n_{pos} / n_{neg}$;
- SMOTE (Chawla et al., 2002) to the same ratio;
- class weighting with $w_{pos} = r \, n_{neg} / n_{pos}$, passed to the boosters as `scale_pos_weight`.

Rebalancing with effective positive weight $w$ multiplies the predicted odds by $w$. Where probabilities are needed, the prior-shift correction $p = p_w / (p_w + w(1 - p_w))$ (Dal Pozzolo et al., 2015) or a post-hoc calibrator (Section 9) restores them.

## 7. Model families

Every family is fitted through one interface, `fit(train, X_validation, y_validation, params, seed)`, and exposes `predict_scores(X)`. Thresholding, evaluation, and explanation code depend only on this interface.

| Family | Models | Labels used for fitting |
|---|---|---|
| Rule baselines | `isFlaggedFraud`; transfers above 200,000 | None |
| Linear baseline | L2-regularised logistic regression with median imputation and missingness indicators | Yes |
| Gradient boosting | XGBoost (Chen and Guestrin, 2016), LightGBM (Ke et al., 2017), CatBoost (Prokhorenkova et al., 2018), early-stopped on validation PR-AUC | Yes |
| Outlier detection | Isolation Forest (Liu et al., 2008), Local Outlier Factor in novelty mode (Breunig et al., 2000) | Legitimate rows only |
| Reconstruction | Tabular autoencoder; variational autoencoder (Kingma and Welling, 2014) with $\beta$-weighted KL term (Higgins et al., 2017) | Legitimate rows only |
| Neural classifiers | Multilayer perceptron with focal loss (Lin et al., 2017); GRU over account histories (Cho et al., 2014) | Yes |
| Hybrid | Booster on the features plus the cross-fitted autoencoder reconstruction error | Yes |

The focal loss replaces the cross-entropy term by $-\alpha_y (1 - p_y)^{\gamma} \log p_y$, which down-weights rows the network already classifies with confidence; in fraud data these are mostly easy legitimate transactions.

Unsupervised detectors report the empirical CDF of their raw anomaly score under the legitimate training rows, $s(x) = \hat{F}_0(a(x))$. Ranking metrics and validation-chosen thresholds are invariant to this monotone map, so all families are compared on the same footing.

In the hybrid model, the reconstruction error of each training row comes from an autoencoder fitted on legitimate rows of the other chronological blocks of the training period (cross-fitting). Without it, in-sample errors of legitimate training rows would be systematically lower than those of later rows, and the booster would learn an inflated contrast.

## 8. Hyperparameter optimisation

Hyperparameters are chosen with Optuna (Akiba et al., 2019) and the tree-structured Parzen estimator (Bergstra et al., 2011), on the training and validation periods only. This tuning period is cut into $K + 1$ consecutive step blocks; fold $k$ trains on blocks $1, \dots, k$ and is scored on block $k + 1$. The objective is the mean fold average precision

$$
J(\theta) = \frac{1}{K} \sum_{k=1}^{K} \mathrm{AP}\big(y^{(k+1)}, \hat{s}^{(k)}_\theta\big).
$$

Rebalancing happens inside each fold on its training window. A median pruner stops a trial after fold $k$ when its running mean falls below the median of earlier trials at the same fold. The number of boosting rounds is set by early stopping and is not part of $\theta$.

$J(\hat{\theta})$ at the best trial is an optimistically biased estimate of performance, since it is a maximum over many noisy estimates computed on the blocks that drove the search (Varma and Simon, 2006; Cawley and Talbot, 2010). The nested procedure in `fraud_detection.tuning.nested_cv` treats the search as part of the estimator: each outer fold runs an independent search on its own tuning window and scores the next block once. The difference between the inner objective and the outer score estimates the optimism of the search.

## 9. Evaluation protocol

### Ranking

PR-AUC, estimated by average precision

$$
\mathrm{AP} = \sum_k (R_k - R_{k-1}) P_k,
$$

is the primary metric. At prevalences near $10^{-3}$, ROC-AUC is dominated by the large number of easy negatives and says little about the top of the ranking, where alerts are raised (Saito and Rehmsmeier, 2015). The step-wise estimator is used instead of the trapezoidal area, which overstates the area in precision-recall space (Davis and Goadrich, 2006). A random scorer has expected AP equal to $\pi$, which is reported alongside. Recall at fixed precision and precision at fixed recall describe specific operating points.

### Cost and thresholds

The cost of the rule $s(x) \ge t$ on a fold is

$$
C(t) = c_{FN} \, FN(t) + c_{FP} \, FP(t),
$$

normalised by the cheaper trivial policy, $\min(c_{FN} P, c_{FP} N)$, so that a value below 1 means the model is better than both flagging nothing and flagging everything. The default configuration uses $c_{FP} = 1$ and $c_{FN} = 25$, i.e. a missed fraud costs as much as 25 reviews of legitimate transactions. Under a calibrated score the Bayes-optimal threshold is $t^\ast = c_{FP} / (c_{FP} + c_{FN})$ (Elkan, 2001); because scores are generally not calibrated, the threshold is instead chosen empirically on the validation fold:

- `cost`: $t^\ast = \arg\min_t C_{val}(t)$ over all distinct validation scores and $t = \infty$, keeping the highest threshold among ties;
- `target_recall`: the highest threshold with validation recall at least $r^\ast$, which is the one with the fewest false positives that meets the requirement;
- `amount_cost`: $t^\ast = \arg\min_t C_{a,val}(t)$, with the amount-weighted cost defined below.
- `conformal_recall`: the class-conditional split-conformal threshold described next.

**Recall guarantee.** Let $s_{(1)} \le \dots \le s_{(n)}$ be the scores of the $n$ validation frauds and $\alpha = 1 - r^\ast$. The `conformal_recall` rule sets $t^\ast = s_{(k)}$ with $k = \lfloor \alpha (n + 1) \rfloor$, and $t^\ast = -\infty$ when $k = 0$ (Vovk et al., 2005; Angelopoulos and Bates, 2023). If the score of a test fraud is exchangeable with the validation fraud scores, its rank among the $n + 1$ values is uniform, which gives

$$
E\big[\mathrm{recall}_{test}\big] = P\big(s(X) \ge t^\ast \mid Y = 1\big) \ge 1 - \frac{k}{n + 1} \ge 1 - \alpha,
$$

with equality in the middle for continuous scores. The `target_recall` rule takes $s_{(j)}$ with $j = \lfloor \alpha n \rfloor + 1$; its expected test recall $1 - j/(n + 1)$ can fall below $r^\ast$ (for $n = 20$ and $r^\ast = 0.9$ it is $0.857$), because the validation frauds that set the threshold are also the ones that meet it. The guarantee is marginal over the validation draw: given the validation scores, the recall on a large test period follows $\mathrm{Beta}(n + 1 - k, k)$, whose 5% quantile the backtest reports as `recall_q05` next to the realised recall of each window. With few validation frauds the conformal threshold is low and raises many alerts, and with $n < 1/\alpha - 1$ it flags every transaction. Exchangeability fails under drift between validation and test periods, so the realised recall per backtest window is the empirical check of the assumption.

The unit-cost objective charges every missed fraud the same. In the amount-weighted alternative a missed fraud costs its amount $a_i$ and every alert, fraudulent or legitimate, costs a fixed review cost $c_R$:

$$
C_a(t) = \sum_{i \in FN(t)} a_i + c_R \, \big(TP(t) + FP(t)\big),
$$

normalised by $\min\big(\sum_{i : y_i = 1} a_i,\ c_R \, n\big)$. It is set by `evaluation.review_cost`; the default of 100 currency units is an assumption, not an estimate. Under this objective a threshold that catches the few large transfers can be preferred to one with higher recall on small frauds. The amount is used as the loss on the assumption that missed funds are not recovered. When transaction amounts are available, the training run reports the missed amount, the review spend, and $C_a$ at the chosen threshold for every strategy.

**Cost in training.** The rules above apply costs after training. Elkan (2001) shows that this suffices when costs depend only on the class, since the optimal decision then depends on the posterior alone. With amount-dependent costs the learner itself can be made cost-sensitive by cost-proportionate example weighting (Zadrozny et al., 2003): a fraud of amount $a_i$ receives weight proportional to $\min(a_i, a_{(q)})$, where $a_{(q)}$ is the $q$-quantile of the training fraud amounts (0.99 by default), and a legitimate transaction weight proportional to $c_R$. Weights are scaled to mean one and replace class rebalancing, which they already encode. The cap limits the influence of a few very large transfers. `fraud-detection cost-weighting` fits the configured model in both ways on the same folds: `threshold_only` (configured rebalancing, no weights) and `amount_weighted` (no rebalancing, cost weights). Both use the `amount_cost` threshold rule on validation and are scored once on test. The per-row test cost is $\ell_i = a_i \, y_i (1 - \hat{y}_i) + c_R \, \hat{y}_i$, so the difference in total cost between the arms is a sum of per-step differences, and its paired block bootstrap interval resamples those step sums. The share of replicates in which weighted training is not cheaper is reported alongside, because the cost difference is dominated by a few large frauds and its bootstrap distribution is skewed.

The test fold is then scored once at $t^\ast$. All strategies assume that the score distribution and prevalence of the test period resemble those of the validation period; drift moves the realised cost and recall away from their validation values.

**Cost curves.** The threshold is chosen for one fraud rate and one cost ratio, both of which are uncertain in operation. Following Drummond and Holte (2006), the operating condition is reduced to the probability cost $\mathrm{PC}(+) = p \, c_{FN} / \big(p \, c_{FN} + (1 - p) \, c_{FP}\big)$, and a classifier with error rates $\mathrm{FNR}$ and $\mathrm{FPR}$ has normalised expected cost

$$
\mathrm{NEC} = \mathrm{FNR} \cdot \mathrm{PC}(+) + \mathrm{FPR} \cdot \big(1 - \mathrm{PC}(+)\big),
$$

the expected cost per transaction divided by its largest possible value. The validation threshold is a straight line in $(\mathrm{PC}(+), \mathrm{NEC})$; the lower envelope of the lines of all test thresholds is the cost of the best threshold for each condition, chosen with the test labels, and the two trivial rules are the diagonals $\mathrm{PC}(+)$ and $1 - \mathrm{PC}(+)$. The training run draws these curves for the test fold, marks the condition given by the observed test fraud rate and the configured costs, and reports the NEC of the threshold and of the envelope at that condition, their difference, the areas under both curves (the mean NEC under a uniform $\mathrm{PC}(+)$), and the share of conditions in which the threshold beats both trivial rules. The difference at the observed condition is optimistic for the envelope, which uses the test labels. NEC is normalised by the worst classifier, whereas the reported `normalized_cost` is normalised by the better trivial policy; they differ by the factor $\min(\mathrm{PC}(+), 1 - \mathrm{PC}(+))$.

### Detection per fraud event

A PaySim theft consists of two rows: a transfer from the victim to a receiving account and a cash-out by that account in the same step. Row-level recall counts the two hops separately, so a model that flags the transfer of every event has a row recall of one half although every theft was caught. A fraudulent transfer and a fraudulent cash-out form one event when the destination of the transfer is the originator of the cash-out and both share a step; several such rows on one account and step are paired in row order, and any other fraudulent row is an event of its own. With $E$ the events that have a row in the fold, $R_e$ the rows of event $e$, $a_e$ its stolen amount (the total of its transfer rows, or of its cash-out rows when it has no transfer in the fold), and $D_e = \max_{i \in R_e} \hat{y}_i$,

$$
\mathrm{recall}_{event} = \frac{1}{|E|} \sum_{e \in E} D_e, \qquad
\mathrm{recall}_{amount} = \frac{\sum_{e \in E} a_e D_e}{\sum_{e \in E} a_e}.
$$

The training run reports both at $t^\ast$ on the test fold, together with the share of events flagged on each hop and the number of alerts on fraudulent rows per detected event, which is 1 when every detected event is flagged once and 2 when both hops are flagged. Only the first alert on an event changes whether the theft is caught, so the excess over 1 is review work without additional recovery. The pairing depends on the simulator's two-hop pattern. On a log without it, every fraudulent row is an event and the event metrics reduce to row metrics.

### Segment metrics

An aggregate metric can hide large differences between groups of transactions. The training run writes the decision metrics at $t^\ast$, with the size and the number of frauds of each cell, to `test_segments.csv` for four segmentations of the test fold: the transaction type; fixed amount bands with the 200,000 limit of the simulator's flag rule as one edge; account history, whether the originator and the destination had any earlier transaction in the log; and training overlap, whether the originator and the destination appear anywhere in the training fold. The last two use the same four levels (`none`, `orig_only`, `dest_only`, `both`) but answer different questions. Account history counts every earlier row, including validation and earlier test rows, and describes what the point-in-time features can see. Training overlap isolates the accounts the model was fitted on. A mule account that receives frauds on both sides of the fold boundary falls in `dest_only` or `both`, so a gap between those cells and `none` measures how much test performance rests on recognising accounts seen in training rather than the pattern of a theft. Ranking metrics are left undefined in cells with too few frauds, and the threshold is the one chosen for the whole fold, not a threshold per cell.

### Performance on new accounts

The training-overlap cells show a gap without its sampling error. The training run therefore reports a second split of the test fold (`fraud_detection.evaluation.new_accounts`). A test row is new when its destination appears nowhere in the training fold, as originator or destination, and seen otherwise, so the new rows are the `none` and `orig_only` cells together. Recall, precision, and PR-AUC at $t^\ast$ are computed in each group. A fraud event is new when the account that receives its transfer is new; the destination of the cash-out is a third account and does not decide the group. With $D_i$ the detection indicator of fraud $i$ and $G_i \in \{\mathrm{new}, \mathrm{seen}\}$ its group, the recall difference and its bootstrap replicate are

$$
\Delta = \frac{\sum_{i : G_i = \mathrm{new}} D_i}{n_{\mathrm{new}}} - \frac{\sum_{i : G_i = \mathrm{seen}} D_i}{n_{\mathrm{seen}}}, \qquad
\Delta^\ast = \frac{\sum_{i : G_i = \mathrm{new}} m_{\tau_i} D_i}{\sum_{i : G_i = \mathrm{new}} m_{\tau_i}} - \frac{\sum_{i : G_i = \mathrm{seen}} m_{\tau_i} D_i}{\sum_{i : G_i = \mathrm{seen}} m_{\tau_i}},
$$

where $m_b$ is the multiplicity of step $b$ in a resample of all test steps. Both groups use the same multiplicities, which keeps the dependence between rows of the same hour. Replicates in which a group holds no fraud are dropped, and the number of valid ones is reported. The same interval is computed over events. The results are written to `metrics.json` (`new_accounts`) and the run report.

Three points limit the reading of $\Delta$. Seen destinations differ from new ones in activity and history, so $\Delta$ describes the recall to expect on new accounts and is not the effect of having been in the training fold. The validation fold sets the threshold and feeds the point-in-time features of the test rows, so an account first seen there counts as new here although the features know it. When every fraud of both groups is detected, or none is, every replicate equals the estimate and the interval has zero width, which reflects the percentile method and not certainty. PR-AUC depends on prevalence and should be read against the prevalence reported for each group.

### Review capacity

A global threshold fixes the alert rate only on average; in a busy step it can raise more alerts than the review team can work. With `evaluation.review_capacity` set to a budget of $B$ alerts per step, the training run also evaluates the threshold rule capped at $k$ alerts per step. Let $r_i$ be the zero-based rank of transaction $i$ by decreasing score within its step $\tau_i$, with ties broken by row order. The capped rule is

$$
\hat{y}_i = \mathbf{1}\{s_i \ge t^\ast\} \, \mathbf{1}\{r_i < k\},
$$

and $k$ is the smallest minimiser of $C_{val}(k)$ over $k \in \{0, \dots, B\}$, so the budget is left partly unused when an extra alert per step costs more than it recovers. The test fold is scored once at $(t^\ast, k)$. The run reports, per fold, the mean number of alerts per step, the share of steps in which the threshold admits more than $k$ transactions (the steps where capacity binds), recall, precision, and normalised cost. The policy assumes that alerts are worked within their step and that unused capacity does not carry over. The budget is an operating assumption, not a quantity of the data.

The training run therefore also simulates a review queue on the test fold, in which alerts beyond the budget wait rather than being dropped. Every test transaction with $s_i \ge t^\ast$ joins a first-in, first-out queue at its arrival step $a_i$, ordered within a step by decreasing score, and in every step of the test period, including steps without arrivals, the team reviews up to $B$ alerts from the head of the queue after that step's arrivals have joined it. The review step $\rho_i$ gives the delay $d_i = \rho_i - a_i$; alerts still waiting after the last test step are unreviewed and their delays are censored there. The run reports the backlog $Q_\tau$ at the end of each step (mean and maximum), the mean and 90th percentile of the delay of reviewed alerts, the mean delay of reviewed frauds, the fraud amount waiting in the queue at the worst step, and the exposure

$$E = \sum_{i:\ y_i = 1,\ s_i \ge t^\ast} \mathrm{amount}_i \, d_i$$

in amount-steps. Unlike the capped rule, the queue changes when an alert is reviewed and not whether it is raised, so recall and precision at $t^\ast$ are those of the threshold rule; the cost of limited capacity appears as delay. A PaySim fraud moves its amount within its step, so $E$ measures how long a fraud stays unconfirmed, not money that could still be recovered by an earlier review.

**Capacity by hour of the day.** Review teams work in shifts, and PaySim traffic has a daily cycle, so a constant budget leaves reviewers idle at night while the queue grows during the day. A capacity profile (`fraud_detection.evaluation.capacity_profile`) assigns $B_h$ reviews to hour $h \in \{0, \dots, 23\}$, with $h(\tau) = (\tau - 1) \bmod 24$ as in the `hour_of_day` feature, under the same daily budget,

$$
\sum_{h=0}^{23} B_h = 24 B, \qquad B_h \propto w_h,
$$

with the $B_h$ rounded by the largest remainder so that the daily total is exact. With `evaluation.review_capacity_profile: alert_matched`, the weights $w_h$ are the shares of validation alerts raised in each hour; 24 non-negative numbers give an operator profile instead. The training run evaluates the profile in both settings of the flat budget, the capped rule with $B_{h(\tau)}$ alerts in step $\tau$ and the review queue with $B_{h(\tau)}$ reviews in step $\tau$, and writes recall, backlog, and review delay next to those of the flat budget to `metrics.json` and the run report. The threshold and the daily budget are held fixed, so differences come from the timing of capacity alone. The alert-matched profile assumes that the daily cycle of alerts is the same in the validation and test periods, and the profile comparison assumes that every review takes the same time.

**Unequal review times.** An alert on a large transfer may take longer to clear than one on a small cash-out. With $w_i$ the review time of alert $i$ in standard reviews and $B$ the review work done per step, let $A_\tau$ be the work of all alerts that have arrived up to step $\tau$. The work done up to $\tau$ is

$$
S_\tau = \min(S_{\tau - 1} + B, \; A_\tau),
$$

and alert $i$ is reviewed at the first step where $S_\tau$ reaches the total work of the alerts up to and including $i$ in queue order, so a review may span several steps. With $w_i = 1$ this is the queue above. The comparison (`fraud_detection.evaluation.review_times`) uses

$$
w_i = \frac{m_{c(i)}}{\bar{m}} \, \varepsilon_i, \qquad \log \varepsilon_i \sim N\left(-\tfrac{\sigma^2}{2}, \sigma^2\right), \qquad \sigma^2 = \log(1 + v^2),
$$

with $m_c$ the relative review time of transaction type $c$ (`evaluation.review_time_by_type`), $\bar{m}$ its mean over the alerts, and $v$ the coefficient of variation of the random factor (`evaluation.review_time_cv`), for which $\mathbb{E}[\varepsilon_i] = 1$. The expected work is therefore the number of alerts under every setting, and a difference from the equal-time queue comes from the spread and the order of the review times. Queueing theory gives the expected direction: in the stationary M/G/1 queue with utilisation $\rho < 1$ and mean review time $1 / B$, the mean wait before service is

$$
\frac{\rho}{B (1 - \rho)} \cdot \frac{1 + v^2}{2}
$$

(Kleinrock, 1975), so it grows with the variance of the review time and grows faster when the team is close to full load. The simulation does not need the stationarity and Poisson arrivals of that formula, which PaySim alerts do not satisfy. The run reports the backlog and the review delay under equal, type-dependent, and random times, the last as means over `evaluation.review_time_draws` draws with the central range over draws for the maximum backlog and the mean delay. That range holds the alerts fixed and describes the review times alone. This comparison treats the team as one server of rate $B$. The durations are assumed independent of the label given the type; $m_c$ and $v$ are operating assumptions, since PaySim records no reviews.

**Several reviewers.** With $c$ reviewers who share the budget equally (`evaluation.review_team_sizes`, `fraud_detection.evaluation.review_team`), each works at rate $B / c$, so the rate of the team is unchanged. Let $C_\tau = \sum_{\tau' \le \tau} B_{\tau'}$ be the work the team can do up to step $\tau$. On this clock alert $i$ is released at $C_{a_i - 1}$, it is taken in queue order by the first reviewer who is free, at time $u_i$, and it occupies that reviewer until $u_i + c \, w_i$. Its review step is

$$
\rho_i = \min\{\tau : C_\tau \ge u_i + c \, w_i\},
$$

which reduces to the single server for $c = 1$. Two effects oppose each other. One reviewer does the whole of a review, so it takes $c$ times as long as with the single server, and part of the team is idle when fewer than $c$ alerts are open. On the other hand, a long review occupies one reviewer while the others continue with the queue. The single server has the shorter time from arrival to decision when review times vary little, and several slower servers can have the shorter one when they vary strongly (Harchol-Balter, 2013). All team sizes are simulated on the same draws of $\varepsilon$, and the run reports the paired difference in mean delay from the single server with its central range over draws. That delay covers every alert, censored at the last step for unreviewed ones, so that all sizes are compared on the same alerts. Delays are counted in whole steps, so a team with $c > B$ has a delay of at least one step for every review of standard length or longer, which is partly an effect of the hourly resolution. The model assumes identical reviewers and no handover of a review between them.

**Order of review.** First in, first out is one way to work a queue. The training run repeats the queue with two priority rules (`fraud_detection.evaluation.review_order`): the waiting alert of highest score first, and the one of highest expected loss $v_i = p_i \, \mathrm{amount}_i$ first, with $p_i$ the test score after Platt calibration on validation. Ties are worked in order of arrival. An order that depends only on scores and amounts fixes the delays before the labels are known, so if $p_i = P(y_i = 1 \mid s_i, \mathrm{amount}_i)$, the expected exposure is

$$
\mathbb{E}[E] = \sum_{i:\ s_i \ge t^\ast} v_i \, d_i = \sum_{\tau < \tau_{max}} \; \sum_{i \in W_\tau} v_i,
$$

with $W_\tau$ the alerts waiting at the end of step $\tau$ and $\tau_{max}$ the last test step, at which the delays are censored. With equal review times, an exchange argument shows that working the highest $v_i$ first minimises the inner sum at the end of every step, and hence $\mathbb{E}[E]$, for any arrival pattern and capacity profile; this is the unit-time case of weighted completion-time scheduling (Smith, 1956). The tests compare the rule with every other order on small random queues. Three points limit its use. The property concerns the expectation, so another order can have a lower realised exposure on one test fold. Calibration on the score alone gives $P(y_i = 1 \mid s_i)$, which equals the required probability only if the amount adds no information to the score. With unequal review times the rule ignores $w_i$ and is no longer optimal.

When `evaluation.review_time_by_type` is set, every order is therefore simulated with the expected review times $w_i = m_{c(i)} / \bar{m}$, and a further rule ranks by the loss rate $v_i / w_i$, the expected loss removed from the queue per unit of review work. The rule minimises the weighted completion time when all alerts are present at the start (Smith, 1956), and the mean weighted wait of a stationary queue with Poisson arrivals and alert classes (Cox and Smith, 1961). For the arrivals of a given log it is a heuristic, because a review in progress is not interrupted and can hold back a heavier alert that arrives later. Without type-dependent times the two rules coincide and only the expected-loss order is reported. The random factor $\varepsilon_i$ is left out of this comparison.

The run reports, per order, the mean delay of all alerted frauds (censored for unreviewed ones), the number and amount of unreviewed frauds, the maximum fraud amount waiting, the exposure $E$ and its ratio to that of the first-in, first-out order, and the mean and maximum delay of all alerts. The maximum delay matters because a priority rule sets no bound on the waiting time of a low-priority alert.

**Bounded waiting.** The expected-loss order can be given such a bound (`evaluation.review_max_waits`, `fraud_detection.evaluation.bounded_waiting`). Under a maximum wait $g$, an alert whose review has not started by the end of step $a_i + g$ is overdue, and overdue alerts are reviewed before all others, in order of arrival. $g = \infty$ is the expected-loss order, and $g = 0$ works the alerts of earlier steps first in, first out and orders only the new alerts of a step by expected loss. For equal review times, one server, and a constant budget $B$, let $Q$ be the backlog at the end of step $a_i$, which does not depend on the order. From step $a_i + g + 1$ on, only alerts that arrived no later than $i$ are ahead of it, and at most $Q$ of them remain, so

$$
d_i(g) \le g + \lceil Q / B \rceil, \qquad \max_i d_i(g) \le g + \max_i d_i(\mathrm{FIFO}),
$$

where $\lceil Q / B \rceil$ is the first-in, first-out delay of the last alert of step $a_i$. The bound is not exact for unequal review times or an hour-of-day profile. The run reports the exposure and the maximum delay for every $g$ next to the two limiting orders, so that the exposure given up for the bound can be read from one table.

**Threshold chosen with its queue.** The threshold $t^\ast$ ignores that every additional alert delays the alerts behind it. With `evaluation.review_delay_cost` $\lambda$, the cost of one unit of fraud amount left unconfirmed for one step, the training run also computes (`fraud_detection.evaluation.queue_threshold`)

$$
t^\ast_Q = \arg\min_t \; J(t), \qquad J(t) = c_{FN} \, FN(t) + c_{FP} \, FP(t) + \lambda \, E(t),
$$

on validation, with the exposure $E(t)$ taken from a simulation of the review queue at threshold $t$, once in order of arrival and once by expected loss. The search is exact. First, with equal review times and an order given by a fixed ranking, adding an alert to the queue leaves, at any time, the same alerts waiting plus at most one, so no other alert is reviewed earlier. Lowering $t$ between two fraud scores adds legitimate alerts only and lowers neither the misclassification cost nor $E$, so only the fraud scores and $t = \infty$ are candidates. Second, $E \ge 0$, so candidates are visited by increasing misclassification cost and the search stops when that cost alone exceeds the best $J$ found. The tests compare the result with a simulation at every distinct score. Both thresholds are evaluated on the test fold under the same order and budget, with the misclassification cost, the delay cost $\lambda E$, and their sum.

The scale of $\lambda$ decides the result. A fraud of amount $a$ that waits $d$ steps costs as much as a missed fraud when $\lambda a d = c_{FN}$; beyond that point $J$ prefers to miss the fraud, since a missed fraud has no delay in $E$. The default $\lambda = 10^{-6}$, under which an amount of $10^6$ waiting 25 steps equals $c_{FN} = 25$, is an assumption. The comparison uses the misclassification costs whatever `evaluation.threshold_strategy` selects, equal review times, and one server, and it assumes that the alert volume of the validation period carries over to the test period.

**Sensitivity to the delay cost and the budget.** Neither $\lambda$ nor the budget $B$ is a property of the data. With `evaluation.review_delay_cost_grid` or `evaluation.review_capacity_grid`, the training run recomputes $t^\ast_Q$ for every pair $(\lambda, B)$ of the grid, the configured values included (`fraud_detection.evaluation.queue_sensitivity`), and reports per cell the threshold, recall, and both cost terms on validation and test, with the change from $t^\ast$. On validation three properties hold by construction: $t^\ast_Q$ does not decrease with $\lambda$, since adding the optimality conditions at $\lambda_1 < \lambda_2$ gives $E(t_{\lambda_2}) \le E(t_{\lambda_1})$ and the exposure does not increase with the threshold; the minimum of $J$ does not decrease with $\lambda$; and it does not increase with $B$, because a larger budget reviews no alert later. None of them carries over to the test fold, where the thresholds are fixed. A test cost below that of $t^\ast$ over the whole grid indicates that the gain does not depend on the assumed $\lambda$ and $B$, and a change of sign shows where it does.

**Joint review policy.** An order that confirms large frauds early lowers the exposure at every threshold and so makes a lower threshold affordable, which the choices above, made one at a time, cannot exploit. A policy $\pi = (t, v, g)$ fixes the threshold, the review order $v$ (arrival, score, or expected loss), and the maximum wait $g$ of `evaluation.review_max_waits` ($g = \infty$ for no bound). The training run chooses (`fraud_detection.evaluation.joint_policy`)

$$
\pi^\ast = \arg\min_\pi \; c_{FN} \, FN(t) + c_{FP} \, FP(t) + \lambda \, E(t, v, g)
$$

on validation, with the exact threshold search of $t^\ast_Q$ for every pair $(v, g)$, so the minimum is exact over all thresholds and the listed orders and waits. Ties go to the arrival order and to no bound. The best policy under each pair is reported, so the price of a maximum wait, which is usually set for a service commitment rather than for $J$, can be read off. With calibrated expected losses and equal review times, the unbounded expected-loss order has the lowest expected exposure at any threshold, so a finite $g$ can win only through the realised labels of the validation fold or through miscalibration. On the test fold, $\pi^\ast$ is compared with the reference that sets each part alone, $t^\ast$ worked first in, first out. The cost of a policy is the sum over steps of $\kappa_\tau(\pi)$, the misclassification cost of the rows that arrive in step $\tau$ plus $\lambda$ times the amount and delay of their alerted frauds, and the difference $\sum_\tau [\kappa_\tau(\pi^\ast) - \kappa_\tau(\pi_0)]$ receives a circular block bootstrap interval with blocks of 24 steps, since a backlog carries over between steps and alerts follow the hour of the day (Kunsch, 1989). The delays are those of the observed queues and both policies stay fixed, so the interval leaves out the variation of the choice on validation, and the few days of a PaySim test period give few independent blocks.

### Stability over time

A single chronological split gives one test period. The rolling-origin backtest (`fraud-detection backtest`, Tashman, 2000) repeats the protocol at $K$ successive origins. The last $K h$ steps are cut into consecutive test windows of $h$ steps; for the window starting at step $o_k$, validation covers $[o_k - v, o_k - 1]$ and training every earlier step, so the training period expands with $k$. In each window the model is refitted, the threshold is chosen on validation, and the test window is scored once. The command reports PR-AUC, recall, precision, and normalised cost per window, and their mean, standard deviation, and range over windows. Successive windows share most of their training data, so the per-window values are not independent and their standard deviation is not a standard error. Windows whose training or validation period lacks fraud are reported as skipped. Because PaySim activity is concentrated in the first part of the month, late windows hold few transactions.

### Retraining cadence

The backtest refits for every test window, which shows the performance of a model that is always current. A deployed model is refitted on a schedule and ages between refits. The retraining simulation (`fraud-detection retraining`) takes the last $H$ steps of the log as the horizon, cuts it into windows of $w$ steps, and compares policies that refit every $r$ steps, at origins $o_j = \tau_H + j r$, with a static model fitted once at $\tau_H$ ($r = 0$). A refit at origin $o$ trains on $[\tau_0, o - v - 1]$, chooses the threshold on $[o - v, o - 1]$, and scores every window until the next refit; $r$ is a multiple of $w$, so each window is scored by one model. A refit whose training or validation period lacks fraud keeps the model in force. Per window the simulation reports PR-AUC, recall, precision, and cost at the model's own threshold, and per policy it pools the confusion counts over the horizon into total cost, recall, and precision, with the cost difference to the static policy. With a label delay of $d$ steps (`--label-delay`), only labels before $o - d$ have matured at a refit, so the training and validation periods move back to $[\tau_0, o - d - v - 1]$ and $[o - d - v, o - d - 1]$, and the rows of the last $d$ steps are left out, as in the `drop` treatment of the label-delay experiment below. The labelled data of the model in force then end between $d$ and $d + r$ steps before the step being scored, instead of between $0$ and $r$. A drift-triggered policy (cadence $-1$) refits only when the monitoring of the model in force raises an alarm. Its reference series is the per-step mean score of that model on its own validation period, followed by the per-step mean scores of the windows it has scored since its origin; the two-sided Page-Hinkley test of the drift command (allowance $\delta$, threshold $\lambda$, in reference standard deviations) runs on this series after every window, and an alarm schedules a refit at the start of the next window. The mean score needs no labels, so the trigger is available when the window is scored, while the refit is subject to the same label delay $d$ as the scheduled policies. The comparison with the scheduled cadences is on total cost and on the number of refits. Because the mean score moves with the fraud rate as well as with the feature distribution, an alarm does not distinguish prior shift from covariate shift, and a refit triggered by a rise in fraud may not be needed. The thirty-day PaySim log allows only a few refits, and its fraud mechanism does not change over the month, so the simulation measures the effect of threshold and model variance between refits more than adaptation to new fraud patterns.

With $c^r_\tau$ the cost of policy $r$ in step $\tau$ and $c^0_\tau$ that of the static model, the cost difference and its bootstrap replicates are

$$
D_r = \sum_{\tau = \tau_H}^{\tau_{max}} (c^r_\tau - c^0_\tau), \qquad
D^\ast_r = \sum_{\tau = \tau_H}^{\tau_{max}} m_\tau (c^r_\tau - c^0_\tau),
$$

with multiplicities $m_\tau$ of the $H$ steps drawn as in the sampling-uncertainty section and shared by all policies, so the variation common to two policies cancels. The summary reports the percentile interval of $D_r$ and the share of replicates with $D^\ast_r \ge 0$, in which the policy is not cheaper than the static model. The interval is conditional on the fitted models, their thresholds, and the refit times. A different training sample would give other models, and an alarm could fall in another window, so the interval understates the uncertainty about the policy itself. It is not adjusted for the number of policies compared.

### Label delay

Fraud labels arrive after a chargeback or an investigation, so at retraining time the latest transactions have no confirmed label. The experiment (`fraud-detection label-delay`) withholds the labels of the last $d$ training steps, $[T_{train} - d + 1, T_{train}]$, refits the model, and reports the test PR-AUC difference $\Delta(d) = \mathrm{AP}(d) - \mathrm{AP}(0)$. Three treatments of the unlabelled rows are compared: `drop` trains on matured labels only, `as_legitimate` keeps the rows with label 0, so their frauds become label noise, and `pu_weighted` applies a positive-unlabelled correction.

The correction follows Elkan and Noto (2008). Let $s = 1$ mark a fraud whose label has matured, so the `as_legitimate` labels are the observed $s$. If matured frauds are a random sample of all frauds, the label frequency $c = P(s = 1 \mid y = 1)$ does not depend on $x$, and

$$
P(s = 1 \mid x) = c \, P(y = 1 \mid x).
$$

A first model $g(x)$ of $P(s = 1 \mid x)$ is fitted on the observed labels without rebalancing, and $c$ is estimated by the mean of $g$ over the validation frauds, their estimator $e_1$. Because a pending row is fraudulent with probability $P(y = 1 \mid x)$, each pending row enters the training fold twice: as a fraud with weight $w(x) = \min\{g(x)/\hat{c}, 1\}$ and as legitimate with weight $1 - w(x)$. Matured rows keep their label and unit weight. Row weights do not survive undersampling or SMOTE, so this arm uses class weighting at the configured ratio, computed on the weighted class totals; with `resampling.method` set to `class_weight` or `none`, the three arms differ only in the treatment. The estimate $e_1$ equals $c$ only when $g$ is calibrated and the classes do not overlap. Otherwise $E[g(x) \mid y = 1] = c \, E[P(y = 1 \mid x) \mid y = 1] < c$, so $\hat{c}$ is biased downward and the pending rows receive too much fraud weight. The table reports $\hat{c}$ next to the counts of matured and hidden frauds, whose ratio is the realised $c$ in an experiment where the labels are only withheld. Selection by time satisfies the random-sample assumption only if the fraud mechanism does not change over the training period.

Validation and test labels are kept, which isolates the effect on the training data; in production the validation period would be delayed as well. Point-in-time features depend on transactions, not labels, and are not rebuilt. With `evaluation.bootstrap_resamples` above zero, $\Delta(d)$ receives a paired block bootstrap interval over test steps.

### Fraud rate of an unlabelled period

Labels of the period being scored are not available at scoring time, but the volume of fraud it contains matters for staffing and for reading drift. Under prior shift, $p(x \mid y)$ is unchanged and only the prior moves from $\pi_s$ on a labelled source period to an unknown $\pi_t$. The training run fits a Platt calibrator on the validation fold, so that the calibrated test scores $p_i$ are posteriors under $\pi_s$, the validation fraud rate, and estimates $\pi_t$ with the EM procedure of Saerens et al. (2002):

$$
p_i(\pi) = \frac{(\pi / \pi_s) \, p_i}{(\pi / \pi_s) \, p_i + ((1 - \pi) / (1 - \pi_s)) \, (1 - p_i)}, \qquad \pi^{(m + 1)} = \frac{1}{n} \sum_{i=1}^{n} p_i\bigl(\pi^{(m)}\bigr),
$$

starting from $\pi^{(0)} = \pi_s$. The mean calibrated score $\bar{p}$, which is the first EM step, is reported as the reference estimate, and both are compared with the observed test fraud rate in `metrics.json` (`prior_shift`) and in the run report. The estimate is unbiased only if the calibration holds on validation and the class-conditional densities do not change; a new fraud pattern violates the second assumption, and the gap between the EM estimate and the observed rate then measures more than sampling error.

**Threshold under the estimated rate.** The cost-optimal threshold depends on the fraud rate: on calibrated posteriors under a rate $\pi$, the expected unit cost is minimised by flagging when $p_i(\pi) \ge c_{FP} / (c_{FP} + c_{FN})$ (Elkan, 2001). A threshold fixed on validation is therefore too high when the rate rises and too low when it falls. The training run writes `threshold_adaptation.csv`, which scores the test fold once with four rules: the empirical validation threshold; the Bayes rule at $\pi_s$, which differs from the first only through calibration error and the variance of the empirical threshold; the Bayes rule at the EM estimate $\hat\pi_t$, the adaptive rule that needs no test labels; and the Bayes rule at the observed test rate, a reference that requires labels and is not available in operation. Each row gives recall, precision, unit cost, and the relative change in cost against the validation threshold. The adaptive rule inherits both assumptions of the EM estimate. When the calibration of the validation fold does not carry over, the Bayes rules can be worse than the empirical threshold even at the correct rate, which the second and fourth rows show.

### Calibration

Platt scaling (Platt, 1999) and isotonic regression (Zadrozny and Elkan, 2002) are fitted on held-out scores. Calibration is assessed with the Brier score (Brier, 1950), its skill relative to the constant prediction $\pi$, and reliability curves.

### Sampling uncertainty

The test period holds a few days of transactions and a limited number of frauds, so test metrics are reported with block bootstrap intervals (`fraud_detection.evaluation.uncertainty`). Rows of the same step are not exchangeable: the transfer and the cash-out of one fraud event share a step, and activity varies by hour. Whole steps are therefore resampled with replacement (Kunsch, 1989). A replicate assigns each of the $B$ steps a multiplicity $m_b$ with $\sum_b m_b = B$, and every row of step $b$ receives weight $m_b$. Average precision is computed with these weights over scores sorted once, and recall, precision, and normalised cost at $t^\ast$ from per-step confusion counts, so a replicate costs $O(n)$. The interval is the percentile interval $[\hat{\theta}^\ast_{(\alpha/2)}, \hat{\theta}^\ast_{(1-\alpha/2)}]$ of the replicates (Efron and Tibshirani, 1993). Replicates in which a metric is undefined (no fraud, or nothing flagged) are dropped and counted.

The training run writes these intervals for its test fold to `test_intervals.csv`, together with the PSI and KS statistics of every feature and of the score between the validation and test folds (`validation_test_drift.csv`), which show how far the conditions under which the threshold was chosen differ from those under which it is evaluated. It also saves the test precision-recall curve, with the operating point at the validation threshold, and the test reliability diagram under `figures/`; `fraud-detection report` collects these files into one Markdown document. The threshold is held at the value chosen on validation, so the intervals reflect test-period sampling only. They do not include the variation of the threshold choice or of model fitting, and they assume that dependence between steps is weak compared with dependence within a step.

**Uncertainty of the threshold choice.** The threshold is an estimate from a validation period with few frauds. The training run repeats the choice on resamples of the validation steps (`fraud_detection.evaluation.threshold_uncertainty`): the configured strategy is applied to the validation fold with weights $m_b$, which gives a threshold $t^\ast_r$ per replicate, and each test metric $\theta(t, m)$, with $m$ the multiplicities of the test steps, is computed under three sources of variation,

$$
\theta(t^\ast_r, \mathbf{1}) \ \text{(validation)}, \qquad
\theta(t^\ast, m_r) \ \text{(test)}, \qquad
\theta(t^\ast_r, m_r) \ \text{(both)}.
$$

The two folds are resampled independently because they cover disjoint periods, and the second case repeats the fixed-threshold intervals above. The intervals are written to `threshold_uncertainty.csv` and the run report. A `both` interval much wider than the `test` interval means that the validation period is too short to fix the operating point, so a difference in decision metrics between two runs may come from their thresholds alone. Replicates whose validation resample has no fraud are dropped and counted. The `cost` and `amount_cost` thresholds minimise a step function, the setting in which estimators converge at a slower rate than $n^{-1/2}$ (Kim and Pollard, 1990) and the standard bootstrap is in general not consistent (Abrevaya and Huang, 2005). For these strategies the intervals describe how far the choice moves between resamples and carry no coverage guarantee. The model is held fixed, including its number of boosting rounds, which was also chosen on the validation fold.

### Model comparison

All candidates are fitted on the same folds with the same protocol and sorted by validation PR-AUC. Test columns are reported for information and are not used to select a model.

Each candidate is also compared with the selected model $A$ (the first row) by a paired block bootstrap of the test difference $\Delta = \mathrm{AP}_A - \mathrm{AP}_B$: the same step multiplicities are applied to both score vectors in every replicate, which removes the sampling variation the two models share. The table reports $\Delta$, its percentile interval, and the share of replicates with $\Delta^\ast \le 0$. An interval that contains zero means the test period cannot distinguish the two models, whatever their validation ranking. The number of replicates and the confidence level are set by `evaluation.bootstrap_resamples` and `evaluation.confidence_level`.

### Champion-challenger

A retrained or retuned model is compared with the one in use on the test rows both were scored on. Every training run writes the step, label, score, and alert decision of each test row to `test_scores.csv`, and `fraud-detection compare-runs` joins two runs after checking that they share the data digest, the rows, the steps, and the labels. With $n_{10}$ rows classified correctly by the champion only and $n_{01}$ by the challenger only, the exact McNemar test (McNemar, 1947) refers $n_{01}$ to $\mathrm{Bin}(n_{01} + n_{10}, 1/2)$, the paired test recommended by Dietterich (1998) for two classifiers evaluated once on the same test set. Because the test counts a missed fraud and a false alert alike, the discordant rows are also split into frauds caught by one run only and false alerts raised by one run only. The ranking comparison is the paired block bootstrap of $\mathrm{AP}_{challenger} - \mathrm{AP}_{champion}$ described above. The McNemar test assumes independent rows; within-step dependence makes its p-value optimistic, and the bootstrap interval is the primary evidence.

### Recall estimated from an audit sample

Every metric above uses the labels of all test rows. In operation, labels come from reviewed alerts, so the frauds among the $N$ unflagged transactions are not observed and recall cannot be computed from reviewed cases. A random audit of the unflagged rows gives a design-based estimate (`fraud_detection.evaluation.audit_sampling`). The unflagged rows are divided into $H$ strata by score quantile, and a simple random sample of $n_h$ rows is drawn without replacement from the $N_h$ rows of stratum $h$. With $\bar{y}_h$ and $s_h^2$ the fraud rate and sample variance of the audited labels of stratum $h$, the estimated number of missed frauds and its variance are

$$
\hat{T} = \sum_{h=1}^{H} N_h \bar{y}_h, \qquad
\widehat{\mathrm{Var}}(\hat{T}) = \sum_{h=1}^{H} N_h^2 \Bigl(1 - \frac{n_h}{N_h}\Bigr) \frac{s_h^2}{n_h}
$$

(Horvitz and Thompson, 1952; Cochran, 1977). With $F_A$ the frauds confirmed among the alerts, recall is estimated by $\hat{R} = F_A / (F_A + \hat{T})$. Because $R$ decreases in $T$, the normal interval of $T$ maps to an interval of $R$ by evaluating $\hat{R}$ at its endpoints, and the lower end of the interval of $T$ is raised to the number of frauds the audit found, which is a certain lower bound. The estimator is unbiased under any allocation of the $n_h$. The allocation affects only the variance, and the default is the Neyman allocation $n_h \propto N_h S_h$ (Neyman, 1934), with $S_h$ anticipated from the mean score of the stratum, since missed frauds concentrate just below the threshold. Every stratum receives at least two rows so that $s_h^2$ is defined.

With `evaluation.audit_sample_size` set, the training run draws a seeded audit of the unflagged test rows at $t^\ast$ and writes the estimated recall, its interval, the audited frauds, and the recall observed from the full test labels to `metrics.json` and the run report. The comparison of the two recalls checks the estimator on a period whose labels are known; in operation only the estimate exists. The normal interval is a large-sample approximation that is poor when the audit finds few frauds; with none found, $\widehat{\mathrm{se}} = 0$ and the interval collapses to the point estimate, which is why the audited fraud count is always reported. The audit size is an assumed budget, and reviews and audits are assumed to return the true label.

**Planning the audit size.** The same variance gives the audit size needed for a target precision (Cochran, 1977, sec. 5.9). With an anticipated fraud rate $p_h$ in stratum $h$, $S_h^2 = N_h p_h (1 - p_h) / (N_h - 1)$, and a target variance $V$ of $\hat{T}$, the total sizes under Neyman and proportional allocation are

$$
n_{\mathrm{Neyman}} = \frac{\bigl(\sum_h N_h S_h\bigr)^2}{V + \sum_h N_h S_h^2}, \qquad
n_{\mathrm{prop}} = \frac{N \sum_h N_h S_h^2}{V + \sum_h N_h S_h^2}.
$$

A target half-width $e$ of the recall interval is converted to $V$ by the delta method. Since $|\partial R / \partial T| = F_A / (F_A + T)^2$, the condition $z \, \mathrm{se}(\hat{R}) \le e$ holds to first order when

$$
\mathrm{se}(\hat{T}) \le \frac{e \, (F_A + T)^2}{z \, F_A}.
$$

With `evaluation.audit_target_half_width` set, the audit of the training run serves as a pilot: $T$ is its estimate $\hat{T}$, $F_A$ the confirmed alerts, and $p_h = (x_h + 1/2)/(n_h + 1)$ for $x_h$ frauds among the $n_h$ audited rows of stratum $h$, so that a stratum in which the pilot found no fraud is not planned with zero variance. The planned size, rounded up and at least two rows per stratum, is reported as `planned_audit_size` next to the estimate. The plan inherits the approximations of the interval it targets: the delta method is first order in $\hat{T}$, the normal interval is poor when few frauds are expected in the audit, and the pilot rates come from one period, so the plan holds for a later period only if its missed-fraud rate per stratum is similar.

### Selective labels

A model retrained on reviewed alerts learns from a sample selected by its predecessor: frauds that the incumbent missed stay unlabelled, and labelling them legitimate teaches the next model to miss them too (Lakkaraju et al., 2017). The feedback-loop experiment (`fraud-detection feedback-loop`) cuts the training fold at a step $\tau_c$, chosen so that a share of the training rows (`--labelling-share`, 0.4 by default) falls after it, into a historic period whose labels are all known and a labelling period. An incumbent fitted on the historic period scores the labelling period at a threshold chosen on validation, and its alerts $A$ are reviewed. A stratified audit, as above, labels $n_h$ of the $N_h$ unflagged rows of stratum $h$. The model is then refitted on the historic period plus rows of the labelling period under four treatments:

| Treatment | Rows of the labelling period | Labels | Row weight |
|---|---|---|---|
| `reviewed_only` | alerts | reviewed | 1 |
| `unreviewed_negative` | all | reviewed for alerts, 0 otherwise | 1 |
| `reviewed_plus_audit` | alerts and audited rows | reviewed or audited | 1 for alerts, $N_h / n_h$ for audited rows |
| `full_labels` | all | true | 1 |

The design weights make the weighted labelling period an unbiased estimate of the full one, so `reviewed_plus_audit` targets the loss that `full_labels` minimises, at the price of a higher variance. `unreviewed_negative` is the usual practice when no audit exists, and `full_labels` is a reference that an operating system cannot observe. All treatments share the model family, hyperparameters, and seed, and are trained without rebalancing, so that the design weights are the only row weights. The validation and test folds keep their full labels: each refit chooses its threshold on validation and is scored once on test. The command reports test PR-AUC, recall, precision, and cost per treatment and, with `evaluation.bootstrap_resamples` above zero, a paired block bootstrap interval of the difference of each treatment from `full_labels`, both for PR-AUC and for the total cost at each refit's own threshold.

The experiment covers one labelling period. A deployed loop compounds the selection over successive retrainings, which a single period does not show. It also assumes that review and audit return the true label and that the incumbent's threshold is the one in force during the period.

### Evasion stress tests

Fraudsters adapt to the rules that block them (Dalvi et al., 2004). Four simple strategies are applied to the fraudulent rows of the raw test log by `fraud-detection evasion` (`fraud_detection.evaluation.evasion`). The model and threshold are fitted on the unedited training and validation folds, every point-in-time feature is rebuilt on the edited log, and the edited test fold is scored at the fixed threshold. The model is not refitted, so the result measures how far the current detector degrades before any label of the new behaviour is available.

**Amount splitting.** Each fraudulent transfer of amount $a$ in the test fold is replaced by

$$
k = \max\bigl(m, \lceil a / c \rceil\bigr)
$$

transfers in the same step, between the same accounts, of amount $a / k$ each (rounded down to cents, the last part taking the remainder); without a cap $c$, $k = m$. This is the structuring pattern of anti-money-laundering practice, and with $c = 200{,}000$ it also moves every part below the limit of the simulator's own flag rule and across the edges of the amount bins. The balance columns of the parts are interpolated linearly in the cumulative amount, so a consistent ledger stays consistent and the zero destination balances that PaySim records for fraudulent transfers stay zero. The cash-out of the receiving account is unchanged.

**Spread splitting.** The $k$ parts of a transfer split as above are placed on $s' = \min(s, k)$ consecutive steps ending at the step $\tau$ of the transfer, part $j \in \{0, \dots, k - 1\}$ on step $\tau - s' + 1 + \lfloor j s' / k \rfloor$, so every step carries at least one part and the paired cash-out still follows the full inflow. Parts that would precede the first test step are placed on it, and the number of transfers so compressed is reported. With $s = 1$ the edit equals amount splitting. Unlike a split within one step, parts on earlier steps are visible to the point-in-time features of the later parts and of the cash-out, so the edit tests whether those features recognise a burst of small transfers to one account.

**Delayed cash-out.** The cash-out paired with each fraudulent test transfer is moved from step $\tau$ to $\min(\tau + d, T)$, with $T$ the last test step, so that no event leaves the test fold; the number of cash-outs placed on $T$ is reported per $d$. In PaySim both hops share a step and, by the strict inequality of the point-in-time features, a cash-out cannot see the transfer that funded it. For $d \ge 1$ the inflow becomes visible (`orig_prior_transfer_inflows`, the originator aggregates), so this strategy can raise the cash-out recall as well as lower it, and the experiment measures which effect dominates for a given model.

**Spread splitting with a delayed cash-out.** The two edits act on different rows and can be applied together: the cash-outs paired with the fraudulent test transfers are first moved to $\min(\tau + d, T)$, and the transfers are then split into $k$ parts on $s$ consecutive steps ending at $\tau$ (`fraud-detection evasion --strategy spread-and-delay`). The inflow of an event then spans the steps $\tau - s' + 1, \dots, \tau$ and its outflow follows at $\tau + d$, which is closer to a mule that collects several payments before withdrawing. Event recall is reported per $(m, s, d)$, and the settings $d = 0$ and $m = 1$ (without a cap) reproduce spread splitting and the delayed cash-out, which the tests check. The number of edits that did not take full effect (transfers compressed at the first test step plus cash-outs placed on $T$) is reported per setting. The combination asks whether a feature that recognises one edit still does when the other is applied: with $d \ge 1$ every part precedes the cash-out and is visible to its network features (`orig_prior_transfer_inflows`), while spreading lowers the amount of each part and makes the earlier parts visible to the window counts of the later ones (`dest_window_transfer_count`).

**Mule chain.** Each fraudulent test transfer from a victim $V$ to the receiving account $M$ is replaced by $k + 1$ transfers of the same amount in the same step, $V \to I_1 \to \dots \to I_k \to M$, through $k$ intermediate accounts that appear nowhere else in the log (`fraud-detection evasion --strategy mule-chain`, `fraud_detection.evaluation.evasion.route_through_mules`). The first hop keeps the victim's balance columns and the last hop keeps those of $M$, so the ledger seen at both ends is unchanged, and each intermediate account receives the amount from a zero balance and sends all of it on. Every hop is labelled fraudulent and belongs to the event of the transfer it replaces; the cash-out of $M$ is unchanged, and $k = 0$ leaves the log unchanged. The intermediate accounts have no history, and by the strict inequality of the point-in-time features a hop cannot see the other hops of its step, so the test measures how far detection rests on the direct link between the victim and the account that cashes out. With `--steps` $s$, the $k + 1$ hops are placed on $s' = \min(s, k + 1)$ consecutive steps ending at the step $\tau$ of the transfer, hop $j$ on step $\tau - s' + 1 + \lfloor j s' / (k + 1) \rfloor$ as for spread splitting, so the last hop and the cash-out stay at $\tau$; hops that would precede the first test step are placed on it and counted. Each intermediate account then receives the funds before it sends them on, and the point-in-time features of its outgoing hop see the inflow (`orig_prior_transfer_inflows`), which a chain within one step hides. Event recall is reported per $(k, s)$.

For logs that contain chains, `fraud_detection.evaluation.events.fraud_events` with `chains=True` extends the pairing: a fraudulent transfer is also linked to a fraudulent transfer sent by its receiving account in the same step, an account's outgoing transfers and cash-outs are paired with its incoming transfers together in row order, and the events are the connected components of these links. A transfer to the sender's own account is never an outgoing hop. On a routed log, these chain events coincide with the events carried over from the unedited log through the source labels of the hops, which the tests check. With chains, the stolen amount of an event counts every hop, so the amount recall is only meaningful without them.

By default an inflow is linked only to an outflow of the same step. With `max_gap` $g$, an inflow of account $a$ at step $t$ may be linked to an outflow of $a$ at a step in $[t, t + g]$. Pairs are one-to-one and formed by increasing gap: rows of the same step first, then the rows left over that are one step apart, and so on up to $g$, in row order within a step. The pairs at gap $g$ are kept at every larger gap, so raising $g$ can merge events but never splits one. The hops of a chain spread over $s'$ steps are at most one step apart, so $g = 1$ recovers each routed theft as one event for every $s$; the tests check this on a log in which no account takes part in two thefts. When accounts are reused, a larger $g$ also links unrelated thefts that pass through the same account within $g$ steps. The stress tests do not depend on this choice, since they carry the events over through the source labels.

**Shared mule.** The fraudulent transfers of the test fold are ordered by step and cut into groups of $q$ consecutive thefts, the last group possibly smaller. Every transfer of a group is sent to the receiving account $M$ of its first theft, and the paired cash-outs are made by $M$ (`fraud-detection evasion --strategy shared-mule`, `fraud_detection.evaluation.evasion.share_receiving_accounts`). Steps, amounts, and balance columns are unchanged, and $q = 1$ leaves the log unchanged. A theft whose victim is $M$ itself keeps its own receiving account. Each theft remains one event. Fan-in saves the fraudster accounts but gives $M$ a history: later thefts of the group see the earlier ones through the point-in-time features, for example as distinct senders of $M$ (`dest_prior_distinct_senders`) and earlier transfer inflows of the originator of the cash-out (`orig_prior_transfer_inflows`). For each $q$ the table reports event recall and, from the ranking of receiving accounts defined below, the number $M_q$ and share $\pi_q$ of mules among the candidate accounts with the account-level PR-AUC and R-precision of each aggregation. Since $M_q$ is close to $M_1 / q$, the chance level $\pi_q$ of the account-level PR-AUC falls as $q$ grows, so values at different $q$ should be read against their own $\pi_q$. The consecutive grouping is a simplification: the time between the first and last theft of a group depends on the spacing of thefts in the log and is not controlled.

**Mule network.** Laundering networks combine fan-in with a chain. The thefts are grouped as for the shared mule, and the $q$ thefts of a group are routed through the same $k$ intermediate accounts to the shared receiving account, $V_j \to I_1 \to \dots \to I_k \to M$ for $j = 1, \dots, q$, with the $k + 1$ hops of each theft on $s$ consecutive steps as for the mule chain (`fraud-detection evasion --strategy mule-network`, `fraud_detection.evaluation.evasion.route_through_network`). The setting $q = 1$ is the mule chain and $k = 0$ the shared mule, which the tests check, so a grid that contains both values gives the two edits alone, the combination, and the unedited log in one table per $s$. The combination moves the fan-in: $I_1$ receives from $q$ victims, whereas every later account, $M$ included, receives from a single sender, so `dest_prior_distinct_senders` exceeds one at $I_1$ only. Intermediate accounts receive fraudulent transfers and therefore count as mules in the account ranking, so the number and share of mules are reported per $(q, k, s)$ and the account-level PR-AUC is read against the share of its own row. A theft whose victim is $M$ keeps its own receiving account and a chain of its own. The balance columns of the intermediate accounts are those of the mule chain. They assume that each theft is passed on in full before the next one arrives, which the step placement does not enforce when the hops of two thefts overlap in time.

**Networks that split and merge.** With `--chains` $r > 1$, a network has $r$ parallel chains. Every theft is split into $r$ equal parts as in amount splitting, part $j$ takes the chain $I_{1,j} \to \dots \to I_{k,j}$, and all chains end at $M$. The chains are shared by the thefts of a group, and the $k + 1$ hops of every part are placed on $s$ consecutive steps ending at the step of the transfer. $r = 1$ is the network above, and $k = 0$ splits the transfers within their step. Three quantities change together: the amount of every hop falls by the factor $r$, the victim pays $r$ accounts in one step, and $M$ receives from up to $r$ senders, so a fan-in of $r$ becomes visible at the account that cashes out. The fraudster needs $r k$ intermediate accounts per group. The table has one row per $(q, k, s, r)$.

**Unequal parts.** Equal parts are themselves a pattern, since the first hops of a theft carry the same amount. With `--concentration` $\alpha$, the shares $(p_1, \dots, p_r)$ of the parts of each theft are drawn from a symmetric Dirichlet distribution, $p \sim \mathrm{Dir}(\alpha, \dots, \alpha)$, with the seed of the configuration, so a theft keeps its shares under every $(q, k, s)$. Each share has mean $1 / r$ and coefficient of variation $\sqrt{(r - 1) / (r \alpha + 1)}$, so equal parts are the limit $\alpha \to \infty$ (written `inf`), $\alpha = 1$ is uniform over all splits, and for small $\alpha$ one chain carries almost the whole amount while the others act as decoys. Every part is at least 0.01. The value of $\alpha$ is an index level of the table. Chains of one network still have equal length.

Splitting changes the number of fraudulent rows, so row-level recall is not comparable across settings. Results are reported per fraud event, where an event is a fraudulent transfer together with the cash-out of its receiving account in the same step of the unedited log, and pairs that share an account and a step are matched in row order. An event is detected when at least one of its rows in the test fold is flagged. Per setting, the command writes the event recall, the recall of the transfer hop (any part flagged) and of the cash-out hop, row-level precision, recall, and PR-AUC, the number of alerts, and the largest fraudulent transfer amount. The tests assume that legitimate traffic does not react to the evasion, that the stolen amount and the victim's balance are unchanged, and that the fraudster knows which features to change. Under a fixed strategy every event takes the same edit; the best response below lets each event take its own.

**Best response.** A fraudster who can probe the detector, for instance by sending test transfers and observing which are blocked, chooses for each theft the cheapest edit that raises no alert. Let $B$ be a finite budget of edits $b = (m, s, d)$ of spread splitting with a delayed cash-out, ordered lexicographically by the number of parts $m$, then the delay $d$, then the number of steps $s$, and let $D_e(b) \in \{0, 1\}$ be the detection indicator of event $e$ in the test log in which every event takes edit $b$. The best response of event $e$ is the first $b \in B$ in this order with $D_e(b) = 0$, or none if the event is detected under every edit, and the event recall under the best response is

$$
\mathrm{recall}_{BR} = \frac{1}{|E|} \sum_{e \in E} \min_{b \in B} D_e(b),
$$

the share of events that no edit in the budget hides (`fraud-detection evasion --strategy best-response`, `fraud_detection.evaluation.evasion.best_response`). The unedited setting $(1, 1, 0)$ is always part of the budget, so events missed without any edit have the unedited setting as their best response, and $\mathrm{recall}_{BR}$ is at most the event recall of every edit in $B$. The command writes the per-edit table of the fixed strategies with the number of events for which each edit is the cheapest, the cheapest edit of every event (`evasion_best_response_events.csv`), and $\mathrm{recall}_{BR}$ in the run file. The cost order is a modelling choice: more parts mean more transactions to arrange and more chances to be noticed, and a delay leaves the stolen funds in the receiving account for longer; the spread over steps is ranked last because it costs time but no extra transactions. Reading $D_e(b)$ from a log in which all events take $b$ assumes that the detection of one event does not depend on the edits of the others, which holds when events share no account and no window aggregate spans two events. The best response is restricted to the budget and to one strategy family, so $\mathrm{recall}_{BR}$ is an upper bound on the event recall against an adversary with more options, not a lower bound on robustness.

**Feature-group ablation.** With `--ablate`, a stress test is repeated with the full feature set and with each named group disabled: `balance` (the balance residuals and the zero-balance indicator), `network` (the point-in-time network features), `second_order` (the accounts two transfers upstream), or `window` (the transfer aggregates over the last $h$ steps, whose length is set by a single `--window-steps` value). The model and its validation threshold are refitted for every setting, and the tables are stacked under a `features` level with the number of model inputs and the threshold of each refit. Disabling a group that the configuration already disables is refused, since it would refit the same model. The comparison shows which group carries detection of an edit; in particular the balance residuals mark every part of a split transfer through the zero destination balances that the simulator records, so a stress test that passes only with them enabled says more about the simulator than about the detector. With `--window-steps` alone, the test is repeated once per window length $h$ ($h = 0$ for none), the special case of the ablation in which only the window length changes. Each refit changes the model as well as the features, so settings can already differ on the unedited log; the setting with one part, or with zero delay, shows that difference.

### Evasion-augmented training

The stress tests leave the model unchanged. A detector can be shown an evasion before it occurs in the data by adding edited copies of the training frauds to the training fold, in the spirit of adversarial training (Goodfellow et al., 2015), with the edit taken from a fixed strategy rather than from the gradient of the model. `fraud-detection evasion-augmentation` (`fraud_detection.evaluation.augmentation`) splits every fraudulent transfer of the training fold into $k = \max(m, \lceil a / c \rceil)$ parts spread over $s$ steps, rebuilds the point-in-time features on the edited log, and appends the feature rows of the parts, labelled fraudulent, to the original training rows. The rest of the edited log only serves to compute the features of the parts. Parts are placed no earlier than the first training step and no later than the step of their transfer, so no edited row enters the validation or test fold, and validation and test keep the features of the unedited log.

The augmented model and the reference model share the folds, family, hyperparameters, and seed, and each chooses its threshold on the unedited validation fold. Both are scored on two test logs: the clean log, and the log in which every fraudulent test transfer is split into $m'$ parts over $s'$ steps (by default $m' = m$, $s' = s$). On each log, the event recall difference

$$
\Delta = \mathrm{recall}^{aug}_{event} - \mathrm{recall}^{ref}_{event}
$$

is computed over the same events and its interval is obtained with a paired block bootstrap. Each event is assigned to the step of its transfer in the unedited log; with $n_b$ events in step $b$, $d^{aug}_b$ and $d^{ref}_b$ of them detected, and multiplicities $m_b$ drawn as in the sampling-uncertainty section,

$$
\Delta^\ast = \frac{\sum_b m_b (d^{aug}_b - d^{ref}_b)}{\sum_b m_b n_b}.
$$

The command reports $\Delta$ with its percentile interval and the share of replicates with $\Delta^\ast \le 0$, together with the alert count and test PR-AUC of each model. A useful augmentation raises $\Delta$ on the evasion log without lowering it on the clean log, at an alert count the review team can absorb.

**Copy weighting.** Each split transfer adds $k$ positive rows, so the augmentation also raises the weight of fraud in the training loss, and part of a change in clean recall can come from that reweighting rather than from the new pattern. A third model is therefore fitted on the same augmented fold with training weight

$$
w_i = \begin{cases} 1 & \text{for an original row,} \\ 1 / k_i & \text{for a part of a transfer split into } k_i \text{ parts,} \end{cases}
$$

applied on top of the class weight, so that the copies of each transfer add the weight of one row. If the gain on the evasion log remains under these weights, it is due to the pattern; if it disappears, the unweighted copies acted mainly as a larger positive weight. The weighting keeps the original transfer at full weight, so a weighted transfer still counts twice as much as an unaugmented one.

**Generalisation grid.** With $m' = m$, $s' = s$, and $d' = d$ the test edit is the one the model was trained on, which is the most favourable case. With `--grid-parts`, `--grid-steps`, and `--grid-delays`, the models fitted with one training edit $(m, s, d)$ are scored on every test edit $(m', s', d')$ of a grid, and $\Delta$ with its paired interval is reported per cell. Without a cap the cells with $m' = 1$ and $d' = 0$ are the clean log. The diagonal $(m', s', d') = (m, s, d)$ repeats the single comparison; the off-diagonal cells measure how far the augmentation transfers to edits it did not contain, in particular to more parts ($m' > m$), to longer spreads ($s' > s$), and to delays it was not trained on ($d' \ne d$). All cells share the models and thresholds, so their differences come from the test edit alone, and the bootstrap seed is the same in every cell.

**Randomised training edits.** A model trained on one edit can learn that edit alone. With `--random-parts` (and optionally `--random-steps`), two further models are fitted on copies in which the parts $m_j$ and steps $s_j$ of each training transfer $j$ are drawn independently and uniformly from the given sets, unweighted and with the weights above. This is a simple form of domain randomisation (Tobin et al., 2017), applied to the fraud edit instead of the simulator. The number of copies varies with the draw, so the weighted model is the fairer comparison with the fixed edit. The draw is seeded by the configuration seed, and a single choice in each set reproduces the fixed edit exactly. Both models are scored on the same test logs or grid as the fixed edit.

**Delayed cash-out copies.** With `--delay` $d \ge 1$, the cash-out paired with each training transfer is moved to $\min(\tau + d, T_{train})$ before the transfer is split and spread, with $T_{train}$ the last training step, so the edited training log follows the same edit as the `spread-and-delay` stress test. The moved cash-outs are added to the training fold together with the parts, since their point-in-time features now see the inflow of their event (`orig_prior_transfer_inflows`); a cash-out that does not move because it already lies on $T_{train}$ is not added. Each moved cash-out is one row and keeps weight 1 under the $1/k$ weighting, so a weighted event adds the weight of two rows when $d \ge 1$. With $d \ge 1$ a single part ($m = 1$) is allowed, and the copies are then the delayed cash-outs alone. With `--random-delays`, the delay $d_j$ of each training transfer is drawn uniformly from a set, from a random stream separate from that of $m_j$ and $s_j$, so adding delays leaves the drawn parts and steps unchanged. `--test-delay` sets the delay $d'$ of the evasion test log, by default equal to $d$. A delayed cash-out copy is labelled fraudulent like its original, so the copies teach the model that a cash-out preceded by a fraudulent-looking inflow is fraudulent, which may also raise the scores of legitimate cash-outs that follow a large incoming transfer; the alert counts on the clean log measure that cost.

**Routed copies.** The edits above leave the accounts of a theft unchanged. `fraud-detection routing-augmentation` (`fraud_detection.evaluation.augmentation.routed_copies`) trains on mule networks instead. The thefts of the training fold are routed in groups of $q$ through $r$ chains of $k$ intermediate accounts over $s$ steps, the point-in-time features are rebuilt on the edited log, and the rows of all hops are added to the training fold with the fraud label. A cash-out that changes its originating account is added as well, since it now leaves an account with earlier inflows; the other cash-outs are not. Hops are placed no earlier than the first training step and no later than the step of their transfer. One model is fitted on the unweighted copies and one with weight $1 / (r (k + 1))$ per hop, so that the hops of a theft add the weight of one row. Both are compared with the reference on test logs routed with every $(q', k', s', r')$ of a grid, with $\Delta$ and its paired block bootstrap interval per cell. The default grid crosses the training values with $q' = 1$, $k' = 0$, $s' = 1$, and $r' = 1$, so it contains the clean log, the training setting, and the settings between them. Training and test networks use different intermediate accounts. Every hop after the first leaves an account that the log has not seen before its inflow, so a model can learn to flag transfers from new accounts in general; the alert count on the clean log shows the cost of that for legitimate traffic.

**Best response over routings.** With `--best-response`, the organiser of each group of $q'$ test thefts chooses the routing of the group against the model in use (`fraud_detection.evaluation.evasion.best_routing_response`). The thefts of a group share their intermediate and receiving accounts, so the routing is chosen per group, not per theft. The routings $b = (k', s', r')$ of the grid, with the unrouted $(0, 1, 1)$ added, form the budget $B$, ordered by the number of intermediate accounts $r' k'$, then the number of chains $r'$, then the number of steps $s'$. With $N_g(b)$ the number of detected thefts of group $g$ in the log in which every group takes routing $b$, the group takes

$$
b^\ast_g = \arg\min_{b \in B} N_g(b),
$$

the first minimiser in the cost order: the cheapest routing that hides the whole group when one exists, otherwise the routing that exposes the fewest of its thefts. The command reports per $q'$ and model the group recall, the share of groups with $N_g(b^\ast_g) > 0$, and the event recall $\sum_g N_g(b^\ast_g) / |E|$ over the events of the routed transfers, and writes the routing chosen for every group. Each model faces its own best response, and the difference of event recall between an augmented model and the reference receives the paired block bootstrap interval above. The difference therefore measures what the copies add after the adversary has adapted to each model. Reading $N_g(b)$ from a log in which all groups take the same routing assumes that groups do not affect each other's detection. Each group has its own network accounts, but the victims' histories and the window aggregates can still connect groups. The order of costs is a modelling choice.

None of these comparisons covers an adversary who observes the augmented model and chooses a new edit against it, apart from the best response over routings, which adapts to each fitted model once; the iterated best response below alternates the two sides, for the spread-splitting family with a delayed cash-out only.

### Iterated best response

The best response measures a fraudster who adapts to a fixed detector, and the augmentation a detector trained on a fixed edit. `fraud-detection iterated-response` (`fraud_detection.evaluation.iterated_response`) lets each side respond to the other for $R$ rounds. Let $f_0$ be the detector fitted on the unedited training fold and $\tau_0$ its validation threshold. In round $r = 0, \dots, R - 1$:

1. every fraud event of the training fold takes its cheapest edit in the budget $B$ that raises no alert, as in the best response of the test fold, with every edit confined to the event's block (below);
2. the training transfers whose event evades with an edit that changes the log are copied with that edit, the copies are added to those of earlier rounds, and $f_{r+1}$ is refitted on the augmented training fold, with $\tau_{r+1}$ chosen on the unedited validation fold.

A detector asked about the rows it was fitted on flags nearly all of them, so a best response computed in sample finds almost no evading edit; on the synthetic data no training event evades in sample. The fraudster's probe is therefore cross-fitted. The training steps are cut into $K$ contiguous blocks $b_1, \dots, b_K$ (`--blocks`, 3 by default), and the events of block $b_j$ respond to a detector $f_r^{(-j)}$ fitted with the same configuration on the training rows and copies outside $b_j$, with its own validation threshold. This describes a fraudster who probes a detector that has not seen the theft being planned. The blocks after $b_j$ lie later in time, so $f_r^{(-j)}$ uses rows from the future of the block; that is acceptable for choosing edits, since the test fold is never used to choose an edit.

The detector $f_r$ of every round is scored on the test fold under every edit of $B$, every test event takes its cheapest evading edit against $(f_r, \tau_r)$, and the command reports per round the number of copies, the threshold, the number of training events that evaded the probe, the test event recall without an edit, and $\mathrm{recall}_{BR}(r)$. The change from round 0,

$$
\Delta_r = \mathrm{recall}_{BR}(r) - \mathrm{recall}_{BR}(0),
$$

is computed over the same test events and receives a paired block bootstrap interval over the steps of the events, as for the augmentation. Round 0 equals `fraud-detection evasion --strategy best-response` on the same budget, which the tests check. The number of alerts and the precision of $(f_r, \tau_r)$ on the unedited test fold are reported per round (`clean_alerts`, `clean_precision`), since a higher recall bought with more alerts on legitimate traffic is a different operating point and not a better detector.

**Controls.** By default the copies accumulate with weight 1 per row, so the fraud class gains weight from round to round and a positive $\Delta_r$ may come from that weight alone. Two options separate the effects. With `--weighted-copies`, each of the $k$ parts of a copied transfer has weight $1/k$, as in the augmentation, so a theft adds the weight of one transfer (and of one cash-out when its edit delays it) per round in which it evades. With `--replace-copies`, the copies of a round replace those of the round before, so $f_{r+1}$ is trained on the response to $f_r$ only and the added weight does not grow with $r$. With both options, each training theft adds at most the weight of one transfer and one cash-out in every round, so a remaining $\Delta_r > 0$ cannot come from accumulated weight, although the copies of the current round still raise the weight of the fraud class by that bounded amount. Replacement has a cost of its own: a detector that no longer sees an earlier edit can be evaded by it again, so $\mathrm{recall}_{BR}(r)$ can cycle.

The copies accumulate, so an edit that keeps evading gains weight from round to round, as in adversarial training with a growing set of adversarial examples. The iteration stops early when no training event evades with an edit of the log. The procedure is a heuristic for the min-max problem of a detector facing a best-responding adversary (Dalvi et al., 2004): it need not converge, a refit can reopen an edit that an earlier round closed, and the recall after each round, not the final model alone, is the result. Each round costs $K + 1$ fits and $(K + 1)|B|$ feature rebuilds, and the probe inherits the independence assumption of the best response within each block.

### Ranking of receiving accounts

A transaction score answers whether one payment is fraudulent. An investigation team that can freeze accounts asks which receiving accounts are mules, accounts that collect stolen funds and cash them out, since freezing a mule stops every later theft routed through it. The candidates are the accounts that receive at least one transfer in the test fold, and a candidate is a mule when at least one transfer it receives there is fraudulent. With $R_a$ the test rows received by account $a$, of any type, and $s_i$ the transaction scores, three account scores are compared:

$$
S^{\max}_a = \max_{i \in R_a} s_i, \qquad
S^{\mathrm{mean}}_a = \frac{1}{|R_a|} \sum_{i \in R_a} s_i, \qquad
S^{\mathrm{or}}_a = 1 - \prod_{i \in R_a} (1 - s_i).
$$

The noisy-or score (Pearl, 1988) treats the scores as independent fraud probabilities and gives the probability that at least one received row is fraudulent. It grows with activity, so busy legitimate accounts rise in the ranking, while the mean dilutes one fraudulent receipt among many legitimate ones. Each ranking is evaluated with account-level average precision and with R-precision, the precision among the $M$ highest-ranked accounts when $M$ candidates are mules (Manning et al., 2008). Both depend on the mule share among the candidates, which is the expected average precision of a random ranking and is reported with them. The training run writes the result to `metrics.json` (`account_ranking`) and the run report.

Pooling the rows an account originates as well (an option of `fraud_detection.evaluation.account_ranking`) adds the cash-out of a mule but also the fraudulent transfer of every victim that receives a transfer in the fold, so victims rise next to mules; receiving rows only is the default. An account paid by a mule (the destination of its cash-out) receives a fraudulent row and can rank high without being a mule. Mule labels come from the test labels and are therefore available offline only.

**Propagation along transfers.** None of the three scores follows funds along a chain. In a routed theft $V \to I_1 \to \dots \to I_k \to M$, the first hop carries the victim's balance pattern and is scored high, while later hops leave accounts without history and may be scored low, so $M$ can rank low although the funds it cashes out come from a flagged transfer. The propagated score passes suspicion in the direction of the funds. Every account holds a suspicion $u_a$, zero at the start of the fold, and a transfer $i$ from $o$ to $d$ at step $\tau_i$ carries

$$
v_i = \max\bigl(s_i,\ \gamma \, u_o(\tau_i)\bigr), \qquad u_d \leftarrow \max(u_d, v_i), \qquad
S^{\mathrm{prop}}_a = \max\bigl(S^{\max}_a,\ u_a\bigr),
$$

with decay $\gamma = 0.8$, where $u_o(\tau_i)$ uses only the transfers received by $o$ up to step $\tau_i$ (`fraud_detection.evaluation.account_ranking.transfer_suspicion`). Suspicion therefore moves forward in time along time-respecting paths: a payment sent before an account was funded by a flagged account inherits nothing from it. The order within a step is unknown, so transfers of one step propagate among themselves over at most $H = 8$ hops, and across steps without a limit on depth; an account $h$ hops downstream of a transfer with score $s$ holds at least $\gamma^h s$. Only transfers propagate, because a cash-out moves funds out of the customer accounts of the log. $\gamma = 0$ gives $S^{\max}$. The price is that a legitimate account paid by a falsely flagged one inherits part of its suspicion, so the comparison with $S^{\max}$ on the clean test fold (training run, with the paired interval below) measures this cost, and the comparison on routed logs (`account_pr_auc_propagated` in the shared-mule and mule-network tables) measures the gain. Both $\gamma$ and $H$ are assumed. Only rows of the evaluated fold are used, so an account funded by a flagged transfer before the fold holds no suspicion from it.

**Sampling uncertainty of the ranking.** The account-level PR-AUC rests on a few hundred mules in a PaySim test period, and accounts funded in the same hour are not independent. Each candidate $a$ is assigned to the step $\tau_a$ of the first transfer it receives in the test fold, and these steps are resampled with replacement as in the sampling-uncertainty section, every account of step $b$ taking the multiplicity $m_b$. The PR-AUC of an aggregation is recomputed with these account weights, and each aggregation $g$ is compared with the maximum by the paired difference

$$
\Delta_g = \mathrm{AP}(S^{g}) - \mathrm{AP}(S^{\max}), \qquad
\Delta^\ast_g = \mathrm{AP}_{m}(S^{g}) - \mathrm{AP}_{m}(S^{\max}),
$$

where $\mathrm{AP}_m$ is the average precision with weights $m_{\tau_a}$ and both terms of a replicate use the same multiplicities. The training run adds the percentile interval of each PR-AUC, the interval of $\Delta_g$, and the share of replicates with $\Delta^\ast_g \le 0$ to `metrics.json` (`account_ranking`) and the run report, whenever `evaluation.bootstrap_resamples` is positive. The transaction scores and the model are held fixed, so the intervals describe the sampling of accounts in the test period. Grouping by the first received transfer keeps an account in one block although it may receive transfers in several steps, and accounts that share a mule chain but were first funded in different steps are treated as independent.

## 10. Explanations

For the boosted models, exact TreeSHAP values (Lundberg and Lee, 2017; Lundberg et al., 2020) are computed in log-odds space, where they are additive, $f(x) = \phi_0 + \sum_j \phi_j(x)$. Other families use the model-agnostic permutation estimator on the probability scale; the two scales are not comparable.

Global importance is $I_j = n^{-1} \sum_k |\phi_j(x_k)|$. It measures how much a feature moves the output, which is a different question from whether it improves ranking on held-out data; permutation importance on PR-AUC (Breiman, 2001; Fisher et al., 2019) answers the second, and the two rankings are compared with Spearman's $\rho$, Kendall's $\tau_b$, and top-$k$ overlap. Stability of the SHAP ranking is measured across seeds and across expanding time folds.

Each alert carries up to $k$ reason codes. Features are grouped (for example, the three encodings of the hour), the group contribution is $\psi_r(x) = \sum_{j \in G_r} \phi_j(x)$ by additivity, and the groups with the largest positive $\psi_r$ are rendered as fixed codes with a sentence filled from the transaction's values. The codes describe what the model responded to, not why a transaction is fraudulent.

## 11. Serving and monitoring

A training run writes a self-contained artifact: the model, an ordered feature schema whose version is a digest of its content, and a manifest with the model digest and the validation threshold. The HTTP service and the offline `score` command both rebuild features from raw transactions with the same code as training and refuse inputs that do not satisfy the schema. Offline scoring of a window uses earlier rows of the file as account history, so point-in-time features match those of training.

Drift between a reference and a current period is measured per feature and for the score with the population stability index over $B$ reference-quantile bins,

$$
\mathrm{PSI} = \sum_{b=1}^{B} (a_b - e_b) \ln \frac{a_b}{e_b},
$$

with missing values as their own bin (Siddiqi, 2006), and with the two-sample Kolmogorov-Smirnov statistic $D = \sup_x |F_{ref}(x) - F_{cur}(x)|$ (Massey, 1951). The thresholds 0.1 and 0.25 on PSI are conventions, not tests. At PaySim sample sizes almost any difference in $D$ is significant, so $D$ itself is the quantity to monitor.

PSI and KS compare two fixed periods and say nothing about when a change began. The `drift` command therefore also aggregates each period by step into the alert rate $r_\tau$ and the mean score $\bar{s}_\tau$, standardises both series with the mean and standard deviation of the reference steps, and runs the Page-Hinkley test (Page, 1954; Hinkley, 1971) on the reference steps followed by the current steps. For an upward change, with running mean $\bar{x}_t$ of the standardised series,

$$
m_t = \sum_{i=1}^{t} (x_i - \bar{x}_i - \delta), \qquad \mathrm{PH}_t = m_t - \min_{s \le t} m_s,
$$

and an alarm is raised when $\mathrm{PH}_t > \lambda$; the downward test is symmetric, and the statistic restarts after each alarm. The defaults $\delta = 0.5$ and $\lambda = 5$ are in reference standard deviations, the usual choice for a CUSUM chart tuned to a shift of one standard deviation. Alarms among the reference steps are false alarms by construction and are reported separately as a check of $\lambda$. On synthetic logs where the amounts of all transactions from a given step are tripled, the upward tests on both series alarm within five steps of the change, and an unshifted log raises no upward alarm (`tests/test_change_detection.py`). The standardisation ignores that the variance of $r_\tau$ depends on the number of transactions in the step, so steps with few transactions weigh as much as busy ones.

## 12. Assumptions and limitations

- **Simulated data.** PaySim is calibrated on real aggregates, but its fraud mechanism is a single scripted pattern. Performance on PaySim is an upper bound on what the same pipeline would achieve on real transactions, where fraud is adaptive and heterogeneous.
- **Simulator artifacts.** The balance residuals carry much of the signal and partly reflect how the simulator records balances. Results on PaySim should be read together with the ablation that disables them.
- **Short horizon.** Thirty days of data leave a test period of a few days, so test metrics have wide sampling variation and the effect of seasonality cannot be studied.
- **Label timing.** The main protocol assumes labels are known for the full training period. In practice fraud labels arrive with delay; the label-delay experiment measures the effect on the training side only, with validation labels still assumed known.
- **Selective labels.** The audit estimate and the feedback-loop experiment assume that reviews and audits return the true label and that the audit is drawn at random within its strata. The experiment covers a single labelling period, whereas a deployed loop compounds the selection over successive retrainings.
- **Adversarial behaviour.** PaySim fraud does not adapt to the detector. The evasion stress tests edit only the fraudulent rows, with the rest of the traffic fixed, and cover five hand-chosen strategies, the combination of spread splitting with a delayed cash-out, and the combination of shared accounts with one or several chains. The best response lets each event choose its cheapest edit, but only within a finite budget of that family and with the detection of each event read from a log in which every event takes the same edit. The iterated best response lets the adversary respond to refitted models, but its probe is cross-fitted on blocks of the training fold, and it is a heuristic without a convergence guarantee. The best response over routings chooses one routing per group from a finite grid, with the same assumption of independence between groups, and the adversary moves once against each model. Synthetic logs hold too few test thefts to read its results (three events in a run of 40,000 synthetic rows with three rounds), so such runs only check that the procedure executes.
- **Events and accounts.** Event pairing and the mule definition of the main protocol rely on the two-hop pattern of the simulator, in which every theft passes through one receiving account in one step. The mule-chain stress test covers chains whose hops span one or several steps, and the chain-aware pairing can link hops up to $g$ steps apart, but $g$ is set by hand and merges thefts that reuse an account within that span. The shared-mule and mule-network stress tests group consecutive thefts without controlling how long one account stays in use, leave the balance columns of the shared accounts as if each theft were settled separately, and use chains of equal length; unequal parts are drawn from a symmetric Dirichlet distribution whose concentration is assumed. The second-order features reach a fan-in one intermediate account back, so a longer shared chain hides it again. The account ranking scores the receivers of a transfer only, and the propagated score follows funds within the evaluated fold with an assumed decay.
- **Cost model.** The unit-cost objective ignores the amount. The amount-weighted objective assumes no recovery of missed funds and a constant review cost $c_R$ that is not estimated from data.
- **Review capacity.** The capped rule treats each hourly step as an independent review period. The review queue carries work over, and the hour-of-day profile moves capacity between hours under a fixed daily budget, but the alert-matched profile assumes that the daily cycle of alerts carries over from validation to test. Review times may differ between alerts in the queue, but not in the capped rule or in the profile comparison, and their distribution is assumed. Parallel reviewers and priority orders are simulated separately from each other and from the hour-of-day profile, reviewers are identical, and the expected-loss order relies on calibrated scores. The threshold chosen with its queue, and the joint policy, price delay by an assumed $\lambda$ and are computed for equal review times, one server, and a flat budget; the sensitivity grid shows how far the threshold depends on $\lambda$ and $B$, but the joint policy is reported at the configured values only.
- **Account history in scoring.** Point-in-time features need the earlier transactions of each account. A scoring process without that history computes different features from those seen in training.
- **Independence of folds.** The embargo between periods is optional, and short-range dependence across the boundary is not modelled in the split. The training-overlap segments and the new-account metrics show how much test performance comes from accounts seen in training, but the headline metrics still include those accounts.
- **Audit planning.** The planned audit size rests on a first-order approximation and on pilot rates from one period; it is a guide to the order of magnitude of the audit, not a guarantee of the interval width in the next period.

## 13. Results

Results to be filled from a full PaySim run. Numbers produced with `--synthetic-rows` come from the synthetic generator and are not estimates of performance on PaySim.

## References

Abrevaya, J., and Huang, J. (2005). On the bootstrap of the maximum score estimator. *Econometrica*, 73(4), 1175-1204.

Akiba, T., Sano, S., Yanase, T., Ohta, T., and Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2623-2631.

Angelopoulos, A. N., and Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4), 494-591.

Bergstra, J., Bardenet, R., Bengio, Y., and Kegl, B. (2011). Algorithms for hyper-parameter optimization. *Advances in Neural Information Processing Systems 24*.

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.

Breunig, M. M., Kriegel, H.-P., Ng, R. T., and Sander, J. (2000). LOF: Identifying density-based local outliers. *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data*, 93-104.

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1-3.

Cawley, G. C., and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079-2107.

Chawla, N. V., Bowyer, K. W., Hall, L. O., and Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321-357.

Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.

Cho, K., van Merrienboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., and Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *Proceedings of EMNLP 2014*, 1724-1734.

Cochran, W. G. (1977). *Sampling Techniques* (3rd ed.). Wiley.

Cox, D. R., and Smith, W. L. (1961). *Queues*. Methuen.

Dal Pozzolo, A., Caelen, O., Johnson, R. A., and Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE Symposium Series on Computational Intelligence*, 159-166.

Dalvi, N., Domingos, P., Mausam, Sanghai, S., and Verma, D. (2004). Adversarial classification. *Proceedings of the 10th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 99-108.

Davis, J., and Goadrich, M. (2006). The relationship between precision-recall and ROC curves. *Proceedings of the 23rd International Conference on Machine Learning*, 233-240.

Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7), 1895-1923.

Drummond, C., and Holte, R. C. (2006). Cost curves: An improved method for visualizing classifier performance. *Machine Learning*, 65(1), 95-130.

Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.

Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence*, 973-978.

Elkan, C., and Noto, K. (2008). Learning classifiers from only positive and unlabeled data. *Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 213-220.

Fisher, A., Rudin, C., and Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *Journal of Machine Learning Research*, 20(177), 1-81.

Goodfellow, I. J., Shlens, J., and Szegedy, C. (2015). Explaining and harnessing adversarial examples. *International Conference on Learning Representations*.

Harchol-Balter, M. (2013). *Performance Modeling and Design of Computer Systems: Queueing Theory in Action*. Cambridge University Press.

Higgins, I., Matthey, L., Pal, A., Burgess, C., Glorot, X., Botvinick, M., Mohamed, S., and Lerchner, A. (2017). beta-VAE: Learning basic visual concepts with a constrained variational framework. *International Conference on Learning Representations*.

Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests. *Biometrika*, 58(3), 509-523.

Horvitz, D. G., and Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, 47(260), 663-685.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.

Kim, J., and Pollard, D. (1990). Cube root asymptotics. *The Annals of Statistics*, 18(1), 191-219.

Kingma, D. P., and Welling, M. (2014). Auto-encoding variational Bayes. *International Conference on Learning Representations*.

Kleinrock, L. (1975). *Queueing Systems, Volume 1: Theory*. Wiley.

Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217-1241.

Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., and Mullainathan, S. (2017). The selective labels problem: Evaluating algorithmic predictions in the presence of unobservables. *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 275-284.

Lin, T.-Y., Goyal, P., Girshick, R., He, K., and Dollar, P. (2017). Focal loss for dense object detection. *Proceedings of the IEEE International Conference on Computer Vision*, 2980-2988.

Liu, F. T., Ting, K. M., and Zhou, Z.-H. (2008). Isolation forest. *Proceedings of the 8th IEEE International Conference on Data Mining*, 413-422.

Lopez-Rojas, E. A., Elmir, A., and Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud detection. *Proceedings of the 28th European Modeling and Simulation Symposium*, 249-255.

Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., and Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56-67.

Manning, C. D., Raghavan, P., and Schutze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.

Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of fit. *Journal of the American Statistical Association*, 46(253), 68-78.

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153-157.

Neyman, J. (1934). On the two different aspects of the representative method: The method of stratified sampling and the method of purposive selection. *Journal of the Royal Statistical Society*, 97(4), 558-625.

Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100-115.

Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference*. Morgan Kaufmann.

Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press, 61-74.

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., and Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *Advances in Neural Information Processing Systems 31*.

Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21-41.

Saito, T., and Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.

Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.

Smith, W. E. (1956). Various optimizers for single-stage production. *Naval Research Logistics Quarterly*, 3(1-2), 59-66.

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting*, 16(4), 437-450.

Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., and Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. *IEEE/RSJ International Conference on Intelligent Robots and Systems*, 23-30.

Varma, S., and Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91.

Vovk, V., Gammerman, A., and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.

Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 694-699.

Zadrozny, B., Langford, J., and Abe, N. (2003). Cost-sensitive learning by cost-proportionate example weighting. *Proceedings of the 3rd IEEE International Conference on Data Mining*, 435-442.

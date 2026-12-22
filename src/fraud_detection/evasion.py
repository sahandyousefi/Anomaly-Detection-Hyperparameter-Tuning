"""Evasion stress tests driven by a configuration file.

Fits the configured model on the unedited training fold, chooses the
threshold on the unedited validation fold, then edits the fraudulent rows of
the test fold with one evasion strategy
(:mod:`fraud_detection.evaluation.evasion`), rebuilds the point-in-time
features, and scores the edited test fold at the fixed threshold. Written to
the output directory: ``evasion_<strategy>.csv`` and ``.md`` with one row per
setting, and ``evasion_<strategy>_run.json`` with the data source, seed,
threshold, and strategy settings, so all strategies can share a directory.
The ``spread-and-delay`` strategy crosses the parts, steps, and cash-out
delays, with one row per :math:`(m, s, d)`.

The ``best-response`` strategy scores the same grid, with the unedited
setting :math:`(1, 1, 0)` always included, and picks for every test fraud
event the cheapest edit under which none of its rows is flagged
(:func:`fraud_detection.evaluation.evasion.best_response`). Its table adds the
number of events for which each edit is the cheapest, the per-event choice is
written to ``evasion_best_response_events.csv``, and the event recall under
the best response is stored in the run file.

The ``mule-chain`` strategy routes every fraudulent test transfer through
:math:`k` intermediate accounts before its receiving account, with the
:math:`k + 1` hops on :math:`s` consecutive steps ending at the step of the
transfer (:func:`fraud_detection.evaluation.evasion.route_and_spread`), with
one row per :math:`(k, s)`; the hops keep the event of the transfer they
replace.

The ``shared-mule`` strategy sends groups of :math:`q` consecutive test thefts
to one receiving account
(:func:`fraud_detection.evaluation.evasion.share_receiving_accounts`). Its
table adds the number and share of mules among the accounts that receive a
test transfer, and the account-level PR-AUC and R-precision of the ranking of
these accounts (:mod:`fraud_detection.evaluation.account_ranking`). The mule
share falls as :math:`q` grows, so the account-level PR-AUC has a different
chance level in every row.
With ``--decays`` (or ``evaluation.account_decays``), the table adds the
account-level PR-AUC of the score propagated along transfers at each decay, with
0 (the maximum) and the default decay always included, in columns named
``account_pr_auc_propagated_decay_<decay>``.

The ``mule-network`` strategy combines the two: groups of :math:`q` thefts
share a chain of :math:`k` intermediate accounts and the receiving account at
its end, with the hops on :math:`s` steps
(:func:`fraud_detection.evaluation.evasion.route_through_network`). The table
has one row per :math:`(q, k, s, r)` and the account columns of ``shared-mule``,
where the intermediate accounts count as mules. With ``--chains`` above 1 every
theft is split over :math:`r` parallel chains of :math:`k` accounts that merge at
the receiving account; the default is one chain. The parts are equal unless
``--concentration`` draws their shares from a symmetric Dirichlet distribution,
which adds an index level with that parameter (``inf`` for equal parts).
Chains have :math:`k` intermediate accounts each unless ``--hop-spread`` draws
the length of every chain from :math:`k` to :math:`k + d`, which adds an index
level ``hop_spread`` (0 for equal lengths).
Including :math:`q = 1` and :math:`k = 0`, as the defaults do, gives the chain
alone, the shared account alone, and the unedited log in the same table.

With ``--ablate``, the stress test is repeated with the full feature set and
with each named group disabled (``balance`` for the balance residuals,
``network`` for :mod:`fraud_detection.features.network`, ``second_order`` for
the accounts two transfers upstream in the same module, ``window`` for the
transfer aggregates of :mod:`fraud_detection.features.window`, and
``pass_through`` for :mod:`fraud_detection.features.pass_through`), refitting the
model and threshold each time, and the results are written to
``evasion_<strategy>_feature_ablation.csv``, ``.md``, and ``_run.json`` with
a leading ``features`` index level. A single ``--window-steps`` value then
sets the window length of the full feature set.

With ``--window-steps`` alone, the stress test is repeated once per window
length of the transfer aggregates (0 for none), the special case of the
ablation in which only the window length changes, and the results are written
to ``evasion_<strategy>_window_ablation.csv``, ``.md``, and ``_run.json`` with
a leading ``window_steps`` index level.

Usage::

    fraud-detection evasion --strategy amount-splitting --parts 1 2 4 8
    fraud-detection evasion --parts 1 2 4 --cap 200000 --synthetic-rows 50000
    fraud-detection evasion --strategy delayed-cash-out --delays 0 1 6 24
    fraud-detection evasion --strategy spread-splitting --parts 4 8 --steps 1 2 4
    fraud-detection evasion --strategy spread-splitting --window-steps 0 6 24
    fraud-detection evasion --strategy spread-splitting --ablate balance network \
        window --window-steps 6
    fraud-detection evasion --strategy spread-and-delay --parts 4 8 --steps 1 4 \
        --delays 0 1 6
    fraud-detection evasion --strategy best-response --parts 2 4 8 --steps 1 4 \
        --delays 0 1 6
    fraud-detection evasion --strategy mule-chain --hops 0 1 2 4 --steps 1 3
    fraud-detection evasion --strategy shared-mule --thefts 1 2 4 8
    fraud-detection evasion --strategy mule-network --thefts 1 4 --hops 0 2 \
        --steps 1 3 --chains 1 2
    fraud-detection evasion --strategy mule-network --thefts 4 --hops 1 \
        --steps 1 --chains 2 4 --concentration 0.5 2 inf
    fraud-detection evasion --strategy mule-network --thefts 4 --hops 1 \
        --steps 3 --chains 2 --hop-spread 0 2
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import (
    Config,
    FeaturesConfig,
    load_config,
    load_model_override,
)
from fraud_detection.data.resample import prepare_modeling_folds, with_row_weights
from fraud_detection.data.split import StepBoundaries, TimeSplit, time_split
from fraud_detection.evaluate import markdown_table
from fraud_detection.evaluation.account_ranking import (
    AGGREGATIONS,
    DECAY_COLUMN_PREFIX,
    account_ranking_report,
    decay_grid,
    decay_values,
)
from fraud_detection.evaluation.evasion import (
    PerturbedLog,
    best_response,
    best_response_summary,
    delay_cash_outs,
    evaluate_with_detections,
    fraud_events,
    fraud_transfers_in,
    paired_cash_outs,
    route_through_mules,
    route_through_network,
    sequence_lengths,
    share_receiving_accounts,
    split_transfers,
    spread_and_delay,
    spread_parts,
)
from fraud_detection.evaluation.thresholds import select_threshold
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.models.base import FraudModel, fit_model
from fraud_detection.reproducibility import seed_everything
from fraud_detection.train import DEFAULT_CONFIG, load_dataset

logger = logging.getLogger(__name__)

STRATEGIES: dict[str, tuple[str, ...]] = {
    "amount-splitting": ("parts",),
    "delayed-cash-out": ("delay",),
    "spread-splitting": ("parts", "steps"),
    "spread-and-delay": ("parts", "steps", "delay"),
    "best-response": ("parts", "steps", "delay"),
    "mule-chain": ("hops", "steps"),
    "shared-mule": ("thefts",),
    "mule-network": ("thefts", "hops", "steps", "chains"),
}
_GRID_STRATEGIES = ("spread-and-delay", "best-response")
DEFAULT_VALUES: dict[str, tuple[int, ...]] = {
    "amount-splitting": (1, 2, 4, 8),
    "delayed-cash-out": (0, 1, 6, 24),
    "spread-splitting": (2, 4, 8),
    "spread-and-delay": (4, 8),
    "best-response": (2, 4, 8),
    "mule-chain": (0, 1, 2, 4),
    "shared-mule": (1, 2, 4, 8),
    "mule-network": (1, 4),
}
# Strategies whose first parameter is not the number of parts
_NOT_SPLITTING = ("delayed-cash-out", "mule-chain", "shared-mule", "mule-network")
_SHARED_ACCOUNT_STRATEGIES = ("shared-mule", "mule-network")
DEFAULT_SPREAD_STEPS: tuple[int, ...] = (1, 2, 4)
DEFAULT_COMBINED_DELAYS: tuple[int, ...] = (0, 1, 6)
DEFAULT_NETWORK_HOPS: tuple[int, ...] = (0, 2)
DEFAULT_NETWORK_CHAINS: tuple[int, ...] = (1,)

Setting = int | tuple[float, ...]


@dataclass(frozen=True)
class EvasionOutput:
    """Per-setting results of one stress test.

    Attributes
    ----------
    strategy
        Name of the evasion strategy.
    table
        One row per setting, indexed by the strategy parameter.
    threshold
        Threshold chosen on the unedited validation fold.
    edited_rows
        Number of test rows the strategy edits.
    truncated
        Number of edited events per setting that did not receive the full
        edit because the test fold ended: cash-outs placed on the last test
        step for ``delayed-cash-out``, transfers whose parts were compressed
        at the first test step for ``spread-splitting``, transfers whose hops
        were compressed there for ``mule-chain`` and ``mule-network``, and
        the sum of both for ``spread-and-delay`` and ``best-response``. Empty
        for ``amount-splitting`` and ``shared-mule``.
    cheapest
        For ``best-response``, the cheapest evading edit of every test fraud
        event (``None`` when no edit in the budget evades); otherwise
        ``None``.
    """

    strategy: str
    table: pd.DataFrame
    threshold: float
    edited_rows: int
    truncated: dict[Setting, int] = field(default_factory=dict)
    cheapest: pd.Series | None = None


def fit_on_split(
    split: TimeSplit,
    config: Config,
    features: list[str],
    row_weights: pd.Series | None = None,
) -> tuple[FraudModel, float]:
    """Fit the configured model on the training fold and pick its threshold.

    Parameters
    ----------
    split
        Chronological folds of a feature table.
    config
        Experiment configuration (model, resampling, threshold strategy).
    features
        Model input columns.
    row_weights
        Optional training weight per index label of ``split.train``, applied
        to the rows kept by resampling on top of the class weight. SMOTE
        creates rows without a source label, so it cannot be combined with
        row weights.

    Returns
    -------
    tuple
        The fitted model and the threshold chosen on the validation fold.
    """
    folds = prepare_modeling_folds(
        split, features, config.data.target, config.resampling, config.seed
    )
    if row_weights is not None:
        if config.resampling.method == "smote":
            raise ValueError("Row weights cannot be combined with SMOTE.")
        weights = row_weights.reindex(folds.train.X.index)
        if weights.isna().any():
            raise ValueError("Provide a weight for every training row.")
        folds = replace(folds, train=with_row_weights(folds.train, weights))
    model = fit_model(
        config.model.name,
        folds.train,
        folds.X_validation,
        folds.y_validation,
        config.model.params,
        seed=config.seed,
    )
    choice = select_threshold(
        folds.y_validation,
        model.predict_scores(folds.X_validation),
        config.evaluation,
        split.validation["amount"],
    )
    return model, choice.threshold


def _fit_reference(
    table: pd.DataFrame, config: Config, features: list[str]
) -> tuple[FraudModel, float, TimeSplit]:
    split = time_split(table, config.split, config.data.time_column)
    model, threshold = fit_on_split(split, config, features)
    return model, threshold, split


def _spread_truncations(
    df: pd.DataFrame,
    perturbed: PerturbedLog,
    transfers: pd.Index,
    n_steps: int,
    first_step: int,
    time_column: str,
) -> int:
    parts = sequence_lengths(perturbed).reindex(transfers)
    spread = np.minimum(n_steps, parts.to_numpy())
    start = df.loc[transfers, time_column].to_numpy() - spread + 1
    return int((start < first_step).sum())


def _spread_logs(
    df: pd.DataFrame,
    transfers: pd.Index,
    parts: tuple[int, ...],
    steps: tuple[int, ...],
    cap: float | None,
    first_step: int,
    time_column: str,
) -> tuple[dict[Setting, PerturbedLog], dict[Setting, int]]:
    logs: dict[Setting, PerturbedLog] = {}
    truncated: dict[Setting, int] = {}
    for m in parts:
        split = split_transfers(df, transfers, m, cap)
        for s in steps:
            logs[(m, s)] = spread_parts(split, s, first_step, time_column)
            truncated[(m, s)] = _spread_truncations(
                df, split, transfers, s, first_step, time_column
            )
    return logs, truncated


def _chain_logs(
    df: pd.DataFrame,
    transfers: pd.Index,
    hops: tuple[int, ...],
    steps: tuple[int, ...],
    first_step: int,
    time_column: str,
) -> tuple[dict[Setting, PerturbedLog], dict[Setting, int]]:
    logs: dict[Setting, PerturbedLog] = {}
    truncated: dict[Setting, int] = {}
    for k in hops:
        routed = route_through_mules(df, transfers, k)
        for s in steps:
            logs[(k, s)] = spread_parts(routed, s, first_step, time_column)
            truncated[(k, s)] = _spread_truncations(
                df, routed, transfers, s, first_step, time_column
            )
    return logs, truncated


def _network_logs(
    df: pd.DataFrame,
    transfers: pd.Index,
    thefts: tuple[int, ...],
    hops: tuple[int, ...],
    steps: tuple[int, ...],
    chains: tuple[int, ...],
    concentrations: tuple[float, ...] | None,
    first_step: int,
    config: Config,
    hop_spreads: tuple[int, ...] | None = None,
) -> tuple[dict[Setting, PerturbedLog], dict[Setting, int]]:
    time_column = config.data.time_column
    logs: dict[Setting, PerturbedLog] = {}
    truncated: dict[Setting, int] = {}
    alphas = concentrations or (math.inf,)
    spreads = hop_spreads or (0,)
    for q, k, r, alpha, d in product(thefts, hops, chains, alphas, spreads):
        routed = route_through_network(
            df,
            transfers,
            q,
            k,
            config.data.target,
            time_column,
            r,
            alpha,
            config.seed,
            d,
        )
        for s in steps:
            key: tuple = (q, k, s, r)
            key += () if concentrations is None else (alpha,)
            key += () if hop_spreads is None else (d,)
            logs[key] = spread_parts(routed, s, first_step, time_column)
            truncated[key] = _spread_truncations(
                df, routed, transfers, s, first_step, time_column
            )
    axes = [thefts, hops, steps, chains]
    if concentrations is not None:
        axes.append(concentrations)
    if hop_spreads is not None:
        axes.append(hop_spreads)
    order = list(product(*axes))
    return {key: logs[key] for key in order}, {key: truncated[key] for key in order}


def _combined_logs(
    df: pd.DataFrame,
    transfers: pd.Index,
    parts: tuple[int, ...],
    steps: tuple[int, ...],
    delays: tuple[int, ...],
    cap: float | None,
    bounds: StepBoundaries,
    config: Config,
) -> tuple[dict[Setting, PerturbedLog], dict[Setting, int]]:
    time_column = config.data.time_column
    cash_outs = paired_cash_outs(df, transfers, config.data.target, time_column)
    moved = df.loc[cash_outs, time_column]
    logs: dict[Setting, PerturbedLog] = {}
    truncated: dict[Setting, int] = {}
    for m in parts:
        split = split_transfers(df, transfers, m, cap)
        for s in steps:
            spread = _spread_truncations(
                df, split, transfers, s, bounds.test_start, time_column
            )
            for d in delays:
                logs[(m, s, d)] = spread_and_delay(
                    df,
                    transfers,
                    m,
                    s,
                    d,
                    cap,
                    bounds.test_start,
                    bounds.test_end,
                    config.data.target,
                    time_column,
                )
                late = int((moved + d > bounds.test_end).sum())
                truncated[(m, s, d)] = spread + late
    return logs, truncated


def response_budget(
    parts: tuple[int, ...], steps: tuple[int, ...], delays: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Sorted grid values of a best response, with the unedited setting added."""
    return (
        tuple(sorted({1, *parts})),
        tuple(sorted({1, *steps})),
        tuple(sorted({0, *delays})),
    )


def _with_cheapest_counts(table: pd.DataFrame, cheapest: pd.Series) -> pd.DataFrame:
    counts = best_response_summary(cheapest)["cheapest_edit"]
    return table.assign(
        cheapest_for=[counts.get(key, 0) for key in table.index.tolist()]
    )


def _account_columns(
    fold: pd.DataFrame,
    scores: np.ndarray,
    target: str,
    time_column: str,
    decays: tuple[float, ...] | None = None,
) -> dict[str, float]:
    report = account_ranking_report(fold, scores, target, time_column=time_column)
    columns = {
        "mule_accounts": math.nan if report is None else report["mule_accounts"],
        "mule_share": math.nan if report is None else report["mule_share"],
    }
    for aggregation in AGGREGATIONS:
        values = {} if report is None else report[aggregation]
        for metric in ("pr_auc", "r_precision"):
            name = f"account_{metric}_{aggregation}"
            columns[name] = values.get(metric, math.nan)
    if decays is not None:
        grid = decay_grid(fold, scores, decays, target, time_column)
        for decay in decay_values(decays):
            columns[f"{DECAY_COLUMN_PREFIX}{decay:g}"] = (
                math.nan if grid is None else float(grid.loc[decay, "pr_auc"])
            )
    return columns


def evasion_from_config(
    df: pd.DataFrame,
    config: Config,
    strategy: str = "amount-splitting",
    values: tuple[int, ...] | None = None,
    cap: float | None = None,
    steps: tuple[int, ...] | None = None,
    delays: tuple[int, ...] | None = None,
    hops: tuple[int, ...] | None = None,
    chains: tuple[int, ...] | None = None,
    concentrations: tuple[float, ...] | None = None,
    hop_spreads: tuple[int, ...] | None = None,
) -> EvasionOutput:
    """Fit the detector and score the test fold under one evasion strategy.

    Parameters
    ----------
    df
        Raw transactions in PaySim layout.
    config
        Experiment configuration.
    strategy
        Key of :data:`STRATEGIES`.
    values
        Settings of the strategy parameter, one row each: the minimum number
        of parts per fraudulent test transfer, the cash-out delay in steps,
        the number of intermediate accounts of a mule chain, or the number
        of thefts per receiving account. Defaults to :data:`DEFAULT_VALUES`.
        One part without a cap, a delay of 0, 0 intermediate accounts, and 1
        theft per account leave the log unchanged. For ``mule-network`` the
        values are the thefts per network.
    cap
        Largest amount of a part for the splitting strategies, or ``None``.
    steps
        Numbers of consecutive steps the parts occupy, for
        ``spread-splitting`` and ``spread-and-delay``, or the hops of a
        chain, for ``mule-chain`` and ``mule-network``; crossed with
        ``values``. Defaults to :data:`DEFAULT_SPREAD_STEPS`.
    delays
        Cash-out delays of ``spread-and-delay`` and ``best-response``,
        crossed with ``values`` and ``steps``. Defaults to
        :data:`DEFAULT_COMBINED_DELAYS`.
    hops
        Numbers of shared intermediate accounts of ``mule-network``, crossed
        with ``values`` and ``steps``. Defaults to
        :data:`DEFAULT_NETWORK_HOPS`.
    chains
        Numbers of parallel chains of ``mule-network``, crossed with the
        other settings. Defaults to :data:`DEFAULT_NETWORK_CHAINS`.
    concentrations
        Dirichlet concentrations of the shares of the parts of
        ``mule-network``, crossed with the other settings as a further index
        level ``concentration``; ``math.inf`` stands for equal parts. All
        parts are equal, without the level, when ``None``.
    hop_spreads
        Spreads :math:`d` of the chain lengths of ``mule-network``, crossed
        with the other settings as a further index level ``hop_spread``: each
        chain draws its number of intermediate accounts uniformly from
        :math:`k` to :math:`k + d`. All chains have :math:`k` accounts,
        without the level, when ``None``.

    Returns
    -------
    EvasionOutput
        Results indexed by the strategy parameters.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown evasion strategy: {strategy!r}.")
    values = DEFAULT_VALUES[strategy] if values is None else values
    steps = DEFAULT_SPREAD_STEPS if steps is None else steps
    delays = DEFAULT_COMBINED_DELAYS if delays is None else delays
    hops = DEFAULT_NETWORK_HOPS if hops is None else hops
    chains = DEFAULT_NETWORK_CHAINS if chains is None else chains
    if strategy == "best-response":
        values, steps, delays = response_budget(values, steps, delays)
    seed_everything(config.seed)
    time_column = config.data.time_column
    target = config.data.target
    features = feature_columns(config.features)
    table = build_features(df, config.features, time_column)
    model, threshold, split = _fit_reference(table, config, features)
    bounds = split.boundaries
    transfers = fraud_transfers_in(df, bounds, target, time_column)
    truncated: dict[Setting, int] = {}
    logs: dict[Setting, PerturbedLog]
    if strategy == "amount-splitting":
        edited = transfers
        logs = {m: split_transfers(df, transfers, m, cap) for m in values}
    elif strategy == "mule-chain":
        edited = transfers
        logs, truncated = _chain_logs(
            df, transfers, values, steps, bounds.test_start, time_column
        )
    elif strategy == "shared-mule":
        edited = transfers.append(paired_cash_outs(df, transfers, target, time_column))
        logs = {
            q: share_receiving_accounts(df, transfers, q, target, time_column)
            for q in values
        }
    elif strategy == "mule-network":
        edited = transfers.append(paired_cash_outs(df, transfers, target, time_column))
        logs, truncated = _network_logs(
            df,
            transfers,
            values,
            hops,
            steps,
            chains,
            concentrations,
            bounds.test_start,
            config,
            hop_spreads,
        )
    elif strategy == "spread-splitting":
        edited = transfers
        logs, truncated = _spread_logs(
            df, transfers, values, steps, cap, bounds.test_start, time_column
        )
    elif strategy in _GRID_STRATEGIES:
        edited = transfers.append(paired_cash_outs(df, transfers, target, time_column))
        logs, truncated = _combined_logs(
            df, transfers, values, steps, delays, cap, bounds, config
        )
    else:
        edited = paired_cash_outs(df, transfers, target, time_column)
        moved = df.loc[edited, time_column]
        logs = {
            d: delay_cash_outs(df, edited, d, bounds.test_end, time_column)
            for d in values
        }
        truncated = {d: int((moved + d > bounds.test_end).sum()) for d in values}
    extra = None
    if strategy in _SHARED_ACCOUNT_STRATEGIES:
        extra = partial(
            _account_columns,
            target=target,
            time_column=time_column,
            decays=config.evaluation.account_decays,
        )
    result, detected = evaluate_with_detections(
        model,
        threshold,
        logs,
        fraud_events(df, target, time_column),
        bounds,
        lambda log: build_features(log, config.features, time_column),
        features,
        target,
        time_column,
        extra,
    )
    names = STRATEGIES[strategy]
    if strategy == "mule-network" and concentrations is not None:
        names = (*names, "concentration")
    if strategy == "mule-network" and hop_spreads is not None:
        names = (*names, "hop_spread")
    if len(names) > 1:
        result.index = pd.MultiIndex.from_tuples(result.index, names=names)
    else:
        result.index.name = names[0]
    cheapest = None
    if strategy == "best-response":
        cheapest = best_response(detected)
        result = _with_cheapest_counts(result, cheapest)
    return EvasionOutput(strategy, result, threshold, len(edited), truncated, cheapest)


FEATURE_GROUPS: tuple[str, ...] = (
    "balance",
    "network",
    "second_order",
    "window",
    "pass_through",
)
FULL_FEATURES = "all"


def without_group(features: FeaturesConfig, group: str) -> FeaturesConfig:
    """Feature switches with one group of :data:`FEATURE_GROUPS` disabled.

    Raises
    ------
    ValueError
        If the group is unknown or already disabled, in which case the
        ablation would refit the same model.
    """
    if group not in FEATURE_GROUPS:
        raise ValueError(f"Unknown feature group: {group!r}.")
    enabled = {
        "balance": features.balance_features,
        "network": features.network_features,
        "second_order": features.second_order_network,
        "window": features.window_steps > 0,
        "pass_through": features.pass_through_steps > 0,
    }
    if not enabled[group]:
        raise ValueError(f"The {group} feature group is already disabled.")
    if group == "balance":
        return replace(features, balance_features=False)
    if group == "network":
        return replace(features, network_features=False)
    if group == "second_order":
        return replace(features, second_order_network=False)
    if group == "window":
        return replace(features, window_steps=0)
    return replace(features, pass_through_steps=0)


def group_settings(
    features: FeaturesConfig, groups: tuple[str, ...]
) -> dict[str, FeaturesConfig]:
    """Full feature set followed by one setting per disabled group.

    Returns
    -------
    dict
        ``"all"`` mapped to ``features``, then ``"no_<group>"`` for each
        group in ``groups``, in the order given.
    """
    if not groups:
        raise ValueError("groups must not be empty.")
    settings = {FULL_FEATURES: features}
    for group in dict.fromkeys(groups):
        settings[f"no_{group}"] = without_group(features, group)
    return settings


def feature_ablation(
    df: pd.DataFrame,
    config: Config,
    strategy: str,
    settings: Mapping[Any, FeaturesConfig],
    level: str = "features",
    values: tuple[int, ...] | None = None,
    cap: float | None = None,
    steps: tuple[int, ...] | None = None,
    delays: tuple[int, ...] | None = None,
    hops: tuple[int, ...] | None = None,
    chains: tuple[int, ...] | None = None,
    concentrations: tuple[float, ...] | None = None,
    hop_spreads: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Repeat one stress test under several feature sets, refitting each time.

    Parameters
    ----------
    df, config, strategy, values, cap, steps, delays, hops, chains
        As for :func:`evasion_from_config`.
    concentrations, hop_spreads
        As for :func:`evasion_from_config`.
    settings
        Feature switches keyed by setting label, one refit of the model and
        threshold each, for example from :func:`group_settings`.
    level
        Name of the index level that holds the setting labels.

    Returns
    -------
    pandas.DataFrame
        The tables of :func:`evasion_from_config` stacked under a leading
        ``level``, with the number of model inputs in a ``n_features``
        column and the validation threshold of each refit in a
        ``threshold`` column.
    """
    if not settings:
        raise ValueError("settings must not be empty.")
    tables = {}
    for key, features in settings.items():
        output = evasion_from_config(
            df,
            replace(config, features=features),
            strategy,
            values,
            cap,
            steps,
            delays,
            hops,
            chains,
            concentrations,
            hop_spreads,
        )
        tables[key] = output.table.assign(
            n_features=len(feature_columns(features)), threshold=output.threshold
        )
    return pd.concat(tables, names=[level])


def window_ablation(
    df: pd.DataFrame,
    config: Config,
    strategy: str,
    windows: tuple[int, ...],
    values: tuple[int, ...] | None = None,
    cap: float | None = None,
    steps: tuple[int, ...] | None = None,
    delays: tuple[int, ...] | None = None,
    hops: tuple[int, ...] | None = None,
    chains: tuple[int, ...] | None = None,
    concentrations: tuple[float, ...] | None = None,
    hop_spreads: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Repeat one stress test per window length of the transfer aggregates.

    The special case of :func:`feature_ablation` in which only
    ``features.window_steps`` changes.

    Parameters
    ----------
    df, config, strategy, values, cap, steps, delays, hops, chains
        As for :func:`evasion_from_config`.
    concentrations, hop_spreads
        As for :func:`evasion_from_config`.
    windows
        Window lengths :math:`h`, one refit each; 0 disables the group.

    Returns
    -------
    pandas.DataFrame
        The output of :func:`feature_ablation` with a leading
        ``window_steps`` level.
    """
    if not windows:
        raise ValueError("windows must not be empty.")
    settings = {h: replace(config.features, window_steps=h) for h in windows}
    return feature_ablation(
        df,
        config,
        strategy,
        settings,
        "window_steps",
        values,
        cap,
        steps,
        delays,
        hops,
        chains,
        concentrations,
        hop_spreads,
    )


def save_ablation(
    table: pd.DataFrame,
    config: Config,
    strategy: str,
    output_dir: Path,
    settings: dict[str, Any],
    synthetic: bool = False,
    kind: str = "window",
    features: Mapping[Any, FeaturesConfig] | None = None,
) -> dict[str, Path]:
    """Write an ablation table and its run metadata.

    Files are named ``evasion_<strategy>_<kind>_ablation``; ``features``,
    when given, records the feature switches of every setting.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"evasion_{strategy.replace('-', '_')}_{kind}_ablation"
    paths = {
        "csv": output_dir / f"{stem}.csv",
        "markdown": output_dir / f"{stem}.md",
        "run": output_dir / f"{stem}_run.json",
    }
    table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(table))
    run: dict[str, Any] = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "strategy": strategy,
        "settings": settings,
        "threshold_strategy": config.evaluation.threshold_strategy,
    }
    if features is not None:
        run["features"] = {
            str(key): {**asdict(value), "history_roles": list(value.history_roles)}
            for key, value in features.items()
        }
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def save_window_ablation(
    table: pd.DataFrame,
    config: Config,
    strategy: str,
    output_dir: Path,
    settings: dict[str, Any],
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the window ablation table and its run metadata."""
    return save_ablation(table, config, strategy, output_dir, settings, synthetic)


_TRUNCATION_KEYS = {
    "delayed-cash-out": "truncated_delays",
    "spread-splitting": "truncated_spreads",
    "spread-and-delay": "truncated_edits",
    "best-response": "truncated_edits",
    "mule-chain": "truncated_spreads",
    "mule-network": "truncated_spreads",
}


def _setting_label(key: Setting) -> str:
    return ",".join(map(str, key)) if isinstance(key, tuple) else str(key)


def _cheapest_table(cheapest: pd.Series) -> pd.DataFrame:
    edits = [edit if edit is not None else (pd.NA,) * 3 for edit in cheapest]
    table = pd.DataFrame(
        edits, index=cheapest.index, columns=list(STRATEGIES["best-response"])
    )
    return table.astype("Int64")


def save_evasion(
    output: EvasionOutput,
    config: Config,
    output_dir: Path,
    settings: dict[str, Any],
    synthetic: bool = False,
) -> dict[str, Path]:
    """Write the result table and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "evasion_" + output.strategy.replace("-", "_")
    paths = {
        "csv": output_dir / f"{stem}.csv",
        "markdown": output_dir / f"{stem}.md",
        "run": output_dir / f"{stem}_run.json",
    }
    output.table.to_csv(paths["csv"])
    paths["markdown"].write_text(markdown_table(output.table))
    run = {
        "package_version": __version__,
        "synthetic_data": synthetic,
        "seed": config.seed,
        "model": config.model.name,
        "strategy": output.strategy,
        "settings": settings,
        "threshold_strategy": config.evaluation.threshold_strategy,
        "threshold": output.threshold,
        "edited_test_rows": output.edited_rows,
    }
    if output.truncated:
        key = _TRUNCATION_KEYS[output.strategy]
        run[key] = {_setting_label(k): v for k, v in output.truncated.items()}
    if output.cheapest is not None:
        paths["events"] = output_dir / f"{stem}_events.csv"
        _cheapest_table(output.cheapest).to_csv(paths["events"])
        summary = best_response_summary(output.cheapest)
        summary["cheapest_edit"] = {
            _setting_label(k): v for k, v in summary["cheapest_edit"].items()
        }
        run["best_response"] = summary
    paths["run"].write_text(json.dumps(run, indent=2) + "\n")
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of the ``evasion`` command."""
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="YAML configuration file (default: %(default)s).",
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=None,
        help="YAML model section, such as best_params.yaml, replacing the config's.",
    )
    parser.add_argument(
        "--strategy",
        choices=sorted(STRATEGIES),
        default="amount-splitting",
        help="Evasion strategy (default: %(default)s).",
    )
    parser.add_argument(
        "--parts",
        type=int,
        nargs="+",
        default=None,
        metavar="M",
        help="Minimum parts per fraudulent transfer, for the splitting strategies"
        f" (default: {list(DEFAULT_VALUES['amount-splitting'])}, or"
        f" {list(DEFAULT_VALUES['spread-splitting'])} for spread-splitting and"
        f" {list(DEFAULT_VALUES['spread-and-delay'])} for spread-and-delay,"
        f" {list(DEFAULT_VALUES['best-response'])} for best-response). The"
        " best response always adds the unedited setting (1, 1, 0).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=None,
        metavar="S",
        help="Consecutive steps the parts occupy, for spread-splitting,"
        " spread-and-delay and best-response, or the hops of a chain, for"
        f" mule-chain and mule-network (default: {list(DEFAULT_SPREAD_STEPS)}).",
    )
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=None,
        metavar="D",
        help="Cash-out delays in steps, for delayed-cash-out"
        f" (default: {list(DEFAULT_VALUES['delayed-cash-out'])}),"
        " spread-and-delay and best-response"
        f" (default: {list(DEFAULT_COMBINED_DELAYS)}).",
    )
    parser.add_argument(
        "--hops",
        type=int,
        nargs="+",
        default=None,
        metavar="K",
        help="Intermediate accounts per fraudulent transfer, for mule-chain"
        f" (default: {list(DEFAULT_VALUES['mule-chain'])}), or shared"
        " intermediate accounts per network, for mule-network"
        f" (default: {list(DEFAULT_NETWORK_HOPS)}).",
    )
    parser.add_argument(
        "--chains",
        type=int,
        nargs="+",
        default=None,
        metavar="R",
        help="Parallel chains of each network, for mule-network"
        f" (default: {list(DEFAULT_NETWORK_CHAINS)}).",
    )
    parser.add_argument(
        "--concentration",
        type=float,
        nargs="+",
        default=None,
        metavar="ALPHA",
        help="Dirichlet concentrations of the shares of a theft sent through each"
        " chain, for mule-network; inf for equal parts (default: equal parts only).",
    )
    parser.add_argument(
        "--hop-spread",
        type=int,
        nargs="+",
        default=None,
        metavar="D",
        help="Spreads of the chain lengths, for mule-network: each chain draws its"
        " number of intermediate accounts from K to K + D (default: equal lengths).",
    )
    parser.add_argument(
        "--decays",
        type=float,
        nargs="+",
        default=None,
        metavar="GAMMA",
        help="Decays in [0, 1) of the account score propagated along transfers,"
        " for shared-mule and mule-network (default: evaluation.account_decays).",
    )
    parser.add_argument(
        "--thefts",
        type=int,
        nargs="+",
        default=None,
        metavar="Q",
        help="Thefts collected by one receiving account, for shared-mule"
        f" (default: {list(DEFAULT_VALUES['shared-mule'])}), or by one network,"
        f" for mule-network (default: {list(DEFAULT_VALUES['mule-network'])}).",
    )
    parser.add_argument(
        "--cap",
        type=float,
        default=None,
        help="Largest amount of a part for the splitting strategies; transfers"
        " are split further to respect it.",
    )
    parser.add_argument(
        "--window-steps",
        type=int,
        nargs="+",
        default=None,
        metavar="H",
        help="Repeat the test once per window length of the transfer aggregates"
        " (0 for none) and write the window ablation table instead.",
    )
    parser.add_argument(
        "--ablate",
        choices=FEATURE_GROUPS,
        nargs="+",
        default=None,
        metavar="GROUP",
        help="Repeat the test with each of these feature groups disabled"
        f" ({', '.join(FEATURE_GROUPS)}) and write the feature ablation table"
        " instead.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <paths.artifacts>/evasion).",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        metavar="N",
        help="Run on N synthetic rows instead of the PaySim file.",
    )


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    given = {
        "delayed-cash-out": args.delays,
        "mule-chain": args.hops,
        "shared-mule": args.thefts,
        "mule-network": args.thefts,
    }.get(args.strategy, args.parts)
    values = DEFAULT_VALUES[args.strategy] if given is None else tuple(given)
    settings: dict[str, Any] = {STRATEGIES[args.strategy][0]: list(values)}
    if args.strategy == "mule-network":
        hops = DEFAULT_NETWORK_HOPS if args.hops is None else tuple(args.hops)
        settings["hops"] = list(hops)
    if "steps" in STRATEGIES[args.strategy]:
        steps = DEFAULT_SPREAD_STEPS if args.steps is None else tuple(args.steps)
        settings["steps"] = list(steps)
    if args.strategy == "mule-network":
        chains = DEFAULT_NETWORK_CHAINS if args.chains is None else args.chains
        settings["chains"] = list(chains)
        if args.concentration is not None:
            # JSON has no infinity
            settings["concentration"] = [
                alpha if math.isfinite(alpha) else str(alpha)
                for alpha in args.concentration
            ]
        if args.hop_spread is not None:
            if min(args.hop_spread) < 0:
                raise ValueError("--hop-spread values must be non-negative.")
            settings["hop_spread"] = list(args.hop_spread)
    if args.strategy in _GRID_STRATEGIES:
        delays = DEFAULT_COMBINED_DELAYS if args.delays is None else args.delays
        settings["delay"] = list(delays)
    if args.strategy == "best-response":
        grid = response_budget(values, tuple(settings["steps"]), tuple(delays))
        settings.update(zip(STRATEGIES[args.strategy], map(list, grid), strict=True))
    if args.strategy not in _NOT_SPLITTING:
        settings["cap"] = args.cap
    if args.strategy in _SHARED_ACCOUNT_STRATEGIES and args.decays is not None:
        settings["decays"] = list(args.decays)
    return settings


def _log_ablation(table: pd.DataFrame, markdown: Path) -> None:
    level = table.index.names[0]
    recall = table["event_recall"].groupby(level=level, sort=False).min()
    logger.info(
        "Lowest event recall per %s setting: %s; table in %s",
        level,
        ", ".join(f"{key}: {r:.3f}" for key, r in recall.items()),
        markdown,
    )


def _run_group_ablation(
    df: pd.DataFrame,
    config: Config,
    args: argparse.Namespace,
    settings: dict[str, Any],
    grid: tuple[tuple[float, ...] | None, ...],
    target: Path,
) -> None:
    if args.window_steps is not None:
        if len(args.window_steps) != 1:
            raise ValueError("With --ablate, give a single --window-steps value.")
        features = replace(config.features, window_steps=args.window_steps[0])
        config = replace(config, features=features)
        settings["window_steps"] = args.window_steps[0]
    groups = tuple(args.ablate)
    feature_sets = group_settings(config.features, groups)
    values, steps, delays, hops, chains, concentrations, hop_spreads = grid
    table = feature_ablation(
        df,
        config,
        args.strategy,
        feature_sets,
        "features",
        values,
        args.cap,
        steps,
        delays,
        hops,
        chains,
        concentrations,
        hop_spreads,
    )
    settings["ablate"] = list(groups)
    paths = save_ablation(
        table,
        config,
        args.strategy,
        target,
        settings,
        args.synthetic_rows is not None,
        "feature",
        feature_sets,
    )
    _log_ablation(table, paths["markdown"])


def run_from_args(args: argparse.Namespace) -> int:
    """Execute the ``evasion`` command from parsed arguments."""
    config = load_config(args.config)
    if args.params is not None:
        config = replace(config, model=load_model_override(args.params))
    if args.decays is not None:
        evaluation = replace(config.evaluation, account_decays=tuple(args.decays))
        config = replace(config, evaluation=evaluation)
    df = load_dataset(config, args.synthetic_rows)
    settings = _settings(args)
    names = STRATEGIES[args.strategy]
    values = tuple(settings[names[0]])
    steps = settings.get("steps")
    steps = None if steps is None else tuple(steps)
    delays = None
    if args.strategy in _GRID_STRATEGIES:
        delays = tuple(settings["delay"])
    hops = chains = concentrations = hop_spreads = None
    if args.strategy == "mule-network":
        hops, chains = tuple(settings["hops"]), tuple(settings["chains"])
        if args.concentration is not None:
            concentrations = tuple(args.concentration)
        if args.hop_spread is not None:
            hop_spreads = tuple(settings["hop_spread"])
    target = args.output or config.paths.artifacts / "evasion"
    synthetic = args.synthetic_rows is not None
    if args.ablate is not None:
        grid = (values, steps, delays, hops, chains, concentrations, hop_spreads)
        _run_group_ablation(df, config, args, settings, grid, target)
        return 0
    if args.window_steps is not None:
        windows = tuple(args.window_steps)
        table = window_ablation(
            df,
            config,
            args.strategy,
            windows,
            values,
            args.cap,
            steps,
            delays,
            hops,
            chains,
            concentrations,
            hop_spreads,
        )
        settings["window_steps"] = list(windows)
        paths = save_window_ablation(
            table, config, args.strategy, target, settings, synthetic
        )
        _log_ablation(table, paths["markdown"])
        return 0
    output = evasion_from_config(
        df,
        config,
        args.strategy,
        values,
        args.cap,
        steps,
        delays,
        hops,
        chains,
        concentrations,
        hop_spreads,
    )
    paths = save_evasion(output, config, target, settings, synthetic)
    if output.cheapest is not None:
        summary = best_response_summary(output.cheapest)
        logger.info(
            "Event recall under the best response at threshold %.4g: %.3f"
            " (%d of %d events); table in %s",
            output.threshold,
            summary["event_recall"],
            summary["detected_events"],
            summary["events"],
            paths["markdown"],
        )
        return 0
    recall = output.table["event_recall"]
    names = output.table.index.names
    logger.info(
        "Event recall at threshold %.4g: %s; table in %s",
        output.threshold,
        ", ".join(
            f"{'/'.join(names)}={_setting_label(v)}: {r:.3f}" for v, r in recall.items()
        ),
        paths["markdown"],
    )
    return 0

"""Typed experiment configuration loaded from YAML."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

from fraud_detection.data.schema import TRANSACTION_TYPES

ResamplingMethod = Literal["none", "undersample", "smote", "class_weight"]
ThresholdStrategy = Literal["cost", "target_recall", "amount_cost", "conformal_recall"]


class ConfigError(ValueError):
    """Raised when a configuration file is missing keys or has invalid values."""


@dataclass(frozen=True)
class PathsConfig:
    """Input and output locations, relative to the working directory."""

    raw_data: Path
    artifacts: Path
    figures: Path


@dataclass(frozen=True)
class DataConfig:
    """Column roles of the transaction log.

    ``id_columns`` are account identifiers used to build point-in-time
    aggregates and never passed to a model; ``drop_columns`` are removed
    before feature construction.
    """

    target: str
    time_column: str
    id_columns: tuple[str, ...] = ()
    drop_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeaturesConfig:
    """Switches for optional feature groups, used for ablation runs.

    ``history_length`` is the number of earlier transactions of each account
    in ``history_roles`` that are appended as lag columns; zero disables them.
    ``network_features`` adds the point-in-time features of
    :mod:`fraud_detection.features.network`. It defaults to off so that feature
    schemas saved before the group existed keep their meaning.
    ``second_order_network`` adds the number of accounts two transfers
    upstream of each side of the transaction, from the same module.
    ``window_steps`` is the window :math:`h` of the transfer aggregates of
    :mod:`fraud_detection.features.window`; zero disables them.
    ``pass_through_steps`` is the window :math:`h` of the share of received
    transfers that an account has sent on, see
    :mod:`fraud_detection.features.pass_through`; zero disables the group.
    """

    balance_features: bool = True
    history_length: int = 0
    history_roles: tuple[str, ...] = ("orig", "dest")
    network_features: bool = False
    second_order_network: bool = False
    window_steps: int = 0
    pass_through_steps: int = 0

    def __post_init__(self) -> None:
        if self.history_length < 0:
            raise ConfigError("history_length must be non-negative.")
        if self.window_steps < 0:
            raise ConfigError("window_steps must be non-negative.")
        if self.pass_through_steps < 0:
            raise ConfigError("pass_through_steps must be non-negative.")
        unknown = set(self.history_roles) - {"orig", "dest"}
        if unknown:
            raise ConfigError(f"Unknown history roles: {sorted(unknown)}.")


@dataclass(frozen=True)
class SplitConfig:
    """Fractions of the distinct ``step`` values in each chronological period.

    The fractions refer to steps, not rows, and must sum to one.
    """

    train_fraction: float
    validation_fraction: float
    test_fraction: float

    def __post_init__(self) -> None:
        fractions = (self.train_fraction, self.validation_fraction, self.test_fraction)
        if any(f <= 0 for f in fractions):
            raise ConfigError("Split fractions must be strictly positive.")
        if not math.isclose(sum(fractions), 1.0, abs_tol=1e-9):
            raise ConfigError(
                f"Split fractions must sum to 1, got {sum(fractions):.6f}."
            )


@dataclass(frozen=True)
class ResamplingConfig:
    """Rebalancing of the training fold.

    ``sampling_strategy`` is the target ratio of positives to negatives for
    undersampling and SMOTE, and sets ``scale_pos_weight`` for
    ``class_weight``. Validation and test folds are never rebalanced.
    """

    method: ResamplingMethod = "none"
    sampling_strategy: float = 1.0

    def __post_init__(self) -> None:
        if self.method not in get_args(ResamplingMethod):
            raise ConfigError(f"Unknown resampling method: {self.method!r}.")
        if not 0 < self.sampling_strategy <= 1:
            raise ConfigError("sampling_strategy must be in (0, 1].")


@dataclass(frozen=True)
class ModelConfig:
    """Model family, as a key of ``models.base.MODEL_REGISTRY``, and its parameters."""

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationConfig:
    """Threshold rule and misclassification costs.

    With ``threshold_strategy="cost"`` the threshold minimises
    ``cost_false_negative * FN + cost_false_positive * FP`` on validation;
    with ``"target_recall"`` it is the highest threshold whose validation
    recall reaches ``target_recall``; with ``"amount_cost"`` it minimises the
    missed fraud amount plus ``review_cost`` per alert; with
    ``"conformal_recall"`` it is the split-conformal order statistic of the
    validation fraud scores whose expected test recall is at least
    ``target_recall`` under exchangeability. ``bootstrap_resamples``
    block bootstrap replicates (resampling whole steps) give intervals at
    ``confidence_level`` in the model comparison; zero disables them.
    ``review_capacity``, when set, is the number of alerts that can be reviewed
    per step; training then also evaluates the top-k-per-step policy of
    :mod:`fraud_detection.evaluation.capacity` under that budget.
    ``review_capacity_profile``, which applies only when ``review_capacity``
    is set, compares the flat budget with an hour-of-day profile of the same daily
    budget: ``"alert_matched"`` follows the validation alerts per hour, and
    24 non-negative weights give an operator profile (see
    :mod:`fraud_detection.evaluation.capacity_profile`).
    ``review_time_by_type`` (relative mean review time per transaction type)
    and ``review_time_cv`` (coefficient of variation of a random factor, drawn
    ``review_time_draws`` times), which also apply only when
    ``review_capacity`` is set, compare the review queue under unequal review
    times with the equal-time queue (see
    :mod:`fraud_detection.evaluation.review_times`). The comparison of review
    orders uses the times of ``review_time_by_type`` when they are set (see
    :mod:`fraud_detection.evaluation.review_order`).
    ``review_max_waits``, which also applies only when ``review_capacity`` is
    set, lists maximum waits in steps after which an alert is reviewed ahead
    of the expected-loss order (see
    :mod:`fraud_detection.evaluation.bounded_waiting`).
    ``review_delay_cost``, which also applies only when ``review_capacity`` is
    set, is the cost of one unit of fraud amount that waits one step for its
    review, on the scale of the misclassification costs. Training then
    compares the cost-optimal threshold with one that also counts the delay
    (see :mod:`fraud_detection.evaluation.queue_threshold`).
    ``review_delay_cost_grid`` and ``review_capacity_grid``, which apply only
    when ``review_delay_cost`` takes effect, list further delay costs and
    budgets at which that threshold is recomputed (see
    :mod:`fraud_detection.evaluation.queue_sensitivity`).
    ``review_team_sizes``, which also applies only when ``review_capacity`` is
    set, lists numbers of reviewers who share the budget equally, compared
    with a single server of the same rate under those review times (see
    :mod:`fraud_detection.evaluation.review_team`).
    ``audit_sample_size``, when set, is the number of unflagged test rows
    audited at random in ``audit_strata`` score strata; training then
    estimates the recall of the threshold from the alerts and the audit alone
    (see :mod:`fraud_detection.evaluation.audit_sampling`).
    ``audit_target_half_width``, when set, treats that audit as a pilot and
    also reports the audit size that would give a recall interval of this
    half-width.
    ``joint_choice_resamples``, which applies only when ``review_delay_cost``
    takes effect, is the number of block bootstrap resamples of the validation
    fold on which the joint review policy is chosen again, so that the
    interval of its test cost difference includes the variation of the choice
    (see :mod:`fraud_detection.evaluation.joint_policy_choice`); zero disables
    it.
    ``account_decays``, when set, lists decays in [0, 1) at which the
    propagated account score is also evaluated, next to 0 (the maximum) and
    the default decay (see :mod:`fraud_detection.evaluation.account_ranking`).
    """

    threshold_strategy: ThresholdStrategy = "cost"
    cost_false_positive: float = 1.0
    cost_false_negative: float = 1.0
    target_recall: float = 0.9
    review_cost: float = 1.0
    bootstrap_resamples: int = 0
    confidence_level: float = 0.95
    review_capacity: int | None = None
    review_capacity_profile: str | tuple[float, ...] | None = None
    review_time_by_type: Mapping[str, float] | None = None
    review_time_cv: float | None = None
    review_time_draws: int = 200
    review_team_sizes: tuple[int, ...] | None = None
    review_max_waits: tuple[int, ...] | None = None
    review_delay_cost: float | None = None
    review_delay_cost_grid: tuple[float, ...] | None = None
    review_capacity_grid: tuple[int, ...] | None = None
    audit_sample_size: int | None = None
    audit_strata: int = 4
    audit_target_half_width: float | None = None
    joint_choice_resamples: int = 0
    account_decays: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.threshold_strategy not in get_args(ThresholdStrategy):
            raise ConfigError(
                f"Unknown threshold strategy: {self.threshold_strategy!r}."
            )
        if self.cost_false_positive < 0 or self.cost_false_negative < 0:
            raise ConfigError("Misclassification costs must be non-negative.")
        if not 0 < self.target_recall <= 1:
            raise ConfigError("target_recall must be in (0, 1].")
        if not self.review_cost > 0:
            raise ConfigError("review_cost must be positive.")
        if self.bootstrap_resamples < 0:
            raise ConfigError("bootstrap_resamples must be non-negative.")
        if not 0 < self.confidence_level < 1:
            raise ConfigError("confidence_level must be in (0, 1).")
        if self.review_capacity is not None and (
            isinstance(self.review_capacity, bool)
            or not isinstance(self.review_capacity, int)
            or self.review_capacity < 1
        ):
            raise ConfigError("review_capacity must be a positive integer or null.")
        self._check_capacity_profile()
        self._check_review_times()
        self._check_integer_list("review_team_sizes", "positive", 1)
        self._check_integer_list("review_max_waits", "non-negative", 0)
        self._check_integer_list("review_capacity_grid", "positive", 1)
        self._check_delay_cost_grid()
        self._check_account_decays()
        if (
            isinstance(self.joint_choice_resamples, bool)
            or not isinstance(self.joint_choice_resamples, int)
            or self.joint_choice_resamples < 0
        ):
            raise ConfigError("joint_choice_resamples must be a non-negative integer.")
        if self.review_delay_cost is not None and not _is_positive_number(
            self.review_delay_cost
        ):
            raise ConfigError("review_delay_cost must be positive or null.")
        if self.audit_sample_size is not None and (
            isinstance(self.audit_sample_size, bool)
            or not isinstance(self.audit_sample_size, int)
            or self.audit_sample_size < 2
        ):
            raise ConfigError("audit_sample_size must be an integer of at least 2.")
        if (
            isinstance(self.audit_strata, bool)
            or not isinstance(self.audit_strata, int)
            or self.audit_strata < 1
        ):
            raise ConfigError("audit_strata must be a positive integer.")
        if self.audit_target_half_width is not None and not (
            0 < self.audit_target_half_width < 1
        ):
            raise ConfigError("audit_target_half_width must be in (0, 1) or null.")

    def _check_capacity_profile(self) -> None:
        profile = self.review_capacity_profile
        if profile is None:
            return
        if isinstance(profile, str):
            if profile != "alert_matched":
                raise ConfigError(
                    "review_capacity_profile must be 'alert_matched', 24 weights, "
                    "or null."
                )
            return
        weights = tuple(profile)
        if (
            len(weights) != 24
            or not all(
                isinstance(w, int | float) and not isinstance(w, bool) and w >= 0
                for w in weights
            )
            or sum(weights) <= 0
        ):
            raise ConfigError(
                "review_capacity_profile weights must be 24 non-negative numbers, "
                "not all zero."
            )
        object.__setattr__(self, "review_capacity_profile", weights)

    def _check_review_times(self) -> None:
        by_type = self.review_time_by_type
        if by_type is not None:
            if not isinstance(by_type, Mapping) or not by_type:
                raise ConfigError("review_time_by_type must be a mapping or null.")
            unknown = set(by_type) - set(TRANSACTION_TYPES)
            if unknown:
                raise ConfigError(
                    f"Unknown types in review_time_by_type: {sorted(unknown)}."
                )
            if not all(_is_positive_number(v) for v in by_type.values()):
                raise ConfigError("review_time_by_type values must be positive.")
        if self.review_time_cv is not None and not _is_positive_number(
            self.review_time_cv
        ):
            raise ConfigError("review_time_cv must be positive or null.")
        if (
            isinstance(self.review_time_draws, bool)
            or not isinstance(self.review_time_draws, int)
            or self.review_time_draws < 1
        ):
            raise ConfigError("review_time_draws must be a positive integer.")

    def _check_delay_cost_grid(self) -> None:
        values = self.review_delay_cost_grid
        if values is None:
            return
        if (
            not isinstance(values, list | tuple)
            or not values
            or not all(_is_positive_number(v) for v in values)
        ):
            raise ConfigError(
                "review_delay_cost_grid must be a list of positive numbers or null."
            )
        object.__setattr__(self, "review_delay_cost_grid", tuple(values))

    def _check_account_decays(self) -> None:
        values = self.account_decays
        if values is None:
            return
        if (
            not isinstance(values, list | tuple)
            or not values
            or not all(
                isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v < 1
                for v in values
            )
        ):
            raise ConfigError("account_decays must be a list of numbers in [0, 1).")
        object.__setattr__(self, "account_decays", tuple(float(v) for v in values))

    def _check_integer_list(self, name: str, kind: str, minimum: int) -> None:
        values = getattr(self, name)
        if values is None:
            return
        if (
            not isinstance(values, list | tuple)
            or not values
            or not all(
                isinstance(n, int) and not isinstance(n, bool) and n >= minimum
                for n in values
            )
        ):
            raise ConfigError(f"{name} must be a list of {kind} integers or null.")
        object.__setattr__(self, name, tuple(values))


def _is_positive_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


@dataclass(frozen=True)
class TuningConfig:
    """Optuna search settings used by ``fraud-detection tune``.

    The search runs on the training and validation periods only; see
    :mod:`fraud_detection.tuning.optuna_search` for the fold layout.
    """

    n_trials: int = 50
    n_splits: int = 4
    gap_steps: int = 0
    early_stopping_rounds: int = 50
    timeout: float | None = None

    def __post_init__(self) -> None:
        if self.n_trials < 1 or self.n_splits < 1:
            raise ConfigError("n_trials and n_splits must be at least 1.")
        if self.gap_steps < 0:
            raise ConfigError("gap_steps must be non-negative.")
        if self.early_stopping_rounds < 1:
            raise ConfigError("early_stopping_rounds must be at least 1.")
        if self.timeout is not None and self.timeout <= 0:
            raise ConfigError("timeout must be positive when set.")


@dataclass(frozen=True)
class TrackingConfig:
    """MLflow tracking settings.

    ``tracking_uri`` and ``artifact_location`` fall back to the MLflow
    defaults (``MLFLOW_TRACKING_URI`` or a local SQLite store) when ``None``.
    """

    enabled: bool = False
    tracking_uri: str | None = None
    experiment_name: str = "paysim-fraud-detection"
    artifact_location: str | None = None
    log_model: bool = True

    def __post_init__(self) -> None:
        if not self.experiment_name:
            raise ConfigError("experiment_name must not be empty.")


@dataclass(frozen=True)
class MonitoringConfig:
    """Drift and change-detection settings.

    ``psi_bins`` is the number of reference-quantile bins of the population
    stability index. ``ph_delta`` and ``ph_threshold`` are the Page-Hinkley
    allowance and alarm threshold, in reference standard deviations, used by
    the drift command and by the drift-triggered retraining policy.
    """

    psi_bins: int = 10
    ph_delta: float = 0.5
    ph_threshold: float = 5.0

    def __post_init__(self) -> None:
        if isinstance(self.psi_bins, bool) or self.psi_bins < 2:
            raise ConfigError("psi_bins must be an integer of at least 2.")
        if self.ph_delta < 0:
            raise ConfigError("ph_delta must be non-negative.")
        if self.ph_threshold <= 0:
            raise ConfigError("ph_threshold must be positive.")


@dataclass(frozen=True)
class Config:
    """Complete run configuration, as read by :func:`load_config`."""

    seed: int
    paths: PathsConfig
    data: DataConfig
    features: FeaturesConfig
    split: SplitConfig
    resampling: ResamplingConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    tuning: TuningConfig = field(default_factory=TuningConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    try:
        value = raw[key]
    except KeyError as exc:
        raise ConfigError(f"Missing configuration section: {key!r}.") from exc
    if not isinstance(value, Mapping):
        raise ConfigError(f"Section {key!r} must be a mapping.")
    return value


def _build(cls: type, values: Mapping[str, Any], section: str) -> Any:
    try:
        return cls(**values)
    except TypeError as exc:
        raise ConfigError(f"Invalid keys in section {section!r}: {exc}") from exc


def config_from_dict(raw: Mapping[str, Any], base_dir: Path | None = None) -> Config:
    """Build a :class:`Config` from a parsed mapping.

    Parameters
    ----------
    raw
        Mapping with the same structure as ``configs/default.yaml``.
    base_dir
        Directory that relative paths are resolved against. Paths are left
        relative when ``None``.

    Returns
    -------
    Config
        Validated, immutable configuration.
    """
    root = base_dir or Path()
    paths = {k: root / Path(v) for k, v in _section(raw, "paths").items()}

    data = dict(_section(raw, "data"))
    for key in ("id_columns", "drop_columns"):
        data[key] = tuple(data.get(key) or ())

    features = dict(raw.get("features") or {})
    if "history_roles" in features:
        features["history_roles"] = tuple(features["history_roles"])

    model = dict(_section(raw, "model"))
    model["params"] = dict(model.get("params") or {})

    return Config(
        seed=int(raw.get("seed", 42)),
        paths=_build(PathsConfig, paths, "paths"),
        data=_build(DataConfig, data, "data"),
        features=_build(FeaturesConfig, features, "features"),
        split=_build(SplitConfig, _section(raw, "split"), "split"),
        resampling=_build(ResamplingConfig, raw.get("resampling") or {}, "resampling"),
        model=_build(ModelConfig, model, "model"),
        evaluation=_build(EvaluationConfig, raw.get("evaluation") or {}, "evaluation"),
        tuning=_build(TuningConfig, raw.get("tuning") or {}, "tuning"),
        tracking=_build(TrackingConfig, raw.get("tracking") or {}, "tracking"),
        monitoring=_build(MonitoringConfig, raw.get("monitoring") or {}, "monitoring"),
    )


def load_config(path: str | Path, base_dir: Path | None = None) -> Config:
    """Read and validate a YAML configuration file.

    Parameters
    ----------
    path
        Path to the YAML file.
    base_dir
        Directory for resolving relative paths. Defaults to the parent of the
        ``configs`` directory, which is the repository root for the default layout.

    Returns
    -------
    Config
        Validated, immutable configuration.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path} does not contain a YAML mapping.")
    if base_dir is None:
        base_dir = path.resolve().parent.parent
    return config_from_dict(raw, base_dir=base_dir)


def load_model_override(path: str | Path) -> ModelConfig:
    """Read a model section written by ``fraud-detection tune``.

    Parameters
    ----------
    path
        YAML file with a ``model`` mapping holding ``name`` and ``params``.

    Returns
    -------
    ModelConfig
        Model family and parameters that replace ``config.model``.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path} does not contain a YAML mapping.")
    model = dict(_section(raw, "model"))
    if "name" not in model:
        raise ConfigError(f"{path}: the model section needs a name.")
    model["params"] = dict(model.get("params") or {})
    return _build(ModelConfig, model, "model")

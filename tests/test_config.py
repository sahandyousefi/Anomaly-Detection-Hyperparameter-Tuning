from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from fraud_detection.config import (
    ConfigError,
    MonitoringConfig,
    config_from_dict,
    load_config,
)
from fraud_detection.monitoring import change_detection
from fraud_detection.monitoring.drift import DEFAULT_BINS

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


@pytest.fixture
def raw_config() -> dict:
    with DEFAULT_CONFIG.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_default_config_loads() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.data.target == "isFraud"
    assert cfg.data.id_columns == ("nameOrig", "nameDest")
    assert cfg.model.params["max_depth"] == 7
    assert (
        cfg.paths.raw_data
        == REPO_ROOT / "data/raw/PS_20174392719_1491204439457_log.csv"
    )


def test_relative_paths_kept_without_base_dir(raw_config: dict) -> None:
    cfg = config_from_dict(raw_config)
    assert not cfg.paths.artifacts.is_absolute()


def test_config_is_immutable() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    with pytest.raises(AttributeError):
        cfg.seed = 0  # type: ignore[misc]


def test_split_fractions_must_sum_to_one(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["split"]["test_fraction"] = 0.30
    with pytest.raises(ConfigError, match="sum to 1"):
        config_from_dict(raw)


def test_split_fractions_must_be_positive(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["split"].update(train_fraction=1.0, validation_fraction=0.0, test_fraction=0.0)
    with pytest.raises(ConfigError, match="strictly positive"):
        config_from_dict(raw)


def test_unknown_resampling_method_rejected(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["resampling"]["method"] = "oversample_everything"
    with pytest.raises(ConfigError, match="resampling method"):
        config_from_dict(raw)


def test_negative_cost_rejected(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["cost_false_negative"] = -1
    with pytest.raises(ConfigError, match="non-negative"):
        config_from_dict(raw)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("bootstrap_resamples", -1, "bootstrap_resamples"),
        ("confidence_level", 1.0, "confidence_level"),
        ("confidence_level", 0.0, "confidence_level"),
    ],
)
def test_bootstrap_settings_validated(
    raw_config: dict, key: str, value: float, message: str
) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"][key] = value
    with pytest.raises(ConfigError, match=message):
        config_from_dict(raw)


@pytest.mark.parametrize("value", [0, -3, 2.5, True])
def test_review_capacity_validated(raw_config: dict, value: object) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["review_capacity"] = value
    with pytest.raises(ConfigError, match="review_capacity"):
        config_from_dict(raw)


def test_review_capacity_defaults_to_none(raw_config: dict) -> None:
    assert config_from_dict(raw_config).evaluation.review_capacity is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("audit_sample_size", 1),
        ("audit_sample_size", 50.5),
        ("audit_sample_size", True),
        ("audit_strata", 0),
        ("audit_strata", 2.0),
        ("audit_target_half_width", 0.0),
        ("audit_target_half_width", 1.0),
    ],
)
def test_audit_settings_validated(raw_config: dict, key: str, value: object) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"][key] = value
    with pytest.raises(ConfigError, match=key):
        config_from_dict(raw)


@pytest.mark.parametrize(
    "profile", ["shifts", [1.0] * 23, [1.0] * 23 + [-1.0], [0] * 24, [True] * 24]
)
def test_capacity_profile_validated(raw_config: dict, profile: object) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["review_capacity_profile"] = profile
    with pytest.raises(ConfigError, match="review_capacity_profile"):
        config_from_dict(raw)


def test_capacity_profile_weights_become_a_tuple(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["review_capacity_profile"] = [1] * 24
    profile = config_from_dict(raw).evaluation.review_capacity_profile
    assert profile == (1,) * 24


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("review_time_cv", 0.0),
        ("review_time_cv", True),
        ("review_time_cv", "high"),
        ("review_delay_cost", 0.0),
        ("review_delay_cost", -1.0),
        ("review_delay_cost_grid", []),
        ("review_delay_cost_grid", [1e-6, 0.0]),
        ("review_delay_cost_grid", 1e-6),
        ("review_time_draws", 0),
        ("review_time_draws", 1.5),
        ("review_time_by_type", {}),
        ("review_time_by_type", [1.0]),
        ("review_time_by_type", {"WIRE": 1.0}),
        ("review_time_by_type", {"TRANSFER": -1.0}),
    ],
)
def test_review_time_settings_validated(
    raw_config: dict, key: str, value: object
) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"][key] = value
    with pytest.raises(ConfigError, match=key):
        config_from_dict(raw)


@pytest.mark.parametrize(
    "key", ["review_team_sizes", "review_max_waits", "review_capacity_grid"]
)
@pytest.mark.parametrize("values", [[], [-1], [2, 1.5], [True], 3])
def test_review_integer_lists_validated(
    raw_config: dict, key: str, values: object
) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"][key] = values
    with pytest.raises(ConfigError, match=key):
        config_from_dict(raw)


def test_zero_allowed_for_waits_but_not_for_team_sizes(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["review_max_waits"] = [0, 6]
    assert config_from_dict(raw).evaluation.review_max_waits == (0, 6)
    raw["evaluation"]["review_team_sizes"] = [0]
    with pytest.raises(ConfigError, match="review_team_sizes"):
        config_from_dict(raw)


def test_review_team_sizes_become_a_tuple(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["review_team_sizes"] = [2, 3]
    assert config_from_dict(raw).evaluation.review_team_sizes == (2, 3)


def test_audit_can_be_disabled(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["audit_sample_size"] = None
    assert config_from_dict(raw).evaluation.audit_sample_size is None


def test_missing_section_reported(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    del raw["split"]
    with pytest.raises(ConfigError, match="'split'"):
        config_from_dict(raw)


def test_unexpected_key_reported(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["data"]["label"] = "isFraud"
    with pytest.raises(ConfigError, match="'data'"):
        config_from_dict(raw)


def test_features_section_is_optional(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    del raw["features"]
    assert config_from_dict(raw).features.balance_features is True


def test_balance_features_can_be_disabled(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["features"]["balance_features"] = False
    assert config_from_dict(raw).features.balance_features is False


def test_monitoring_section_matches_module_defaults() -> None:
    monitoring = load_config(DEFAULT_CONFIG).monitoring
    assert monitoring == MonitoringConfig()
    assert monitoring.psi_bins == DEFAULT_BINS
    assert monitoring.ph_delta == change_detection.DEFAULT_DELTA
    assert monitoring.ph_threshold == change_detection.DEFAULT_THRESHOLD


def test_monitoring_section_is_optional(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    del raw["monitoring"]
    assert config_from_dict(raw).monitoring == MonitoringConfig()


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("psi_bins", 1, "psi_bins"),
        ("psi_bins", True, "psi_bins"),
        ("ph_delta", -0.1, "ph_delta"),
        ("ph_threshold", 0.0, "ph_threshold"),
    ],
)
def test_monitoring_settings_validated(
    raw_config: dict, key: str, value: object, match: str
) -> None:
    raw = deepcopy(raw_config)
    raw["monitoring"][key] = value
    with pytest.raises(ConfigError, match=match):
        config_from_dict(raw)


@pytest.mark.parametrize("value", [[], [1.0], [-0.1], [0.5, True], 0.5])
def test_account_decays_validated(raw_config: dict, value: object) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["account_decays"] = value
    with pytest.raises(ConfigError, match="account_decays"):
        config_from_dict(raw)


def test_account_decays_become_floats(raw_config: dict) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["account_decays"] = [0, 0.5]
    assert config_from_dict(raw).evaluation.account_decays == (0.0, 0.5)
    raw["evaluation"]["account_decays"] = None
    assert config_from_dict(raw).evaluation.account_decays is None


@pytest.mark.parametrize("value", [-1, 1.5, True, "10"])
def test_joint_choice_resamples_validated(raw_config: dict, value: object) -> None:
    raw = deepcopy(raw_config)
    raw["evaluation"]["joint_choice_resamples"] = value
    with pytest.raises(ConfigError, match="joint_choice_resamples"):
        config_from_dict(raw)

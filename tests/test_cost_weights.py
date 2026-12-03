import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import FeaturesConfig, ResamplingConfig, SplitConfig
from fraud_detection.data.cost_weights import amount_cost_weights, weight_by_amount
from fraud_detection.data.resample import (
    ResampledFold,
    prepare_modeling_folds,
    with_row_weights,
)
from fraud_detection.data.split import time_split
from fraud_detection.data.synthetic import generate_paysim_like
from fraud_detection.features.build import build_features, feature_columns
from fraud_detection.models.base import fit_model

FAST = {"n_estimators": 40, "max_depth": 3, "learning_rate": 0.3, "n_jobs": 1}


def test_weights_are_proportional_to_cost_with_mean_one():
    y = np.array([0, 0, 1, 1])
    w = amount_cost_weights(
        y, [50.0, 10.0, 300.0, 600.0], review_cost=100.0, clip_quantile=1.0
    )
    assert w.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(w / w[0], [1.0, 1.0, 3.0, 6.0])


def test_fraud_amounts_are_capped_at_the_quantile():
    y = np.array([0, 1, 1, 1, 1])
    amounts = [1.0, 100.0, 200.0, 300.0, 10_000.0]
    w = amount_cost_weights(y, amounts, review_cost=10.0, clip_quantile=0.5)
    # Median fraud amount is 250, so the two largest frauds share the cap
    np.testing.assert_allclose(w / w[0], [1.0, 10.0, 20.0, 25.0, 25.0])


def test_all_legitimate_rows_get_equal_weight():
    w = amount_cost_weights(np.zeros(3, dtype=int), [1.0, 5.0, 9.0], review_cost=2.0)
    np.testing.assert_allclose(w, 1.0)


@pytest.mark.parametrize(
    ("y", "amounts", "review_cost", "q"),
    [
        ([0, 1], [1.0], 1.0, 0.99),
        ([0, 2], [1.0, 2.0], 1.0, 0.99),
        ([0, 1], [1.0, -2.0], 1.0, 0.99),
        ([0, 1], [1.0, 2.0], 0.0, 0.99),
        ([0, 1], [1.0, 2.0], 1.0, 0.0),
    ],
)
def test_invalid_inputs_raise(y, amounts, review_cost, q):
    with pytest.raises(ValueError):
        amount_cost_weights(np.array(y), np.array(amounts), review_cost, q)


def test_row_weights_multiply_the_class_weight():
    fold = ResampledFold(
        pd.DataFrame({"x": [0.0, 1.0, 2.0]}), pd.Series([0, 1, 1]), 4.0
    )
    weighted = with_row_weights(fold, [2.0, 0.5, 1.0])
    np.testing.assert_allclose(weighted.sample_weight, [2.0, 2.0, 4.0])
    np.testing.assert_allclose(fold.sample_weight, [1.0, 4.0, 4.0])


@pytest.mark.parametrize("weights", [[1.0, 1.0], [1.0, -1.0, 1.0], [0.0, 0.0, 0.0]])
def test_row_weights_are_validated(weights):
    fold = ResampledFold(pd.DataFrame({"x": [0.0, 1.0, 2.0]}), pd.Series([0, 1, 1]))
    with pytest.raises(ValueError):
        with_row_weights(fold, weights)


def test_weighted_booster_differs_from_unweighted():
    df = generate_paysim_like(n_rows=4_000, fraud_rate=0.03, n_steps=100, seed=11)
    features = feature_columns(FeaturesConfig())
    table = build_features(df, FeaturesConfig())
    split = time_split(table, SplitConfig(0.7, 0.15, 0.15))
    folds = prepare_modeling_folds(split, features, "isFraud", ResamplingConfig("none"))
    amounts = split.train.loc[folds.train.X.index, "amount"]
    weighted = weight_by_amount(folds.train, amounts, review_cost=100.0)
    args = (folds.X_validation, folds.y_validation, FAST)
    plain = fit_model("xgboost", folds.train, *args).predict_scores(folds.X_test)
    costly = fit_model("xgboost", weighted, *args).predict_scores(folds.X_test)
    assert not np.allclose(plain, costly)
    logistic = fit_model(
        "logistic_regression", weighted, folds.X_validation, folds.y_validation
    )
    assert np.isfinite(logistic.predict_scores(folds.X_test)).all()

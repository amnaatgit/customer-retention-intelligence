"""Model artifact and prediction-behavior checks."""
import os
import joblib
import pandas as pd
import pytest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(os.path.join(BASE, "models", "churn_model.pkl"))


@pytest.fixture(scope="module")
def test_split():
    return joblib.load(os.path.join(BASE, "models", "_test.pkl"))


def test_bundle_has_required_keys(bundle):
    for key in ["model", "scaler", "features", "name", "needs_scaling", "opt_threshold"]:
        assert key in bundle


def test_optimal_threshold_is_a_valid_probability(bundle):
    assert 0.0 < bundle["opt_threshold"] < 1.0


def test_predictions_are_valid_probabilities(bundle, test_split):
    model, scaler = bundle["model"], bundle["scaler"]
    Xte = test_split["X_test"]
    Xin = scaler.transform(Xte) if bundle["needs_scaling"] else Xte
    proba = model.predict_proba(Xin)[:, 1]
    assert (proba >= 0).all() and (proba <= 1).all()
    assert len(proba) == len(Xte)


def test_model_beats_random_guessing(bundle, test_split):
    from sklearn.metrics import roc_auc_score
    model, scaler = bundle["model"], bundle["scaler"]
    Xte, yte = test_split["X_test"], test_split["y_test"]
    Xin = scaler.transform(Xte) if bundle["needs_scaling"] else Xte
    proba = model.predict_proba(Xin)[:, 1]
    assert roc_auc_score(yte, proba) > 0.75  # well above the 0.5 random baseline


def test_feature_list_matches_scaler_expectation(bundle):
    # the scaler was fit on exactly these columns, in this order
    if hasattr(bundle["scaler"], "feature_names_in_"):
        assert list(bundle["scaler"].feature_names_in_) == bundle["features"]

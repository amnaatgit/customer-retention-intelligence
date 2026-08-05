"""Data integrity checks for the processed datasets."""
import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    return pd.read_csv(os.path.join(BASE, "data", name))


def test_raw_has_expected_shape():
    df = _load("telco_churn.csv")
    assert len(df) == 7043
    assert "Churn" in df.columns


def test_scored_has_no_nulls_in_key_columns():
    df = _load("telco_scored.csv")
    key_cols = ["ChurnProb", "AnnualValue", "ValueAtRisk", "RiskBand", "ValueBand", "Action", "Segment"]
    for col in key_cols:
        assert col in df.columns, f"missing column: {col}"
        assert df[col].isna().sum() == 0, f"unexpected nulls in {col}"


def test_churn_probability_is_a_valid_probability():
    df = _load("telco_scored.csv")
    assert df["ChurnProb"].between(0, 1).all()


def test_risk_and_value_bands_are_well_formed():
    df = _load("telco_scored.csv")
    assert set(df["RiskBand"].unique()) <= {"Low", "Medium", "High"}
    assert set(df["ValueBand"].unique()) <= {"Low", "Mid", "High"}


def test_segments_are_the_four_expected_ones():
    df = _load("telco_segmented.csv")
    assert set(df["Segment"].unique()) == {"Champions", "At-Risk High-Value", "Vulnerable New", "Steady Low-Value"}


def test_customer_id_is_unique_across_pipeline_stages():
    for name in ["telco_churn.csv", "telco_clean.csv", "telco_scored.csv", "telco_segmented.csv"]:
        df = _load(name)
        assert df["customerID"].is_unique, f"duplicate customerID in {name}"

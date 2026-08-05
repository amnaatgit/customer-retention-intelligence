"""Programmatic scoring service for the retention model.
Run: uvicorn app.api:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(
    title="Customer Retention Intelligence API",
    description="Scores a customer's churn probability and recommends a retention action.",
    version="1.0.0",
)

_bundle = joblib.load(os.path.join(BASE, "models", "churn_model.pkl"))
_model, _scaler, _feats = _bundle["model"], _bundle["scaler"], _bundle["features"]
_opt_t = _bundle.get("opt_threshold", 0.5)

_scored = pd.read_csv(os.path.join(BASE, "data", "telco_scored.csv"))
_VALUE_Q50 = float(_scored["AnnualValue"].quantile(0.5))
_VALUE_Q80 = float(_scored["AnnualValue"].quantile(0.8))
_VALUE_MAX = float(_scored["AnnualValue"].max()) + 1

_SVC_COLS = ["PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
             "TechSupport", "StreamingTV", "StreamingMovies"]

_DROP = ["customerID", "Churn", "ChurnFlag", "Cluster", "Segment", "TenureGroup"]


class Customer(BaseModel):
    gender: str = Field(examples=["Female"])
    SeniorCitizen: int = Field(examples=[0], ge=0, le=1)
    Partner: str = Field(examples=["Yes"])
    Dependents: str = Field(examples=["No"])
    tenure: int = Field(examples=[12], ge=0, le=100)
    PhoneService: str = Field(examples=["Yes"])
    MultipleLines: str = Field(examples=["No"])
    InternetService: str = Field(examples=["Fiber optic"])
    OnlineSecurity: str = Field(examples=["No"])
    OnlineBackup: str = Field(examples=["Yes"])
    DeviceProtection: str = Field(examples=["No"])
    TechSupport: str = Field(examples=["No"])
    StreamingTV: str = Field(examples=["Yes"])
    StreamingMovies: str = Field(examples=["No"])
    Contract: str = Field(examples=["Month-to-month"])
    PaperlessBilling: str = Field(examples=["Yes"])
    PaymentMethod: str = Field(examples=["Electronic check"])
    MonthlyCharges: float = Field(examples=[89.5], ge=0)
    TotalCharges: float = Field(examples=[1074.0], ge=0)


class ScoreResponse(BaseModel):
    churn_probability: float
    risk_band: str
    value_band: str
    recommended_action: str
    annual_value: float
    value_at_risk: float
    decision_threshold: float


def _risk_band(p: float) -> str:
    if p >= 0.66: return "High"
    if p >= 0.33: return "Medium"
    return "Low"


def _value_band(v: float) -> str:
    if v <= _VALUE_Q50: return "Low"
    if v <= _VALUE_Q80: return "Mid"
    return "High"


def _action(risk: str, value: str) -> str:
    if risk == "High" and value == "High": return "Urgent Save"
    if risk == "High" and value == "Mid": return "Proactive Offer"
    if risk == "High": return "Automated Winback"
    if risk == "Medium" and value == "High": return "VIP Monitor"
    if risk == "Medium": return "Nurture"
    return "Maintain"


def _engineer(row: dict) -> pd.DataFrame:
    d = dict(row)
    num_services = sum(1 for c in _SVC_COLS if d.get(c) == "Yes")
    d["NumServices"] = num_services
    d["AvgMonthlySpend"] = d["MonthlyCharges"]
    d["SpendPerService"] = d["MonthlyCharges"] / (num_services + 1)
    d["TenureYears"] = d["tenure"] / 12
    d["CLV"] = d["MonthlyCharges"] * d["tenure"]
    return pd.DataFrame([d])


@app.get("/health")
def health():
    return {"status": "ok", "model": _bundle["name"], "n_features": len(_feats)}


@app.post("/predict", response_model=ScoreResponse)
def predict(customer: Customer):
    raw = customer.model_dump()
    enriched = _engineer(raw)
    X = pd.get_dummies(enriched, drop_first=True).reindex(columns=_feats, fill_value=0)
    Xin = _scaler.transform(X) if _bundle["needs_scaling"] else X
    prob = float(_model.predict_proba(Xin)[:, 1][0])

    annual_value = raw["MonthlyCharges"] * 12
    risk = _risk_band(prob)
    value = _value_band(annual_value)

    return ScoreResponse(
        churn_probability=round(prob, 4),
        risk_band=risk,
        value_band=value,
        recommended_action=_action(risk, value),
        annual_value=round(annual_value, 2),
        value_at_risk=round(prob * annual_value, 2),
        decision_threshold=round(_opt_t, 2),
    )

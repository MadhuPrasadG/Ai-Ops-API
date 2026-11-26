import json
import os
import subprocess
import sys

# 1. Auto-install required packages if missing
REQUIRED = ["numpy", "pandas", "scikit-learn", "joblib", "fastapi", "uvicorn", "pydantic"]
for pkg in REQUIRED:
    mod_name = "sklearn" if pkg == "scikit-learn" else pkg
    try:
        __import__(mod_name)
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from typing import Any, Dict, List
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = "aiops_dataset/aiops_enterprise_dataset.csv"
BUNDLE_FILE = "aiops_models_bundle.joblib"

CAT_FEATURES = ["region", "environment", "os", "service", "instance_type", "log_level", "log_message", "http_status_code"]
TARGET_COLS = ["incident_type", "is_anomaly", "incident_severity", "incident_next_30m"]
ID_COLS = ["timestamp", "record_id", "server_id"]
TS_FEATURES = ["cpu_usage_pct", "cpu_lag1", "cpu_lag2", "cpu_roll_mean_3", "cpu_roll_std_3", "cpu_load_1m", "cpu_temp_c", "request_rate_rps", "active_pods", "thread_count"]


def clean_telemetry(df: pd.DataFrame, is_training: bool = False) -> pd.DataFrame:
    out = df.drop_duplicates().copy() if is_training else df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)
        if is_training:
            out = out.dropna(subset=["timestamp"]).sort_values(["timestamp", "server_id"]).reset_index(drop=True)

    for c in [col for col in CAT_FEATURES if col in out.columns]:
        out[c] = out[c].astype("string").str.strip().str.lower().replace(["nan", "unknown", "not_recorded", "--", ""], pd.NA)
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)

    if is_training:
        for t in ["incident_type", "incident_severity"]:
            if t in out.columns:
                out[t] = out[t].astype("string").str.strip().str.lower().replace(["nan", "unknown", "not_recorded", "--", ""], pd.NA)
        if "incident_severity" in out.columns:
            out["incident_severity"] = out["incident_severity"].fillna("none")

    num_features = [c for c in out.columns if c not in CAT_FEATURES + TARGET_COLS + ID_COLS]
    for c in num_features:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if is_training:
        for t in ["is_anomaly", "incident_next_30m"]:
            if t in out.columns:
                out[t] = pd.to_numeric(out[t], errors="coerce")

    for c in [col for col in num_features if col.endswith("_pct")]:
        out.loc[(out[c] < 0) | (out[c] > 100), c] = np.nan
    for c in [col for col in num_features if not col.endswith("_pct") and col != "cpu_temp_c"]:
        out.loc[out[c] < 0, c] = np.nan
    if "cpu_temp_c" in out.columns:
        out.loc[(out["cpu_temp_c"] < 0) | (out["cpu_temp_c"] > 120), "cpu_temp_c"] = np.nan
    if "network_latency_ms" in out.columns:
        out.loc[out["network_latency_ms"] > 800, "network_latency_ms"] = np.nan
    if "response_time_ms" in out.columns:
        out.loc[out["response_time_ms"] > 2500, "response_time_ms"] = np.nan
    return out


def compute_ts_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "server_id" in out.columns and "timestamp" in out.columns:
        out["_idx"] = np.arange(len(out))
        out = out.sort_values(["server_id", "timestamp"])
        grp = out.groupby("server_id")["cpu_usage_pct"]
        out["cpu_lag1"] = grp.shift(1)
        out["cpu_lag2"] = grp.shift(2)
        out["cpu_roll_mean_3"] = grp.transform(lambda s: s.rolling(3, min_periods=1).mean())
        out["cpu_roll_std_3"] = grp.transform(lambda s: s.rolling(3, min_periods=1).std()).fillna(0.0)
        out = out.sort_values("_idx").drop(columns=["_idx"]).reset_index(drop=True)
    else:
        out["cpu_lag1"], out["cpu_lag2"] = np.nan, np.nan
        out["cpu_roll_mean_3"], out["cpu_roll_std_3"] = out["cpu_usage_pct"], 0.0
    return out


def build_or_load_bundle() -> dict:
    if os.path.exists(BUNDLE_FILE):
        print(f"Loaded existing model bundle: {BUNDLE_FILE}")
        return joblib.load(BUNDLE_FILE)

    print("Training all 5 AIOps models (runs once, then cached)...")
    df = clean_telemetry(pd.read_csv(DATA_FILE, low_memory=False), is_training=True)
    num_features = [c for c in df.columns if c not in CAT_FEATURES + TARGET_COLS + ID_COLS]
    feature_cols = num_features + CAT_FEATURES

    split_time = pd.Timestamp("2026-09-06 12:00:00+00:00")
    train_df = df[df["timestamp"] <= split_time].copy()
    test_df = df[df["timestamp"] > split_time + pd.Timedelta(minutes=30)].copy()

    def make_prep(scale: bool):
        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]) if scale else SimpleImputer(strategy="median")
        cat_pipe = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        return ColumnTransformer([("num", num_pipe, num_features), ("cat", cat_pipe, CAT_FEATURES)])

    anom_clf = Pipeline([("prep", make_prep(True)), ("m", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))]).fit(train_df[feature_cols], train_df["is_anomaly"].astype(int))
    type_clf = Pipeline([("prep", make_prep(False)), ("m", RandomForestClassifier(n_estimators=60, max_depth=18, class_weight="balanced_subsample", random_state=42, n_jobs=-1))]).fit(train_df[feature_cols], train_df["incident_type"].astype(str))
    sev_clf = Pipeline([("prep", make_prep(False)), ("m", RandomForestClassifier(n_estimators=60, max_depth=18, class_weight="balanced_subsample", random_state=42, n_jobs=-1))]).fit(train_df[feature_cols], train_df["incident_severity"].astype(str))

    tr_norm = train_df[(train_df["is_anomaly"] == 0) & (train_df["incident_next_30m"].notna())]
    te_norm = test_df[(test_df["is_anomaly"] == 0) & (test_df["incident_next_30m"].notna())]
    early_clf = Pipeline([("prep", make_prep(True)), ("m", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))]).fit(tr_norm[feature_cols], tr_norm["incident_next_30m"].astype(int))

    df_ts = compute_ts_features(df).sort_values(["server_id", "timestamp"])
    df_ts["target_cpu"] = df_ts.groupby("server_id")["cpu_usage_pct"].shift(-6)
    df_ts["ts_next"] = df_ts.groupby("server_id")["timestamp"].shift(-6)
    valid_ts = df_ts[df_ts["cpu_usage_pct"].notna() & df_ts["target_cpu"].notna() & ((df_ts["ts_next"] - df_ts["timestamp"]) == pd.Timedelta(minutes=30))]
    train_ts, test_ts = valid_ts[valid_ts["timestamp"] <= split_time], valid_ts[valid_ts["timestamp"] > split_time + pd.Timedelta(minutes=30)]
    cpu_reg = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=6, random_state=42).fit(train_ts[TS_FEATURES], train_ts["target_cpu"])

    metrics = {
        "anomaly_macro_f1": round(float(f1_score(test_df["is_anomaly"].astype(int), anom_clf.predict(test_df[feature_cols]), average="macro")), 4),
        "incident_type_macro_f1": round(float(f1_score(test_df["incident_type"].astype(str), type_clf.predict(test_df[feature_cols]), average="macro")), 4),
        "severity_macro_f1": round(float(f1_score(test_df["incident_severity"].astype(str), sev_clf.predict(test_df[feature_cols]), average="macro")), 4),
        "early_warning_pr_auc": round(float(average_precision_score(te_norm["incident_next_30m"].astype(int), early_clf.predict_proba(te_norm[feature_cols])[:, 1])), 4),
        "cpu_forecast_30m_mae": round(float(mean_absolute_error(test_ts["target_cpu"], cpu_reg.predict(test_ts[TS_FEATURES]))), 4),
    }
    print("Holdout Validation Metrics:", json.dumps(metrics, indent=2))

    bundle = {"feature_cols": feature_cols, "metrics": metrics, "models": {"anom": anom_clf, "type": type_clf, "sev": sev_clf, "early": early_clf, "cpu": cpu_reg}}
    joblib.dump(bundle, BUNDLE_FILE, compress=3)
    return bundle


BUNDLE = build_or_load_bundle()
app = FastAPI(title="Enterprise AIOps API", version="1.0.0")


class PredictRequest(BaseModel):
    records: List[Dict[str, Any]]
    early_warning_threshold: float = 0.65

@app.get("/", include_in_schema=False)
def root():
  return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "healthy", "metrics": BUNDLE["metrics"]}


@app.post("/predict")
def predict(req: PredictRequest):
    raw_df = pd.DataFrame(req.records)
    cleaned = clean_telemetry(raw_df, is_training=False)
    for col in BUNDLE["feature_cols"]:
        if col not in cleaned.columns:
            cleaned[col] = np.nan
    X = cleaned[BUNDLE["feature_cols"]]

    anom_prob = BUNDLE["models"]["anom"].predict_proba(X)[:, 1]
    anom_pred = (anom_prob >= 0.5).astype(int)
    type_pred = BUNDLE["models"]["type"].predict(X)
    sev_pred = BUNDLE["models"]["sev"].predict(X)
    early_prob = BUNDLE["models"]["early"].predict_proba(X)[:, 1]
    ts_df = compute_ts_features(cleaned)
    cpu_30m = np.clip(BUNDLE["models"]["cpu"].predict(ts_df[TS_FEATURES]), 0.0, 100.0)

    out = pd.DataFrame({
        "pred_is_anomaly": anom_pred,
        "pred_anomaly_prob": np.round(anom_prob, 4),
        "pred_incident_type": np.where(anom_pred == 0, "normal", type_pred),
        "pred_incident_severity": np.where(anom_pred == 0, "none", sev_pred),
        "pred_early_warning_prob_30m": np.round(early_prob, 4),
        "pred_early_warning_alert_30m": ((anom_pred == 0) & (early_prob >= req.early_warning_threshold)).astype(int),
        "pred_cpu_usage_pct_30m": np.round(cpu_30m, 2),
    })
    return {"count": len(out), "predictions": out.to_dict(orient="records")}


if __name__ == "__main__":
    print("\nStarting AIOps API -> Open http://localhost:8000/docs in your browser")
    uvicorn.run(app, host="0.0.0.0", port=8000)
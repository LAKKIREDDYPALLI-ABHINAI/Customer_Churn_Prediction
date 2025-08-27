import os, json
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Union
import joblib

def _load_artifacts(models_dir: str = "models"):
    model  = joblib.load(os.path.join(models_dir, "best_model.pkl"))
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    with open(os.path.join(models_dir, "feature_columns.json")) as f:
        feature_cols = json.load(f)
    with open(os.path.join(models_dir, "numeric_columns.json")) as f:
        numeric_cols = json.load(f)
    with open(os.path.join(models_dir, "decision_threshold.json")) as f:
        thr_info = json.load(f)
    threshold = float(thr_info.get("threshold", 0.5))
    return model, scaler, feature_cols, numeric_cols, threshold

def _prep_frame(df: pd.DataFrame, feature_cols: List[str], scaler, numeric_cols: List[str]) -> pd.DataFrame:
    # one-hot to match training
    df = pd.get_dummies(df, drop_first=True)
    # align columns
    df = df.reindex(columns=feature_cols, fill_value=0)
    # scale numeric columns as in training
    intersect = [c for c in numeric_cols if c in df.columns]
    if intersect:
        df[intersect] = scaler.transform(df[intersect])
    return df

def predict_single(sample: Dict[str, Any], models_dir: str = "models") -> Dict[str, Any]:
    model, scaler, feature_cols, numeric_cols, thr = _load_artifacts(models_dir)
    df = pd.DataFrame([sample])
    X = _prep_frame(df, feature_cols, scaler, numeric_cols)
    proba = float(model.predict_proba(X)[:, 1][0])
    pred  = int(proba >= thr)
    return {"prediction": pred, "probability": proba, "threshold": thr}

def predict_batch(df: pd.DataFrame, models_dir: str = "models") -> pd.DataFrame:
    model, scaler, feature_cols, numeric_cols, thr = _load_artifacts(models_dir)
    X = _prep_frame(df, feature_cols, scaler, numeric_cols)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= thr).astype(int)
    out = df.copy()
    out["churn_proba"] = proba
    out["churn_pred"] = pred
    return out

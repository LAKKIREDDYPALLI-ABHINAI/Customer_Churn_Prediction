import os, json
import numpy as np
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, recall_score, roc_auc_score, classification_report, confusion_matrix
)
from xgboost import XGBClassifier
from preprocess import load_and_clean, build_features, split_and_balance

def _rf_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        class_weight='balanced'
    )

def _xgb_model(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )

def _sweep_threshold(y_true, y_proba, lo=0.1, hi=0.9, step=0.01):
    best_thr, best_diff = 0.5, 1.0
    best_acc, best_rec = 0.0, 0.0
    thr = lo
    while thr < hi:
        y_pred_thr = (y_proba >= thr).astype(int)
        acc = accuracy_score(y_true, y_pred_thr)
        rec = recall_score(y_true, y_pred_thr)
        diff = abs(acc - rec)
        if diff < best_diff:
            best_thr, best_diff, best_acc, best_rec = thr, diff, acc, rec
        thr = round(thr + step, 4)
    return {"threshold": float(best_thr), "accuracy": float(best_acc), "recall": float(best_rec)}

def train_and_save(
    csv_path: str,
    models_dir: str = "models",
    label_col: str = "Churn",
    drop_customer_id: bool = True
) -> Dict[str, Any]:
    os.makedirs(models_dir, exist_ok=True)

    # 1) Load & preprocess
    df = load_and_clean(csv_path)
    X, y, scaler, feature_cols, num_cols = build_features(df, label_col=label_col, drop_customer_id=drop_customer_id)

    # 2) Split + SMOTE (training resampled)
    X_train_res, X_test, y_train_res, y_test, X_train, y_train = split_and_balance(X, y)

    # Class balance for XGB
    pos = int(np.sum(y_train_res == 1))
    neg = int(np.sum(y_train_res == 0))
    spw = (neg / max(pos, 1))

    # 3) Train both models
    rf = _rf_model()
    rf.fit(X_train_res, y_train_res)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_proba)

    xgb = _xgb_model(spw)
    xgb.fit(X_train_res, y_train_res)
    xgb_proba = xgb.predict_proba(X_test)[:, 1]
    xgb_auc = roc_auc_score(y_test, xgb_proba)

    # 4) Pick best by AUC (you can change criterion if you prefer)
    if xgb_auc >= rf_auc:
        best_name, best_model, best_proba, best_auc = "xgb", xgb, xgb_proba, xgb_auc
    else:
        best_name, best_model, best_proba, best_auc = "rf", rf, rf_proba, rf_auc

    # 5) Default 0.5 metrics
    y_pred_default = (best_proba >= 0.5).astype(int)
    default_acc = accuracy_score(y_test, y_pred_default)
    default_rec = recall_score(y_test, y_pred_default)

    # 6) Threshold sweep to balance accuracy vs recall (as in your notebook idea)
    thr_info = _sweep_threshold(y_test, best_proba, lo=0.1, hi=0.9, step=0.01)

    # 7) Print summaries (so you see them when running as a script)
    print(f"Selected model: {best_name.upper()}  |  AUC={best_auc:.4f}")
    print("Default threshold (0.5): acc={:.3f} rec={:.3f}".format(default_acc, default_rec))
    print("Balanced threshold: thr={threshold:.2f} acc={accuracy:.3f} rec={recall:.3f}".format(**thr_info))
    print("\nClassification Report @0.5:\n", classification_report(y_test, y_pred_default))
    print("Confusion Matrix @0.5:\n", confusion_matrix(y_test, y_pred_default))

    # 8) Save artifacts
    import joblib, json
    joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))
    joblib.dump(scaler,     os.path.join(models_dir, "scaler.pkl"))
    with open(os.path.join(models_dir, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f)
    with open(os.path.join(models_dir, "numeric_columns.json"), "w") as f:
        json.dump(num_cols, f)
    with open(os.path.join(models_dir, "decision_threshold.json"), "w") as f:
        json.dump(thr_info, f)
    with open(os.path.join(models_dir, "model_meta.json"), "w") as f:
        json.dump({"model": best_name, "auc": best_auc}, f)

    return {
        "model": best_name,
        "auc": float(best_auc),
        "default": {"accuracy": float(default_acc), "recall": float(default_rec)},
        "balanced": thr_info
    }

if __name__ == "__main__":
    # Example usage (adjust path):
    # results = train_and_save("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    pass

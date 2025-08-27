import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Clean TotalCharges similar to your cells
    # strip -> handle blanks -> numeric -> fill NaN with median
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = df['TotalCharges'].astype(str).str.strip()
        df['TotalCharges'] = df['TotalCharges'].replace('', np.nan)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # Normalize label column "Churn" to 0/1
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].astype(str).str.lower()
        df['Churn'] = df['Churn'].map({'yes': 1, 'no': 0})

    return df

def build_features(
    df: pd.DataFrame,
    label_col: str = 'Churn',
    drop_customer_id: bool = True
) -> Tuple[pd.DataFrame, pd.Series, StandardScaler, List[str], List[str]]:
    # Separate features/label
    X = df.drop(columns=[label_col])
    y = df[label_col].astype(int)

    # Optionally drop the high‑cardinality ID column (recommended)
    for cand in ['customerID', 'CustomerID', 'customer_id']:
        if drop_customer_id and cand in X.columns:
            X = X.drop(columns=[cand])

    # One‑hot encode
    X = pd.get_dummies(X, drop_first=True)

    # Scale numeric columns (the notebook scaled on the full X before split)
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    scaler = StandardScaler()
    if num_cols:
        X[num_cols] = scaler.fit_transform(X[num_cols])

    feature_cols = X.columns.tolist()
    return X, y, scaler, feature_cols, num_cols

def split_and_balance(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 365
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # SMOTE only on the training data
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    return X_train_res, X_test, y_train_res, y_test, X_train, y_train  # also return original train for reference

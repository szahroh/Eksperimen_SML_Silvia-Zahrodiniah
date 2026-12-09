"""Preprocessing otomatis Telco Customer Churn (tahapan sama dengan notebook)."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
RAW_PATH = BASE.parent / "telco_raw" / "Telco-Customer-Churn.csv"
OUT_DIR = BASE / "telco_preprocessing"
TARGET = "Churn"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(path=RAW_PATH):
    return pd.read_csv(path)


def clean_data(df):
    df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    return df


def split_and_transform(df):
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    cat_cols = [c for c in X.columns if c not in NUM_COLS]
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                              sparse_output=False), cat_cols),
    ], verbose_feature_names_out=False)
    train = pd.DataFrame(prep.fit_transform(X_train), columns=prep.get_feature_names_out())
    test = pd.DataFrame(prep.transform(X_test), columns=prep.get_feature_names_out())
    train[TARGET] = y_train.values
    test[TARGET] = y_test.values
    return train, test, prep


def preprocess(raw_path=RAW_PATH, out_dir=OUT_DIR):
    train, test, prep = split_and_transform(clean_data(load_data(raw_path)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    joblib.dump(prep, out_dir / "preprocessor.joblib")
    return train, test


if __name__ == "__main__":
    train, test = preprocess()
    print("train:", train.shape, "test:", test.shape)

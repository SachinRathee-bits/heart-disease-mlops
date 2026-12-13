import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

BASE_NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BASE_CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

ENGINEERED_NUMERIC_FEATURES = [
    "chol_age_ratio",
    "hr_reserve_ratio",
    "angina_st_interaction",
]
ENGINEERED_BINARY_FEATURES = [
    "is_older_adult",
    "high_bp_flag",
    "ca_was_missing",
    "thal_was_missing",
]

ALL_NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES + ENGINEERED_BINARY_FEATURES
ALL_CATEGORICAL_FEATURES = BASE_CATEGORICAL_FEATURES
TARGET_COL = "target"


class HeartDiseaseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates domain-specific features and missingness indicators without fitting on targets."""

    def __init__(self, add_missing_indicators: bool = True) -> None:
        self.add_missing_indicators = add_missing_indicators

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Ensure numeric types for calculations
        for col in ["age", "trestbps", "chol", "thalach", "oldpeak", "exang", "ca", "thal"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if self.add_missing_indicators:
            df["ca_was_missing"] = df["ca"].isna().astype(int) if "ca" in df.columns else 0
            df["thal_was_missing"] = df["thal"].isna().astype(int) if "thal" in df.columns else 0

        # Domain-engineered features
        if {"chol", "age"}.issubset(df.columns):
            df["chol_age_ratio"] = df["chol"] / (df["age"] + 1.0)

        if {"thalach", "age"}.issubset(df.columns):
            max_hr_est = np.maximum(220.0 - df["age"], 1.0)
            df["hr_reserve_ratio"] = df["thalach"] / max_hr_est

        if {"exang", "oldpeak"}.issubset(df.columns):
            df["angina_st_interaction"] = df["exang"].fillna(0.0) * df["oldpeak"].fillna(0.0)

        if "age" in df.columns:
            df["is_older_adult"] = (df["age"] >= 55).astype(int)

        if "trestbps" in df.columns:
            df["high_bp_flag"] = (df["trestbps"] >= 140).astype(int)

        return df


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of missing counts and percentages per column."""
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df)) * 100.0 if len(df) > 0 else missing_count
    summary = pd.DataFrame(
        {
            "missing_count": missing_count,
            "missing_pct": missing_pct.round(2),
        }
    )
    return summary[summary["missing_count"] > 0].sort_values("missing_count", ascending=False)


def download_dataset(
    url: str = DEFAULT_URL,
    output_path: Path = Path("data/raw/heart_disease.csv"),
) -> pd.DataFrame:
    """Download the Heart Disease dataset if not already present locally."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return pd.read_csv(output_path)

    df = pd.read_csv(url, names=COLUMNS, na_values=["?", "NA", ""])
    df.to_csv(output_path, index=False)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Heart Disease dataframe and create binary target."""
    cleaned = df.copy()
    cleaned.replace("?", np.nan, inplace=True)

    for col in BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "num" in cleaned.columns:
        cleaned[TARGET_COL] = (pd.to_numeric(cleaned["num"], errors="coerce") > 0).astype(int)
        cleaned.drop(columns=["num"], inplace=True)
    elif TARGET_COL in cleaned.columns:
        cleaned[TARGET_COL] = (pd.to_numeric(cleaned[TARGET_COL], errors="coerce") > 0).astype(int)
    else:
        raise ValueError("Expected 'num' or 'target' column in dataset.")

    # Drop rows with missing target, then deduplicate
    cleaned = cleaned.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def build_preprocessing_pipeline(
    numeric_features: list[str] = ALL_NUMERIC_FEATURES,
    categorical_features: list[str] = ALL_CATEGORICAL_FEATURES,
    add_missing_indicators: bool = True,
) -> Pipeline:
    """Build full feature engineering + imputation + encoding/scaling pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_processor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    full_pipeline = Pipeline(
        steps=[
            ("feature_engineer", HeartDiseaseFeatureEngineer(add_missing_indicators=add_missing_indicators)),
            ("preprocessor", column_processor),
        ]
    )
    return full_pipeline


def prepare_splits(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split cleaned dataframe into stratified train and test sets."""
    feature_cols = [c for c in BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES if c in df.columns]
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess Heart Disease UCI dataset.")
    parser.add_argument("--url", type=str, default=DEFAULT_URL, help="Dataset CSV URL")
    parser.add_argument("--raw-out", type=Path, default=Path("data/raw/heart_disease.csv"))
    parser.add_argument("--clean-out", type=Path, default=Path("data/processed/cleaned_heart_disease.csv"))
    args = parser.parse_args()

    raw_df = download_dataset(url=args.url, output_path=args.raw_out)
    cleaned_df = clean_data(raw_df)
    args.clean_out.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(args.clean_out, index=False)

    missing_summary = summarize_missing_values(cleaned_df)
    X_train, X_test, y_train, y_test = prepare_splits(cleaned_df)

    pipeline = build_preprocessing_pipeline()
    X_train_transformed = pipeline.fit_transform(X_train)
    X_test_transformed = pipeline.transform(X_test)

    print(f"Cleaned rows: {len(cleaned_df)} | Train: {len(X_train)} | Test: {len(X_test)}")
    if not missing_summary.empty:
        print("Missing values before imputation:\n", missing_summary)
    print(f"Transformed feature shape -> Train: {X_train_transformed.shape}, Test: {X_test_transformed.shape}")


if __name__ == "__main__":
    main()
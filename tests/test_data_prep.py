import numpy as np
import pandas as pd

from src.data_prep import (
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    TARGET_COL,
    build_preprocessing_pipeline,
    clean_data,
    prepare_splits,
    summarize_missing_values,
)


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            [63.0, 1.0, 3.0, 145.0, 233.0, 1.0, 0.0, 150.0, 0.0, 2.3, 0.0, "0.0", "1.0", 0],
            [67.0, 1.0, 4.0, 160.0, 286.0, 0.0, 2.0, 108.0, 1.0, 1.5, 1.0, "3.0", "3.0", 2],
            [37.0, 1.0, 2.0, 130.0, 250.0, 0.0, 0.0, 187.0, 0.0, 3.5, 0.0, "?", "3.0", 0],
            [41.0, 0.0, 1.0, 130.0, 204.0, 0.0, 2.0, 172.0, 0.0, 1.4, 2.0, "0.0", "?", 1],
            [56.0, 1.0, 1.0, 120.0, 236.0, 0.0, 0.0, 178.0, 0.0, 0.8, 2.0, "0.0", "3.0", 0],
            [57.0, 0.0, 0.0, 120.0, 354.0, 0.0, 0.0, 163.0, 1.0, 0.6, 2.0, "0.0", "3.0", 1],
        ],
        columns=[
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
        ],
    )


def test_clean_data_creates_binary_target_and_handles_question_marks():
    raw = _sample_raw_df()
    cleaned = clean_data(raw)

    assert TARGET_COL in cleaned.columns
    assert "num" not in cleaned.columns
    assert set(cleaned[TARGET_COL].unique()).issubset({0, 1})
    assert cleaned[TARGET_COL].tolist() == [0, 1, 0, 1, 0, 1]
    assert cleaned["ca"].isna().sum() == 1
    assert cleaned["thal"].isna().sum() == 1


def test_summarize_missing_values():
    raw = _sample_raw_df()
    cleaned = clean_data(raw)
    summary = summarize_missing_values(cleaned)

    assert "ca" in summary.index
    assert "thal" in summary.index
    assert summary.loc["ca", "missing_count"] == 1


def test_prepare_splits_and_preprocessor_output():
    raw = _sample_raw_df()
    cleaned = clean_data(raw)
    X_train, X_test, y_train, y_test = prepare_splits(cleaned, test_size=0.33, random_state=42)
    assert len(X_train) + len(X_test) == len(cleaned)
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)

    assert len(X_train) + len(X_test) == len(cleaned)
    assert len(y_train) == len(X_train)
    assert set(BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES).issubset(set(X_train.columns))

    pipeline = build_preprocessing_pipeline()
    X_train_tx = pipeline.fit_transform(X_train)
    X_test_tx = pipeline.transform(X_test)

    assert isinstance(X_train_tx, np.ndarray)
    assert X_train_tx.ndim == 2
    assert X_train_tx.shape[0] == len(X_train)
    assert X_test_tx.shape[0] == len(X_test)
    assert X_train_tx.shape[1] == X_test_tx.shape[1]
    assert not np.isnan(X_train_tx).any()
    assert not np.isnan(X_test_tx).any()
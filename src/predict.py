import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_prep import BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES

DEFAULT_MODEL_PATH = Path("models/model.joblib")
DEFAULT_METADATA_PATH = Path("models/model_metadata.json")

FEATURE_COLUMNS = BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES


class HeartDiseasePredictor:
    """Loads the trained preprocessing + classifier pipeline for inference."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at '{model_path}'. Run `python -m src.train` first."
            )
        self.model = joblib.load(model_path)
        self.metadata: dict[str, Any] = {}
        if metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text())

    def _to_dataframe(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df[FEATURE_COLUMNS]

    def predict_batch(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run predictions on a list of feature dictionaries."""
        df = self._to_dataframe(records)
        preds = self.model.predict(df)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(df)
        else:
            probs = None

        results: list[dict[str, Any]] = []
        for idx, raw_pred in enumerate(preds):
            pred_int = int(raw_pred)
            if probs is not None:
                prob_class_1 = float(probs[idx][1])
                confidence = float(probs[idx][pred_int])
            else:
                prob_class_1 = float(pred_int)
                confidence = 1.0

            results.append(
                {
                    "prediction": pred_int,
                    "diagnosis": "Heart Disease Detected" if pred_int == 1 else "No Heart Disease",
                    "confidence": round(confidence, 4),
                    "probability_heart_disease": round(prob_class_1, 4),
                    "model_name": self.metadata.get("best_model_name", "unknown"),
                }
            )
        return results

    def predict_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run prediction on a single patient feature dictionary."""
        return self.predict_batch([payload])[0]
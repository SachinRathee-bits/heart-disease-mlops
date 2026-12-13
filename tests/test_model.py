import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_prep import build_preprocessing_pipeline, clean_data, prepare_splits
from src.predict import HeartDiseasePredictor
from tests.test_data_prep import _sample_raw_df


def test_end_to_end_pipeline_fit_and_predict_proba():
    cleaned = clean_data(_sample_raw_df())
    X_train, X_test, y_train, _ = prepare_splits(cleaned, test_size=0.33, random_state=42)

    clf = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline()),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)

    assert len(preds) == len(X_test)
    assert set(np.unique(preds)).issubset({0, 1})
    assert probs.shape == (len(X_test), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_predictor_with_serialized_pipeline(tmp_path):
    cleaned = clean_data(_sample_raw_df())
    X_train, _, y_train, _ = prepare_splits(cleaned, test_size=0.33, random_state=42)

    clf = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline()),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    clf.fit(X_train, y_train)

    model_file = tmp_path / "model.joblib"
    joblib.dump(clf, model_file)

    predictor = HeartDiseasePredictor(model_path=model_file, metadata_path=tmp_path / "missing.json")
    sample_record = X_train.iloc[0].to_dict()
    output = predictor.predict_single(sample_record)

    assert output["prediction"] in (0, 1)
    assert 0.0 <= output["confidence"] <= 1.0
    assert 0.0 <= output["probability_heart_disease"] <= 1.0
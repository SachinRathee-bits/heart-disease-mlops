import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_prep import (
    build_preprocessing_pipeline,
    clean_data,
    download_dataset,
    prepare_splits,
)


def get_model_candidates(random_state: int = 42) -> dict[str, tuple[Any, dict[str, list]]]:
    """Define candidate classifiers and hyperparameter search spaces."""
    candidates: dict[str, tuple[Any, dict[str, list]]] = {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__solver": ["lbfgs"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(random_state=random_state),
            {
                "classifier__n_estimators": [100, 200, 300],
                "classifier__max_depth": [None, 4, 6, 8],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
        ),
        "xgboost": (
            XGBClassifier(
                eval_metric="logloss",
                random_state=random_state,
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 4, 6],
                "classifier__learning_rate": [0.01, 0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
            },
        ),
    }
    return candidates


def plot_roc_curve(y_true: pd.Series, y_prob: np.ndarray, model_name: str, out_path: Path) -> None:
    """Save ROC curve plot to disk."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=auc_score, name=model_name)
    disp.plot(ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance")
    ax.set_title(f"ROC Curve - {model_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, model_name: str, out_path: Path) -> None:
    """Save confusion matrix plot to disk."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Disease (0)", "Disease (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Compute cross-validation and test metrics."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_roc_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_acc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

    y_pred = pipeline.predict(X_test)
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    metrics = {
        "cv_roc_auc_mean": float(np.mean(cv_roc_auc)),
        "cv_roc_auc_std": float(np.std(cv_roc_auc)),
        "cv_accuracy_mean": float(np.mean(cv_acc)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
    }
    return metrics


def train_and_log(
    experiment_name: str = "heart-disease-mlops",
    model_out: Path = Path("models/model.joblib"),
    metadata_out: Path = Path("models/model_metadata.json"),
    artifacts_dir: Path = Path("reports/mlflow_artifacts"),
    n_iter: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run hyperparameter tuning, MLflow logging, and save best model pipeline."""
    raw_df = download_dataset()
    cleaned_df = clean_data(raw_df)
    X_train, X_test, y_train, y_test = prepare_splits(cleaned_df, random_state=random_state)

    # tracking_dir = (Path.cwd() / "mlruns").resolve()
    # tracking_dir.mkdir(parents=True, exist_ok=True)
    # mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment(experiment_name)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_out.parent.mkdir(parents=True, exist_ok=True)

    candidates = get_model_candidates(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    best_score = -1.0
    best_model_name = ""
    best_pipeline: Pipeline | None = None
    best_metrics: dict[str, float] = {}

    for model_name, (estimator, param_distributions) in candidates.items():
        preprocessor = build_preprocessing_pipeline()
        full_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )

        search = RandomizedSearchCV(
            estimator=full_pipeline,
            param_distributions=param_distributions,
            n_iter=min(n_iter, int(np.prod([len(v) for v in param_distributions.values()]))),
            scoring="roc_auc",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
        )

        with mlflow.start_run(run_name=model_name):
            search.fit(X_train, y_train)
            tuned_pipeline: Pipeline = search.best_estimator_

            metrics = evaluate_pipeline(
                tuned_pipeline, X_train, y_train, X_test, y_test, random_state=random_state
            )

            # Log hyperparameters and metrics
            mlflow.log_param("model_family", model_name)
            mlflow.log_param("cv_best_roc_auc", float(search.best_score_))
            for param_k, param_v in search.best_params_.items():
                mlflow.log_param(param_k, param_v)
            for metric_k, metric_v in metrics.items():
                mlflow.log_metric(metric_k, metric_v)

            # Generate and log plots
            y_pred = tuned_pipeline.predict(X_test)
            y_prob = tuned_pipeline.predict_proba(X_test)[:, 1]

            roc_path = artifacts_dir / f"{model_name}_roc_curve.png"
            cm_path = artifacts_dir / f"{model_name}_confusion_matrix.png"
            plot_roc_curve(y_test, y_prob, model_name, roc_path)
            plot_confusion_matrix(y_test, y_pred, model_name, cm_path)

            mlflow.log_artifact(str(roc_path), artifact_path="plots")
            mlflow.log_artifact(str(cm_path), artifact_path="plots")
            mlflow.sklearn.log_model(
                tuned_pipeline,
                name="model",
                serialization_format="pickle",
            )

            print(
                f"[{model_name}] CV ROC-AUC: {metrics['cv_roc_auc_mean']:.4f} | "
                f"Test ROC-AUC: {metrics['test_roc_auc']:.4f} | "
                f"Test F1: {metrics['test_f1']:.4f}"
            )

            # Select best model by test ROC-AUC (with F1 tie-breaker)
            selection_score = metrics["test_roc_auc"] + 1e-4 * metrics["test_f1"]
            if selection_score > best_score:
                best_score = selection_score
                best_model_name = model_name
                best_pipeline = tuned_pipeline
                best_metrics = metrics

    if best_pipeline is None:
        raise RuntimeError("No model was trained successfully.")

    joblib.dump(best_pipeline, model_out)
    metadata = {
        "best_model_name": best_model_name,
        "metrics": best_metrics,
        "model_path": str(model_out),
    }
    metadata_out.write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved best model ({best_model_name}) to {model_out}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train models, log to MLflow, and save best pipeline.")
    parser.add_argument("--experiment-name", type=str, default="heart-disease-mlops")
    parser.add_argument("--model-out", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--metadata-out", type=Path, default=Path("models/model_metadata.json"))
    parser.add_argument("--n-iter", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_log(
        experiment_name=args.experiment_name,
        model_out=args.model_out,
        metadata_out=args.metadata_out,
        n_iter=args.n_iter,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
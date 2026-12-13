import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_prep import (
    BASE_NUMERIC_FEATURES,
    TARGET_COL,
    clean_data,
    download_dataset,
    summarize_missing_values,
)


def plot_class_balance(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot target class balance."""
    out_path = out_dir / "class_balance.png"
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["No Disease (0)", "Heart Disease (1)"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=["#4C72B0", "#DD8452"])
    ax.set_title("Heart Disease Target Distribution")
    ax.set_ylabel("Number of Patients")
    ax.set_xlabel("Target Class")

    for bar in bars:
        height = bar.get_height()
        pct = (height / len(df)) * 100.0 if len(df) > 0 else 0.0
        ax.annotate(
            f"{int(height)} ({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_missing_values(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot missing value counts per column (even if zero, for completeness)."""
    out_path = out_dir / "missing_values.png"
    missing = df.isna().sum().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(missing.index[::-1], missing.values[::-1], color="#55A868")
    ax.set_title("Missing Values per Column (Pre-Imputation)")
    ax.set_xlabel("Missing Count")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_numeric_histograms(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot histograms for numeric features."""
    out_path = out_dir / "numeric_histograms.png"
    cols = [c for c in BASE_NUMERIC_FEATURES if c in df.columns]

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(12, 7))
    axes_flat = axes.flatten()

    for idx, col in enumerate(cols):
        ax = axes_flat[idx]
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#4C72B0", bins=20)
        ax.set_title(f"Distribution of {col}")

    for idx in range(len(cols), len(axes_flat)):
        fig.delaxes(axes_flat[idx])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot correlation heatmap across numeric columns and target."""
    out_path = out_dir / "correlation_heatmap.png"
    numeric_df = df.select_dtypes(include=["number"])
    corr = numeric_df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Feature & Target Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_feature_relationships(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot key feature relationships segmented by target."""
    out_path = out_dir / "feature_relationships.png"
    plot_df = df.copy()
    plot_df["diagnosis_label"] = plot_df[TARGET_COL].map(
        {0: "No Heart Disease", 1: "Heart Disease"}
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if {"age", "thalach", "diagnosis_label"}.issubset(plot_df.columns):
        sns.scatterplot(
            data=plot_df,
            x="age",
            y="thalach",
            hue="diagnosis_label",
            alpha=0.75,
            ax=axes[0],
        )
        axes[0].set_title("Max Heart Rate (thalach) vs. Age by Diagnosis")

    if {"diagnosis_label", "oldpeak"}.issubset(plot_df.columns):
        sns.boxplot(
            data=plot_df,
            x="diagnosis_label",
            y="oldpeak",
            hue="diagnosis_label",
            legend=False,
            ax=axes[1],
        )
        axes[1].set_title("ST Depression (oldpeak) by Diagnosis")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_eda(out_dir: Path = Path("reports/eda")) -> dict:
    """Download/clean dataset, generate EDA charts, and write summary JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = download_dataset()
    cleaned_df = clean_data(raw_df)
    missing_summary = summarize_missing_values(cleaned_df)

    generated_files = [
        str(plot_class_balance(cleaned_df, out_dir)),
        str(plot_missing_values(cleaned_df, out_dir)),
        str(plot_numeric_histograms(cleaned_df, out_dir)),
        str(plot_correlation_heatmap(cleaned_df, out_dir)),
        str(plot_feature_relationships(cleaned_df, out_dir)),
    ]

    summary = {
        "rows_after_cleaning": int(len(cleaned_df)),
        "columns_after_cleaning": int(len(cleaned_df.columns)),
        "target_counts": {str(k): int(v) for k, v in cleaned_df[TARGET_COL].value_counts().items()},
        "missing_before_imputation": missing_summary.to_dict(orient="index"),
        "generated_plots": generated_files,
    }

    summary_path = out_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Generated {len(generated_files)} EDA plots and summary in '{out_dir}'.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA and generate visualizations.")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/eda"))
    args = parser.parse_args()
    run_eda(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
"""Train and evaluate Logistic Regression and Random Forest models on the Fake Job Postings dataset."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from config import Config
from utils.text_preprocessing import clean_text, combine_job_fields, ensure_nltk_resources

REQUIRED_TEXT_COLUMNS = [
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "industry",
    "function",
]


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1-score, and Confusion Matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "matrix": cm.tolist(),
        },
    }


def load_and_prepare_dataset(dataset_path: Path) -> tuple[pd.Series, pd.Series, dict[str, int]]:
    """Load CSV dataset, handle missing values, and clean text using NLTK."""
    df = pd.read_csv(dataset_path)
    if "fraudulent" not in df.columns:
        raise ValueError("Dataset must contain a 'fraudulent' target column (0=Genuine, 1=Fraudulent).")

    df = df.dropna(subset=["fraudulent"]).copy()
    df["fraudulent"] = df["fraudulent"].astype(int)

    for col in REQUIRED_TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    records = df[REQUIRED_TEXT_COLUMNS].to_dict(orient="records")
    combined_texts = [combine_job_fields(rec) for rec in records]
    cleaned_texts = pd.Series([clean_text(txt) for txt in combined_texts], index=df.index)

    stats = {
        "total_rows": int(len(df)),
        "genuine_rows": int((df["fraudulent"] == 0).sum()),
        "fraudulent_rows": int((df["fraudulent"] == 1).sum()),
    }
    return cleaned_texts, df["fraudulent"], stats


def train_pipeline(
    dataset_path: Path | None = None,
    model_dir: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full training, evaluation, comparison, and artifact persistence."""
    dataset_file = Path(dataset_path or Config.DATASET_PATH)
    output_dir = Path(model_dir or Config.MODEL_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_file.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{dataset_file}'. "
            "Download 'fake_job_postings.csv' from Kaggle and place it in the dataset/ directory. "
            "See dataset/README.md for instructions."
        )

    print(f"[1/5] Ensuring NLTK resources...")
    ensure_nltk_resources(download_if_missing=True)

    print(f"[2/5] Loading and preprocessing dataset: {dataset_file}")
    X_text, y, dataset_stats = load_and_prepare_dataset(dataset_file)
    print(
        f"      Loaded {dataset_stats['total_rows']} postings "
        f"(Genuine: {dataset_stats['genuine_rows']}, Fraudulent: {dataset_stats['fraudulent_rows']})."
    )

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print("[3/5] Vectorizing text using TF-IDF (unigrams + bigrams)...")
    vectorizer = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)

    print("[4/5] Training Logistic Regression and Random Forest models...")
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=2.0,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=40,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, clf in models.items():
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)
        metrics = evaluate_model(y_test.to_numpy(), preds)
        results[name] = metrics
        print(
            f"      {name:20s} -> Acc: {metrics['accuracy']:.4f} | "
            f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1_score']:.4f}"
        )

    # Select best model primarily by fraudulent-class F1-score (handles class imbalance),
    # breaking ties by recall then accuracy.
    selected_name = max(
        results.keys(),
        key=lambda m: (results[m]["f1_score"], results[m]["recall"], results[m]["accuracy"]),
    )
    best_model = models[selected_name]
    print(f"[5/5] Selected best model: {selected_name} (F1={results[selected_name]['f1_score']:.4f})")

    model_path = output_dir / "best_model.joblib"
    vec_path = output_dir / "tfidf_vectorizer.joblib"
    metrics_path = output_dir / "model_metrics.json"

    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vec_path)

    report = {
        "dataset": str(dataset_file.name),
        "dataset_stats": dataset_stats,
        "train_samples": int(len(X_train_text)),
        "test_samples": int(len(X_test_text)),
        "tfidf_features": int(len(vectorizer.vocabulary_)),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "selected_model": selected_name,
        "selection_criterion": "Highest F1-score on the Fraudulent class (handles dataset class imbalance).",
        "models": results,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved model to      : {model_path}")
    print(f"Saved vectorizer to : {vec_path}")
    print(f"Saved metrics to    : {metrics_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HireGuard Fake Job Detection models.")
    parser.add_argument("--dataset", type=Path, default=Config.DATASET_PATH, help="Path to fake_job_postings.csv")
    parser.add_argument("--output-dir", type=Path, default=Config.MODEL_DIR, help="Directory to save model artifacts")
    args = parser.parse_args()
    train_pipeline(dataset_path=args.dataset, model_dir=args.output_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Final, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline

from text_clean import clean_many

# -----------------------------
# Helpers
# -----------------------------
LABELS: Final[Tuple[str, str]] = ("REAL", "FAKE")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv_any(path: Path, nrows: int | None = None) -> pd.DataFrame:
    try:
        return pd.read_csv(path, nrows=nrows, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, nrows=nrows, encoding="latin-1")


def pick_text_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    for alt in ("combined_text", "text", "content", "article", "body"):
        if alt in df.columns:
            return alt
    # if still not found, try title-only as last resort
    if "title" in df.columns:
        return "title"
    raise ValueError(
        f"No suitable text column found. Available columns: {list(df.columns)[:20]}"
    )


# -----------------------------
# Plot utilities
# -----------------------------
def plot_confusion_matrix(cm: np.ndarray, out: Path, title: str = "Confusion Matrix") -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(LABELS)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(LABELS)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_curve(x: np.ndarray, y: np.ndarray, out: Path, title: str, xlabel: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(x, y)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# -----------------------------
# Main training routine
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train Fake News Detector with TF-IDF (1–3 grams) + LogisticRegression"
    )
    ap.add_argument("--real", required=True, help="Path to True.csv")
    ap.add_argument("--fake", required=True, help="Path to Fake.csv")
    ap.add_argument(
        "--text-col",
        default="text",
        help="Name of the text column (before combining). Default: text",
    )
    ap.add_argument("--outdir", default="outputs", help="Output directory")
    a = ap.parse_args()

    outdir = ensure_dir(Path(a.outdir))

    # 1) Load data
    df_real = read_csv_any(Path(a.real))
    df_fake = read_csv_any(Path(a.fake))

    # 2) Build 'combined_text' = title + text (more signal)
    for df in (df_real, df_fake):
        title = df["title"].fillna("") if "title" in df.columns else ""
        txt = df.get(a.text_col, df.get("text", "")).fillna("")
        df["combined_text"] = (title + " " + txt).str.strip()

    # 3) Prepare X, y with balanced labels
    X_raw = pd.concat([df_real["combined_text"], df_fake["combined_text"]], ignore_index=True)
    y = np.array([0] * len(df_real) + [1] * len(df_fake))  # 0=REAL, 1=FAKE

    # Pre-clean text before vectorizing. This ensures training and inference are consistent.
    print("Cleaning text data...")
    X = clean_many(X_raw)

    # 4) Train/Validation split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # 5) Pipeline: TF-IDF (1–3 grams) + LogisticRegression
    pipe = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    sublinear_tf=True,
                    stop_words="english",
                    ngram_range=(1, 3),
                    max_df=0.8,
                    min_df=3,
                    max_features=20_000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    # 6) Hyperparameter Tuning with Grid Search (as proposed)
    # Define parameter grid to search over
    param_grid = {
        'tfidf__ngram_range': [(1, 2), (1, 3)],
        'tfidf__max_df': [0.75, 0.8],
        'clf__C': [0.5, 1.0, 1.5], # Inverse of regularization strength
    }
    
    # Set up Grid Search with 5-fold cross-validation
    grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1_macro', n_jobs=-1, verbose=1)
    print("Starting hyperparameter tuning with GridSearchCV...")
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters found: {grid_search.best_params_}")
    print(f"Best cross-validated F1-score: {grid_search.best_score_:.4f}")

    # 7) Use the best pipeline found by Grid Search for final evaluation
    best_pipe = grid_search.best_estimator_

    # 8) Evaluate on hold-out test split
    y_prob = best_pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "avg_precision": float(average_precision_score(y_test, y_prob)),
        "cv_f1_macro_mean": float(grid_search.best_score_),
        "cv_f1_macro_std": float(grid_search.cv_results_['std_test_score'][grid_search.best_index_]),
        "report": classification_report(y_test, y_pred, target_names=LABELS, output_dict=True),
    }

    # 9) Save metrics and figures
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, outdir / "confusion_matrix.png")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plot_curve(fpr, tpr, outdir / "roc_curve.png", "ROC Curve", "FPR", "TPR")

    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    plot_curve(rec, prec, outdir / "pr_curve.png", "Precision-Recall Curve", "Recall", "Precision")

    # 10) Persist artifacts
    #   Save the whole pipeline as 'model.joblib' (vectorizer+model together)
    joblib.dump(best_pipe, outdir / "pipeline.joblib")
    #   Also keep separate parts for compatibility with your existing CLI
    vec = best_pipe.named_steps["tfidf"]
    clf = best_pipe.named_steps["clf"]
    joblib.dump(vec, outdir / "vectorizer.joblib")
    joblib.dump(clf, outdir / "model.joblib")

    print("Training complete. Artifacts saved to:", str(outdir.resolve()))
    print("Key metrics:", json.dumps({k: metrics[k] for k in ['accuracy','roc_auc','avg_precision']}, indent=2))
    print("CV F1 (macro):", f"{metrics['cv_f1_macro_mean']:.3f} ± {metrics['cv_f1_macro_std']:.3f}")
    print("Tip: If you want higher FAKE recall, use a decision threshold < 0.5 when classifying.")
    

if __name__ == "__main__":
    main()

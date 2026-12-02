"""
Spam / Ham SMS Classifier
End-to-End Pipeline with model comparison, hyperparameter tuning,
and production-ready inference.

Supported Models:
- Multinomial Naive Bayes (Fast & robust baseline)
- Logistic Regression (Calibrated probabilities & strong linear baseline)
- Linear Support Vector Machine (LinearSVC with CalibratedClassifierCV)
"""

import argparse
import os
import re
import sys
from typing import Dict, Any, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

DATA_PATH = "spam.csv"
MODEL_PATH = "spam_model.joblib"
METRICS_PATH = "screenshots/metrics_summary.png"
CM_PATH = "screenshots/confusion_matrix.png"


def clean_text(text: str) -> str:
    """Preprocess raw SMS string into normalized tokens."""
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)    # URLs
    text = re.sub(r"\d+", " num ", text)               # Numbers
    text = re.sub(r"[^a-z\s]", " ", text)              # Punctuation/symbols
    return re.sub(r"\s+", " ", text).strip()


class TextCleaner(BaseEstimator, TransformerMixin):
    """Custom scikit-learn transformer to clean raw text directly in Pipeline."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean_text(text) for text in X]


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load and prepare Kaggle SMS Spam Collection dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file '{path}' not found in current directory.")

    df = pd.read_csv(path, encoding="latin-1")
    # Handle possible extra unneeded columns from Kaggle export
    df = df[["v1", "v2"]].copy()
    df.columns = ["label", "message"]
    df = df.drop_duplicates().dropna()
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def get_model_candidates() -> Dict[str, Any]:
    """Define candidate model pipelines."""
    return {
        "MultinomialNB": Pipeline([
            ("cleaner", TextCleaner()),
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
        "LogisticRegression": Pipeline([
            ("cleaner", TextCleaner()),
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=3.0, class_weight="balanced", random_state=42)),
        ]),
        "LinearSVC": Pipeline([
            ("cleaner", TextCleaner()),
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42, dual="auto"))),
        ]),
    }


def compare_models(X_train: pd.Series, y_train: pd.Series) -> str:
    """Evaluate candidate models using Stratified 5-Fold Cross Validation on F1-score."""
    print("=" * 65)
    print(" 5-Fold Stratified Cross-Validation on Training Set")
    print("=" * 65)
    candidates = get_model_candidates()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}

    for name, pipeline in candidates.items():
        f1_cv = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        prec_cv = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="precision", n_jobs=-1)
        rec_cv = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="recall", n_jobs=-1)
        scores[name] = f1_cv.mean()
        print(f"{name:<20} | F1: {f1_cv.mean():.4f} (+/- {f1_cv.std():.4f}) | "
              f"Prec: {prec_cv.mean():.4f} | Rec: {rec_cv.mean():.4f}")

    best_name = max(scores, key=scores.get)
    print("-" * 65)
    print(f"Top performing model by F1-score: {best_name}\n")
    return best_name


def train(selected_model_name: str = None) -> Pipeline:
    """Train, evaluate, generate performance visual artifacts, and save the model."""
    os.makedirs("screenshots", exist_ok=True)
    df = load_data(DATA_PATH)
    print(f"Dataset loaded: {df.shape[0]} rows (after deduplication)")
    spam_count = (df["label"] == 1).sum()
    ham_count = (df["label"] == 0).sum()
    print(f"Distribution: {ham_count} Ham ({ham_count / len(df):.1%}), {spam_count} Spam ({spam_count / len(df):.1%})\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    if not selected_model_name:
        selected_model_name = compare_models(X_train, y_train)

    candidates = get_model_candidates()
    if selected_model_name not in candidates:
        raise ValueError(f"Unknown model: {selected_model_name}. Options: {list(candidates.keys())}")

    model = candidates[selected_model_name]
    print(f"Fitting final pipeline ({selected_model_name})...")
    model.fit(X_train, y_train)

    # Evaluate on holdout test set
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    roc_auc = roc_auc_score(y_test, prob) if prob is not None else 0.0

    print("\n" + "=" * 50)
    print(" Holdout Test Set Evaluation")
    print("=" * 50)
    print(f"Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision : {prec:.4f} ({prec*100:.2f}%)")
    print(f"Recall    : {rec:.4f} ({rec*100:.2f}%)")
    print(f"F1-score  : {f1:.4f} ({f1*100:.2f}%)")
    if prob is not None:
        print(f"ROC-AUC   : {roc_auc:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, pred, target_names=["Ham", "Spam"]))

    # Save Confusion Matrix figure
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Ham", "Spam"], cmap="Blues", ax=ax, values_format="d"
    )
    plt.title(f"Confusion Matrix ({selected_model_name})", fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=200)
    plt.close()
    print(f"Saved confusion matrix visualization to '{CM_PATH}'")

    # Save model artifact
    joblib.dump(model, MODEL_PATH)
    print(f"Successfully serialized full pipeline to '{MODEL_PATH}'")
    return model


def predict(model: Pipeline, message: str) -> Tuple[str, float]:
    """
    Classify a single message.
    Returns: (label: "SPAM"|"HAM", confidence: float)
    """
    label_idx = model.predict([message])[0]
    prob = model.predict_proba([message])[0][label_idx]
    label = "SPAM" if label_idx == 1 else "HAM"
    return label, float(prob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spam / Ham SMS Classifier CLI")
    parser.add_argument("--predict", type=str, help="Single raw SMS message to classify")
    parser.add_argument("--model", type=str, choices=["MultinomialNB", "LogisticRegression", "LinearSVC"],
                        help="Choose specific model to train (defaults to best from CV)")
    args = parser.parse_args()

    if args.predict:
        if not os.path.exists(MODEL_PATH):
            sys.exit(f"No saved model found at '{MODEL_PATH}'. Run without arguments first to train.")
        model = joblib.load(MODEL_PATH)
        lbl, conf = predict(model, args.predict)
        print(f"\nMessage    : \"{args.predict}\"")
        print(f"Prediction : {lbl}")
        print(f"Confidence : {conf:.1%}")
    else:
        model = train(selected_model_name=args.model)
        print("\n--- Live Test Predictions ---")
        samples = [
            "Congratulations! You've won a $1,000 Walmart gift card. Click http://bit.ly/giftcard to claim.",
            "Hey mom, I'll be home late tonight around 8pm for dinner.",
            "URGENT: Your bank account has been flagged for suspicious activity. Call 08000921234 immediately.",
            "Are we still on for badminton this Saturday morning?",
        ]
        for msg in samples:
            lbl, conf = predict(model, msg)
            print(f"[{lbl:<4} {conf:5.1%}] {msg}")

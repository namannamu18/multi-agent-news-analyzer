"""
Model Training Script for Multi-Agent News Analyzer.

Trains TF-IDF + Logistic Regression and TF-IDF + Naive Bayes classifiers on the BBC News dataset.
Saves trained models and evaluation reports.

Usage:
    python train.py
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import joblib

from utils.config import (
    DATASET_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    CATEGORIES,
    LOGISTIC_REGRESSION_MODEL_FILE,
    NB_MODEL_FILE,
    TFIDF_VECTORIZER_FILE,
    TRAIN_TEST_SPLIT_RATIO,
    RANDOM_STATE,
    LOGISTIC_REGRESSION_PENALTY,
    LOGISTIC_REGRESSION_C,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
)
from utils.logger import setup_logger

logger = setup_logger("ModelTraining")


def load_bbc_dataset(dataset_dir: str) -> pd.DataFrame:
    """Load BBC News dataset from directory structure.
    
    Expected structure:
        dataset_dir/
            business/
                001.txt, 002.txt, ...
            entertainment/
                001.txt, 002.txt, ...
            ...
    
    Returns:
        DataFrame with columns: ['text', 'category']
    """
    texts = []
    categories = []
    
    for category in CATEGORIES:
        category_dir = os.path.join(dataset_dir, category)
        if not os.path.isdir(category_dir):
            logger.warning(f"Category directory not found: {category_dir}")
            continue
        
        files = [f for f in os.listdir(category_dir) if f.endswith(".txt")]
        logger.info(f"Loading {len(files)} articles from '{category}'")
        
        for filename in files:
            filepath = os.path.join(category_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read().strip()
                    if text:
                        texts.append(text)
                        categories.append(category)
            except Exception as e:
                logger.warning(f"Failed to read {filepath}: {e}")
    
    df = pd.DataFrame({"text": texts, "category": categories})
    logger.info(f"Loaded {len(df)} articles across {df['category'].nunique()} categories")
    return df


def preprocess_text(text: str) -> str:
    """Basic text preprocessing for training."""
    import re
    # Lowercase
    text = text.lower()
    # Remove special characters but keep basic punctuation
    text = re.sub(r"[^a-zA-Z0-9\s.,!?']", " ", text)
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def train_and_evaluate():
    """Main training pipeline."""
    logger.info("=" * 60)
    logger.info("MULTI-AGENT NEWS ANALYZER — MODEL TRAINING")
    logger.info("=" * 60)
    
    # ── Step 1: Load Dataset ─────────────────────
    logger.info("\n[Step 1] Loading BBC News Dataset...")
    df = load_bbc_dataset(DATASET_DIR)
    
    if df.empty:
        logger.error("Dataset is empty! Check DATASET_DIR in config.py")
        sys.exit(1)
    
    logger.info(f"Dataset distribution:\n{df['category'].value_counts().to_string()}")
    
    # ── Step 2: Preprocess ───────────────────────
    logger.info("\n[Step 2] Preprocessing text...")
    df["processed_text"] = df["text"].apply(preprocess_text)
    
    # ── Step 3: Train/Test Split ─────────────────
    logger.info("\n[Step 3] Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["processed_text"],
        df["category"],
        test_size=TRAIN_TEST_SPLIT_RATIO,
        random_state=RANDOM_STATE,
        stratify=df["category"],
    )
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    # ── Step 4: TF-IDF Vectorization ─────────────
    logger.info("\n[Step 4] Fitting TF-IDF Vectorizer...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words="english",
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    logger.info(f"TF-IDF matrix shape: {X_train_tfidf.shape}")
    
    # ── Step 5: Train Logistic Regression ────────────────────────
    logger.info("\n[Step 5] Training Logistic Regression...")
    start_time = time.time()
    
    lr_model = LogisticRegression(
    C=LOGISTIC_REGRESSION_C,
    penalty=LOGISTIC_REGRESSION_PENALTY,
    max_iter=5000,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1,
)
    lr_model.fit(X_train_tfidf, y_train)
    lr_train_time = time.time() - start_time
    
    # Evaluate Logistic Regression
    lr_predictions = lr_model.predict(X_test_tfidf)
    lr_accuracy = accuracy_score(y_test, lr_predictions)
    lr_precision = precision_score(y_test, lr_predictions, average="weighted")
    lr_recall = recall_score(y_test, lr_predictions, average="weighted")
    lr_f1 = f1_score(y_test, lr_predictions, average="weighted")
    
    logger.info(f"Logistic Regression Training time: {lr_train_time:.2f}s")
    logger.info(f"Logistic Regression Accuracy:  {lr_accuracy:.4f} ({lr_accuracy:.1%})")
    logger.info(f"Logistic Regression Precision: {lr_precision:.4f}")
    logger.info(f"Logistic Regression Recall:    {lr_recall:.4f}")
    logger.info(f"Logistic Regression F1 Score:  {lr_f1:.4f}")
    
    print("\n" + "=" * 50)
    print("Logistic Regression Classification Report:")
    print("=" * 50)
    lr_report = classification_report(y_test, lr_predictions)
    print(lr_report)
    
    # ── Step 6: Train Naive Bayes ────────────────
    logger.info("\n[Step 6] Training Naive Bayes (Multinomial)...")
    start_time = time.time()
    
    nb_model = MultinomialNB(alpha=0.1)
    nb_model.fit(X_train_tfidf, y_train)
    nb_train_time = time.time() - start_time
    
    # Evaluate NB
    nb_predictions = nb_model.predict(X_test_tfidf)
    nb_accuracy = accuracy_score(y_test, nb_predictions)
    nb_precision = precision_score(y_test, nb_predictions, average="weighted")
    nb_recall = recall_score(y_test, nb_predictions, average="weighted")
    nb_f1 = f1_score(y_test, nb_predictions, average="weighted")
    
    logger.info(f"NB Training time: {nb_train_time:.2f}s")
    logger.info(f"NB Accuracy:  {nb_accuracy:.4f} ({nb_accuracy:.1%})")
    logger.info(f"NB Precision: {nb_precision:.4f}")
    logger.info(f"NB Recall:    {nb_recall:.4f}")
    logger.info(f"NB F1 Score:  {nb_f1:.4f}")
    
    print("\n" + "=" * 50)
    print("Naive Bayes Classification Report:")
    print("=" * 50)
    nb_report = classification_report(y_test, nb_predictions)
    print(nb_report)
    
    # ── Step 7: Check Performance Threshold ──────
    target_accuracy = 0.85
    if lr_accuracy < target_accuracy:
        logger.warning(
            f"Logistic Regression accuracy {lr_accuracy:.1%} below target {target_accuracy:.0%}. "
            f"Attempting hyperparameter tuning..."
        )
        lr_model, lr_accuracy = _tune_logistic_regression(
            X_train_tfidf, X_test_tfidf, y_train, y_test
        )
        logger.info(f"Tuned Logistic Regression Accuracy: {lr_accuracy:.4f} ({lr_accuracy:.1%})")
    
    # ── Step 8: Save Models ──────────────────────
    logger.info("\n[Step 8] Saving trained models...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    tfidf_path = os.path.join(MODELS_DIR, TFIDF_VECTORIZER_FILE)
    lr_path = os.path.join(MODELS_DIR, LOGISTIC_REGRESSION_MODEL_FILE)
    nb_path = os.path.join(MODELS_DIR, NB_MODEL_FILE)
    
    joblib.dump(tfidf_vectorizer, tfidf_path)
    joblib.dump(lr_model, lr_path)
    joblib.dump(nb_model, nb_path)
    
    logger.info(f"TF-IDF Vectorizer saved to: {tfidf_path}")
    logger.info(f"Logistic Regression Model saved to: {lr_path}")
    logger.info(f"NB Model saved to:          {nb_path}")
    
    # ── Step 9: Save Evaluation Report ───────────
    logger.info("\n[Step 9] Saving evaluation report...")
    eval_report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": {
            "total_articles": len(df),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "categories": CATEGORIES,
            "distribution": df["category"].value_counts().to_dict(),
        },
        "tfidf": {
            "max_features": TFIDF_MAX_FEATURES,
            "ngram_range": list(TFIDF_NGRAM_RANGE),
            "vocabulary_size": len(tfidf_vectorizer.vocabulary_),
        },
        "logistic_regression": {
            "C": LOGISTIC_REGRESSION_C,
            "penalty": LOGISTIC_REGRESSION_PENALTY,
            "accuracy": round(lr_accuracy, 4),
            "precision": round(lr_precision, 4),
            "recall": round(lr_recall, 4),
            "f1_score": round(lr_f1, 4),
            "training_time_seconds": round(lr_train_time, 2),
            "classification_report": classification_report(
                y_test, lr_predictions, output_dict=True
            ),
            "confusion_matrix": confusion_matrix(y_test, lr_predictions).tolist(),
        },
        "naive_bayes": {
            "alpha": 0.1,
            "accuracy": round(nb_accuracy, 4),
            "precision": round(nb_precision, 4),
            "recall": round(nb_recall, 4),
            "f1_score": round(nb_f1, 4),
            "training_time_seconds": round(nb_train_time, 2),
            "classification_report": classification_report(
                y_test, nb_predictions, output_dict=True
            ),
            "confusion_matrix": confusion_matrix(y_test, nb_predictions).tolist(),
        },
    }
    
    eval_path = os.path.join(REPORTS_DIR, "model_evaluation.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2, default=str)
    logger.info(f"Evaluation report saved to: {eval_path}")
    
    # ── Summary ──────────────────────────────────
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE — SUMMARY")
    print("=" * 60)
    print(f"  Logistic Regression Accuracy:     {lr_accuracy:.1%}  {'✓' if lr_accuracy >= target_accuracy else '✗'}")
    print(f"  NB Accuracy:      {nb_accuracy:.1%}")
    print(f"  Target:           {target_accuracy:.0%}")
    print(f"  Models saved to:  {MODELS_DIR}")
    print(f"  Report saved to:  {eval_path}")
    print("=" * 60)
    
    return lr_accuracy, nb_accuracy


def _tune_logistic_regression(X_train, X_test, y_train, y_test):
    """Hyperparameter tuning for Logistic Regression."""

    logger.info(
        "Running GridSearchCV for Logistic Regression tuning..."
    )

    param_grid = {
        "C": [0.1, 0.5, 1.0, 5.0, 10.0],
        "max_iter": [5000],
    }

    grid_search = GridSearchCV(
        LogisticRegression(
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    best_predictions = best_model.predict(X_test)

    best_accuracy = accuracy_score(
        y_test,
        best_predictions
    )

    logger.info(
        f"Best Logistic Regression params: "
        f"{grid_search.best_params_}"
    )

    logger.info(
        f"Best CV score: "
        f"{grid_search.best_score_:.4f}"
    )

    logger.info(
        f"Best test accuracy: "
        f"{best_accuracy:.4f}"
    )

    return best_model, best_accuracy

if __name__ == "__main__":
    train_and_evaluate()

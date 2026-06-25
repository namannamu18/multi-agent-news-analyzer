"""
Configuration management for Multi-Agent News Analyzer.
Central location for all thresholds, paths, and constants.
"""

import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets", "BBC", "bbc")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "trained")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Create directories if they don't exist
for _dir in [MODELS_DIR, REPORTS_DIR, LOGS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ──────────────────────────────────────────────
# Categories
# ──────────────────────────────────────────────
CATEGORIES = ["business", "entertainment", "politics", "sport", "tech"]

# ──────────────────────────────────────────────
# Confidence Thresholds
# ──────────────────────────────────────────────
CATEGORY_CONFIDENCE_THRESHOLD = 0.40
SENTIMENT_CONFIDENCE_THRESHOLD = 0.70  # For logging only; keep DistilBERT result
KEYWORD_MIN_COUNT = 5
SUMMARY_MIN_WORDS = 30
SUMMARY_MIN_RATIO = 0.10
SUMMARY_MAX_RATIO = 0.25

# ──────────────────────────────────────────────
# Q&A Agent Thresholds
# ──────────────────────────────────────────────
RELEVANCE_THRESHOLD = 0.25
QA_CONFIDENCE_MIN = 0.30
QA_CONTEXT_HISTORY_SIZE = 3  # Number of Q&A pairs to prepend as context

# ──────────────────────────────────────────────
# System Health Scoring
# ──────────────────────────────────────────────
HEALTH_DEDUCTION_BACKUP_USED = 10
HEALTH_DEDUCTION_AGENT_CRASH = 20
HEALTH_DEDUCTION_LOW_CONFIDENCE = 5

# ──────────────────────────────────────────────
# Model Names & Identifiers
# ──────────────────────────────────────────────
DISTILBERT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ROBERTA_SQUAD_MODEL = "deepset/roberta-base-squad2"
SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
BART_SUMMARIZER_MODEL = "facebook/bart-large-cnn"

# ──────────────────────────────────────────────
# Trained Model File Names
# ──────────────────────────────────────────────
LOGISTIC_REGRESSION_MODEL_FILE = "category_lr_v1.joblib"
NB_MODEL_FILE = "category_nb_v1.joblib"
TFIDF_VECTORIZER_FILE = "tfidf_vectorizer_v1.joblib"

# ──────────────────────────────────────────────
# Training Configuration
# ──────────────────────────────────────────────
TRAIN_TEST_SPLIT_RATIO = 0.20
RANDOM_STATE = 42
LOGISTIC_REGRESSION_PENALTY = "l2"
LOGISTIC_REGRESSION_C = 1.0
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)

# ──────────────────────────────────────────────
# Summarization
# ──────────────────────────────────────────────
TEXTRANK_SENTENCE_COUNT = 3

# ──────────────────────────────────────────────
# Keywords
# ──────────────────────────────────────────────
TFIDF_TOP_KEYWORDS = 10
KEYBERT_TOP_KEYWORDS = 10

# ──────────────────────────────────────────────
# Agent Names
# ──────────────────────────────────────────────
AGENT_NAMES = [
    "Document Processing Agent",
    "Article Segmentation Agent",
    "Category Classification Agent",
    "Sentiment Analysis Agent",
    "Keyword Extraction Agent",
    "Summarization Agent",
    "Monitor Agent",
    "Report Generator Agent",
    "News Q&A Agent",
]

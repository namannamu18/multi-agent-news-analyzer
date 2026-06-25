"""
Model Manager — Centralized lazy loading and unloading of ML/NLP models.
Implements resource management to keep memory usage under control.
"""

import gc
import joblib
import os
from utils.logger import setup_logger
from utils.config import (
    MODELS_DIR,
    LOGISTIC_REGRESSION_MODEL_FILE,
    NB_MODEL_FILE,
    TFIDF_VECTORIZER_FILE,
    DISTILBERT_MODEL,
    ROBERTA_SQUAD_MODEL,
    SENTENCE_TRANSFORMER_MODEL,
    BART_SUMMARIZER_MODEL,
)

logger = setup_logger("ModelManager")


class ModelManager:
    """Singleton-style model manager that lazily loads and caches models.
    
    Models are loaded on first request and cached. They can be explicitly
    unloaded to free memory. Backup models are never loaded preemptively.
    """

    def __init__(self):
        self._cache: dict = {}
        self._loaded_keys: list[str] = []

    def _register(self, key: str, model):
        """Cache a loaded model."""
        self._cache[key] = model
        if key not in self._loaded_keys:
            self._loaded_keys.append(key)
        logger.info(f"Model loaded and cached: {key}")

    def unload(self, key: str):
        """Unload a model from cache to free memory."""
        if key in self._cache:
            del self._cache[key]
            self._loaded_keys.remove(key)
            gc.collect()
            logger.info(f"Model unloaded: {key}")

    def unload_all(self):
        """Unload all cached models."""
        keys = list(self._cache.keys())
        for key in keys:
            self.unload(key)
        gc.collect()
        logger.info("All models unloaded.")

    def unload_analysis_models(self):
        """Unload analysis models to free memory before Q&A mode."""
        analysis_keys = [
            "logistic_regression", "naive_bayes", "tfidf_vectorizer",
            "distilbert_sentiment", "keybert", "bart_summarizer",
        ]
        for key in analysis_keys:
            if key in self._cache:
                self.unload(key)
        gc.collect()
        logger.info("Analysis models unloaded for Q&A mode.")

    # ── Scikit-Learn Models (from disk) ──────────────────────

    def get_tfidf_vectorizer(self):
        """Load the trained TF-IDF vectorizer."""
        key = "tfidf_vectorizer"
        if key not in self._cache:
            path = os.path.join(MODELS_DIR, TFIDF_VECTORIZER_FILE)
            if not os.path.exists(path):
                raise FileNotFoundError(f"TF-IDF vectorizer not found at {path}. Run train.py first.")
            model = joblib.load(path)
            self._register(key, model)
        return self._cache[key]

    def get_logistic_regression_model(self):
        """Load the trained Logistic Regression classifier."""
        key = "logistic_regression"
        if key not in self._cache:
            path = os.path.join(MODELS_DIR, LOGISTIC_REGRESSION_MODEL_FILE)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Logistic Regression model not found at {path}. Run train.py first.")
            model = joblib.load(path)
            self._register(key, model)
        return self._cache[key]

    def get_naive_bayes_model(self):
        """Load the trained Naive Bayes classifier."""
        key = "naive_bayes"
        if key not in self._cache:
            path = os.path.join(MODELS_DIR, NB_MODEL_FILE)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Naive Bayes model not found at {path}. Run train.py first.")
            model = joblib.load(path)
            self._register(key, model)
        return self._cache[key]

    # ── Transformer Models (from HuggingFace) ───────────────

    def get_distilbert_sentiment(self):
        """Load the DistilBERT sentiment analysis pipeline."""
        key = "distilbert_sentiment"
        if key not in self._cache:
            from transformers import pipeline
            logger.info(f"Loading sentiment model: {DISTILBERT_MODEL}")
            pipe = pipeline(
                "sentiment-analysis",
                model=DISTILBERT_MODEL,
                truncation=True,
                max_length=512,
            )
            self._register(key, pipe)
        return self._cache[key]

    def get_vader_analyzer(self):
        """Load the VADER sentiment analyzer (emergency backup)."""
        key = "vader"
        if key not in self._cache:
            import nltk
            try:
                nltk.data.find("sentiment/vader_lexicon.zip")
            except LookupError:
                nltk.download("vader_lexicon", quiet=True)
            from nltk.sentiment import SentimentIntensityAnalyzer
            analyzer = SentimentIntensityAnalyzer()
            self._register(key, analyzer)
        return self._cache[key]

    def get_keybert_model(self):
        """Load the KeyBERT keyword extraction model."""
        key = "keybert"
        if key not in self._cache:
            from keybert import KeyBERT
            logger.info("Loading KeyBERT model...")
            model = KeyBERT()
            self._register(key, model)
        return self._cache[key]

    def get_sentence_transformer(self):
        """Load the Sentence Transformer model for relevance detection."""
        key = "sentence_transformer"
        if key not in self._cache:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading Sentence Transformer: {SENTENCE_TRANSFORMER_MODEL}")
            model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
            self._register(key, model)
        return self._cache[key]

    def get_qa_pipeline(self):
        """Load the extractive QA pipeline (roberta-base-squad2)."""
        key = "qa_pipeline"
        if key not in self._cache:
            from transformers import pipeline
            logger.info(f"Loading QA model: {ROBERTA_SQUAD_MODEL}")
            pipe = pipeline(
                "question-answering",
                model=ROBERTA_SQUAD_MODEL,
                truncation=True,
            )
            self._register(key, pipe)
        return self._cache[key]

    def get_bart_summarizer(self):
        """Load the BART summarization pipeline (backup summarizer)."""
        key = "bart_summarizer"
        if key not in self._cache:
            from transformers import pipeline
            logger.info(f"Loading BART summarizer: {BART_SUMMARIZER_MODEL}")
            pipe = pipeline(
                "summarization",
                model=BART_SUMMARIZER_MODEL,
                truncation=True,
            )
            self._register(key, pipe)
        return self._cache[key]

    @property
    def loaded_models(self) -> list[str]:
        """Return the list of currently loaded model keys."""
        return self._loaded_keys.copy()


# Global singleton instance
model_manager = ModelManager()

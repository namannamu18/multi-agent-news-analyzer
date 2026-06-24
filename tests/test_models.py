"""
Model loading, prediction, and backup trigger tests.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import MODELS_DIR, SVM_MODEL_FILE, NB_MODEL_FILE, TFIDF_VECTORIZER_FILE


def models_available():
    """Check if all trained model files exist."""
    files = [SVM_MODEL_FILE, NB_MODEL_FILE, TFIDF_VECTORIZER_FILE]
    return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in files)


# ────────────────────────────────────────────────
# Model File Tests
# ────────────────────────────────────────────────
class TestModelFiles:
    """Test that trained model files exist and are valid."""

    @pytest.fixture(autouse=True)
    def check_models(self):
        if not models_available():
            pytest.skip("Trained models not found. Run train.py first.")

    def test_svm_model_exists(self):
        """Test SVM model file exists."""
        path = os.path.join(MODELS_DIR, SVM_MODEL_FILE)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_nb_model_exists(self):
        """Test Naive Bayes model file exists."""
        path = os.path.join(MODELS_DIR, NB_MODEL_FILE)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_tfidf_vectorizer_exists(self):
        """Test TF-IDF vectorizer file exists."""
        path = os.path.join(MODELS_DIR, TFIDF_VECTORIZER_FILE)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0


# ────────────────────────────────────────────────
# Model Manager Tests
# ────────────────────────────────────────────────
class TestModelManager:
    """Test the centralized model manager."""

    @pytest.fixture(autouse=True)
    def check_models(self):
        if not models_available():
            pytest.skip("Trained models not found. Run train.py first.")

    def test_load_tfidf_vectorizer(self):
        """Test lazy loading of TF-IDF vectorizer."""
        from models.model_manager import ModelManager
        manager = ModelManager()
        vectorizer = manager.get_tfidf_vectorizer()

        assert vectorizer is not None
        assert hasattr(vectorizer, "transform")
        assert "tfidf_vectorizer" in manager.loaded_models

    def test_load_svm_model(self):
        """Test lazy loading of SVM model."""
        from models.model_manager import ModelManager
        manager = ModelManager()
        svm = manager.get_svm_model()

        assert svm is not None
        assert hasattr(svm, "predict")
        assert "svm" in manager.loaded_models

    def test_load_naive_bayes_model(self):
        """Test lazy loading of Naive Bayes model."""
        from models.model_manager import ModelManager
        manager = ModelManager()
        nb = manager.get_naive_bayes_model()

        assert nb is not None
        assert hasattr(nb, "predict")
        assert hasattr(nb, "predict_proba")
        assert "naive_bayes" in manager.loaded_models

    def test_unload_model(self):
        """Test model unloading."""
        from models.model_manager import ModelManager
        manager = ModelManager()
        manager.get_tfidf_vectorizer()  # Load it
        assert "tfidf_vectorizer" in manager.loaded_models

        manager.unload("tfidf_vectorizer")
        assert "tfidf_vectorizer" not in manager.loaded_models

    def test_unload_all(self):
        """Test unloading all models."""
        from models.model_manager import ModelManager
        manager = ModelManager()
        manager.get_tfidf_vectorizer()
        manager.get_svm_model()
        assert len(manager.loaded_models) >= 2

        manager.unload_all()
        assert len(manager.loaded_models) == 0

    def test_caching(self):
        """Test that models are cached (same object returned)."""
        from models.model_manager import ModelManager
        manager = ModelManager()
        v1 = manager.get_tfidf_vectorizer()
        v2 = manager.get_tfidf_vectorizer()

        assert v1 is v2  # Same object (cached)


# ────────────────────────────────────────────────
# Model Prediction Tests
# ────────────────────────────────────────────────
class TestModelPredictions:
    """Test that models make reasonable predictions."""

    @pytest.fixture(autouse=True)
    def check_models(self):
        if not models_available():
            pytest.skip("Trained models not found. Run train.py first.")

    def test_svm_prediction_format(self):
        """Test SVM prediction returns a valid category."""
        from models.model_manager import ModelManager
        manager = ModelManager()
        vectorizer = manager.get_tfidf_vectorizer()
        svm = manager.get_svm_model()

        text = "The stock market surged today with tech companies leading gains."
        tfidf = vectorizer.transform([text])
        prediction = svm.predict(tfidf)[0]

        valid_categories = ["business", "entertainment", "politics", "sport", "tech"]
        assert prediction in valid_categories

    def test_nb_prediction_with_probabilities(self):
        """Test NB prediction returns probabilities."""
        from models.model_manager import ModelManager
        import numpy as np

        manager = ModelManager()
        vectorizer = manager.get_tfidf_vectorizer()
        nb = manager.get_naive_bayes_model()

        text = "Manchester United won the football match in a thrilling derby."
        tfidf = vectorizer.transform([text])
        prediction = nb.predict(tfidf)[0]
        probs = nb.predict_proba(tfidf)[0]

        valid_categories = ["business", "entertainment", "politics", "sport", "tech"]
        assert prediction in valid_categories
        assert len(probs) == len(valid_categories)
        assert abs(sum(probs) - 1.0) < 0.01  # Probabilities should sum to ~1


# ────────────────────────────────────────────────
# Evaluation Report Tests
# ────────────────────────────────────────────────
class TestEvaluationReport:
    """Test that evaluation report exists and is valid."""

    def test_evaluation_report_exists(self):
        """Test evaluation report file exists."""
        from utils.config import REPORTS_DIR
        report_path = os.path.join(REPORTS_DIR, "model_evaluation.json")
        if not os.path.exists(report_path):
            pytest.skip("Evaluation report not found. Run train.py first.")

        assert os.path.getsize(report_path) > 0

    def test_evaluation_report_format(self):
        """Test evaluation report has correct format."""
        import json
        from utils.config import REPORTS_DIR

        report_path = os.path.join(REPORTS_DIR, "model_evaluation.json")
        if not os.path.exists(report_path):
            pytest.skip("Evaluation report not found. Run train.py first.")

        with open(report_path, "r") as f:
            report = json.load(f)

        assert "svm" in report
        assert "naive_bayes" in report
        assert "accuracy" in report["svm"]
        assert "accuracy" in report["naive_bayes"]

    def test_svm_accuracy_threshold(self):
        """Test SVM accuracy meets target threshold."""
        import json
        from utils.config import REPORTS_DIR

        report_path = os.path.join(REPORTS_DIR, "model_evaluation.json")
        if not os.path.exists(report_path):
            pytest.skip("Evaluation report not found. Run train.py first.")

        with open(report_path, "r") as f:
            report = json.load(f)

        svm_accuracy = report["svm"]["accuracy"]
        assert svm_accuracy >= 0.85, f"SVM accuracy {svm_accuracy:.1%} below 85% target"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

"""
Agent 3: Category Classification Agent
Classifies news articles into: Business, Entertainment, Politics, Sport, Tech.
Primary: TF-IDF + SVM
Backup: TF-IDF + Naive Bayes (ONLY if SVM fails)
"""

from agents.base_agent import BaseAgent
from models.model_manager import model_manager


class CategoryClassificationAgent(BaseAgent):
    """Classify article into news category with confidence score."""

    def __init__(self):
        super().__init__("Category Classification Agent")

    def execute(self, data: dict) -> dict:
        """
        Classify the article text.

        Args:
            data: Must contain 'article_text'.

        Returns:
            data with category information added.
        """
        self._start()

        try:
            article_text = data.get("article_text", "")

            if not article_text:
                raise ValueError(
                    "No article text available for classification."
                )

            # PRIMARY MODEL → SVM
            category, confidence = self._classify_svm(article_text)

            data["category"] = category
            data["category_confidence"] = round(confidence * 100, 1)
            data["category_model_used"] = "SVM"
            data["low_confidence_category"] = (
    round(confidence * 100, 1) < 50
)

            self._succeed(
                model_used="SVM",
                confidence=round(confidence * 100, 1)
            )

        except Exception as e:

            # BACKUP MODEL → Naive Bayes
            try:
                self.logger.error(
                    f"SVM failed: {e}. Switching to Naive Bayes backup."
                )

                category, confidence = self._classify_naive_bayes(
                    data.get("article_text", "")
                )

                data["category"] = category
                data["category_confidence"] = round(confidence * 100, 1)
                data["category_model_used"] = "Naive Bayes"
                data["low_confidence_category"] = (
    round(confidence * 100, 1) < 50
)

                self._recover(
                    model_used="Naive Bayes",
                    confidence=round(confidence * 100, 1)
                )

            except Exception as backup_error:

                self._fail(
                    f"Both SVM and Naive Bayes failed: "
                    f"{e} | {backup_error}"
                )

                data["category"] = "Unknown"
                data["category_confidence"] = 0.0
                data["category_model_used"] = "None"

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()

        return data

    def _classify_svm(self, text: str) -> tuple[str, float]:
        """
        Classify using TF-IDF + SVM.
        """

        vectorizer = model_manager.get_tfidf_vectorizer()
        svm_model = model_manager.get_svm_model()

        tfidf_vector = vectorizer.transform([text])

        prediction = svm_model.predict(tfidf_vector)[0]

        decision = svm_model.decision_function(tfidf_vector)

        import numpy as np
        from scipy.special import softmax

        probs = softmax(decision, axis=1)[0]

        confidence = float(np.max(probs))

        return prediction, confidence

    def _classify_naive_bayes(self, text: str) -> tuple[str, float]:
        """
        Classify using TF-IDF + Naive Bayes.
        """

        vectorizer = model_manager.get_tfidf_vectorizer()
        nb_model = model_manager.get_naive_bayes_model()

        tfidf_vector = vectorizer.transform([text])

        prediction = nb_model.predict(tfidf_vector)[0]

        import numpy as np

        probs = nb_model.predict_proba(tfidf_vector)[0]

        confidence = float(np.max(probs))

        return prediction, confidence
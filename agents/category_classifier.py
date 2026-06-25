"""
Agent 3: Category Classification Agent
Classifies news articles into: Business, Entertainment, Politics, Sport, Tech.
Primary: TF-IDF + logistic regression
Backup: TF-IDF + Naive Bayes (ONLY if Logistic Regression fails)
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

            # PRIMARY MODEL → Loguistic Regression
            category, confidence = self._classify_logistic_regression(article_text)

            data["category"] = category
            data["category_confidence"] = round(confidence * 100, 1)
            data["category_model_used"] = "Logistic Regression"
            data["low_confidence_category"] = (
    round(confidence * 100, 1) < 35
)

            self._succeed(
                model_used="Logistic Regression",
                confidence=round(confidence * 100, 1)
            )

        except Exception as e:

            # BACKUP MODEL → Naive Bayes
            try:
                self.logger.error(
                    f"Logistic Regression failed: {e}. Switching to Naive Bayes backup."
                )

                category, confidence = self._classify_naive_bayes(
                    data.get("article_text", "")
                )

                data["category"] = category
                data["category_confidence"] = round(confidence * 100, 1)
                data["category_model_used"] = "Naive Bayes"
                data["low_confidence_category"] = (
    round(confidence * 100, 1) < 35
)

                self._recover(
                    model_used="Naive Bayes",
                    confidence=round(confidence * 100, 1)
                )

            except Exception as backup_error:

                self._fail(
                    f"Both Logistic Regression and Naive Bayes failed: "
                    f"{e} | {backup_error}"
                )

                data["category"] = "Unknown"
                data["category_confidence"] = 0.0
                data["category_model_used"] = "None"

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()

        return data

    def _classify_logistic_regression(self, text: str) -> tuple[str, float]:
        """
        Classify using TF-IDF + Logistic Regression.
        """

        vectorizer = model_manager.get_tfidf_vectorizer()
        lr_model = model_manager.get_logistic_regression_model()
        

        tfidf_vector = vectorizer.transform([text])

        # prediction = lr_model.predict(tfidf_vector)[0]

        # decision = lr_model.decision_function(tfidf_vector)

        # import numpy as np
        # from scipy.special import softmax

        # probs = softmax(decision, axis=1)[0]

        # confidence = float(np.max(probs))
        prediction = lr_model.predict(tfidf_vector)[0]

        import numpy as np

        probs = lr_model.predict_proba(tfidf_vector)[0]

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
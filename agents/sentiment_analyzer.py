"""
Agent 4: Sentiment Analysis Agent
Determines article sentiment: Positive, Negative, Neutral.
Primary: DistilBERT | Emergency Backup: VADER (only on model failure/OOM).
Low confidence does NOT trigger backup — DistilBERT result is kept.
"""

from agents.base_agent import BaseAgent
from models.model_manager import model_manager
from utils.config import SENTIMENT_CONFIDENCE_THRESHOLD


class SentimentAnalysisAgent(BaseAgent):
    """Analyze article sentiment with confidence score."""

    def __init__(self):
        super().__init__("Sentiment Analysis Agent")

    def execute(self, data: dict) -> dict:
        """Analyze sentiment of the article text.
        
        Args:
            data: Must contain 'article_text'.
            
        Returns:
            data with 'sentiment', 'sentiment_confidence', 'sentiment_model_used' added.
        """
        self._start()

        try:
            article_text = data.get("article_text", "")
            if not article_text:
                raise ValueError("No article text available for sentiment analysis.")

            # Primary: DistilBERT
            sentiment, confidence = self._analyze_distilbert(article_text)

            data["sentiment"] = sentiment
            data["sentiment_confidence"] = confidence
            data["sentiment_model_used"] = "DistilBERT"

            if confidence < SENTIMENT_CONFIDENCE_THRESHOLD * 100:
                self.logger.warning(
                    f"DistilBERT confidence {confidence:.1f}% below threshold "
                    f"{SENTIMENT_CONFIDENCE_THRESHOLD:.0%}, but KEEPING result "
                    f"(DistilBERT at low confidence > VADER on news)"
                )

            self._succeed(model_used="DistilBERT", confidence=confidence)

        except Exception as e:
            # Model failure/OOM/load error → Emergency switch to VADER
            self.logger.error(
                f"DistilBERT failed ({e}), switching to VADER (emergency backup)"
            )
            try:
                article_text = data.get("article_text", "")
                sentiment, confidence = self._analyze_vader(article_text)
                data["sentiment"] = sentiment
                data["sentiment_confidence"] = confidence
                data["sentiment_model_used"] = "VADER"
                self._recover(model_used="VADER", confidence=confidence)
            except Exception as vader_error:
                self._fail(f"Both DistilBERT and VADER failed: {e} | {vader_error}")
                data["sentiment"] = "Unknown"
                data["sentiment_confidence"] = 0.0
                data["sentiment_model_used"] = "None"

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()
        return data

    def _analyze_distilbert(self, text: str) -> tuple[str, float]:
        """Analyze sentiment using DistilBERT, handling long texts by chunking."""

        pipe = model_manager.get_distilbert_sentiment()

        max_chars = 2000

        if len(text) > max_chars:
            chunks = [text[i:i + max_chars] for i in range(0, len(text), max_chars)]
            chunks = chunks[:3]
        else:
            chunks = [text]

        positive_scores = []
        negative_scores = []
        neutral_scores = []

        for chunk in chunks:
            result = pipe(chunk)[0]

            label = result["label"].lower().strip()
            score = float(result["score"])

            if label == "positive":
                positive_scores.append(score)

            elif label == "negative":
                negative_scores.append(score)

            elif label == "neutral":
                neutral_scores.append(score)

        avg_positive = (
            sum(positive_scores) / len(positive_scores)
            if positive_scores else 0
        )

        avg_negative = (
            sum(negative_scores) / len(negative_scores)
            if negative_scores else 0
        )

        avg_neutral = (
            sum(neutral_scores) / len(neutral_scores)
            if neutral_scores else 0
        )

        scores = {
            "Positive": avg_positive,
            "Negative": avg_negative,
            "Neutral": avg_neutral,
        }

        sentiment = max(scores, key=scores.get)
        confidence = scores[sentiment] * 100

        return sentiment, round(confidence, 2)
        

    def _analyze_vader(self, text: str) -> tuple[str, float]:
        """Analyze sentiment using VADER (emergency backup).
        
        VADER is rule-based and always works, but is weaker on formal news text.
        """
        analyzer = model_manager.get_vader_analyzer()
        scores = analyzer.polarity_scores(text)
        compound = scores["compound"]

        if compound >= 0.05:
            sentiment = "Positive"
            confidence = min(scores["pos"] * 100 + 50, 95)
        elif compound <= -0.05:
            sentiment = "Negative"
            confidence = min(scores["neg"] * 100 + 50, 95)
        else:
            sentiment = "Neutral"
            confidence = min(scores["neu"] * 100, 95)

        return sentiment, round(confidence, 2)

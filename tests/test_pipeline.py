"""
Integration tests for the complete news analysis pipeline.
Tests end-to-end flow and agent communication.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline.orchestrator import NewsPipeline
from utils.config import MODELS_DIR, SVM_MODEL_FILE


# ── Sample Data ──────────────────────────────────
TECH_ARTICLE = """
Google has unveiled its latest artificial intelligence model, Gemini, which
the company claims surpasses all previous AI systems in benchmark tests.
The model demonstrates remarkable capabilities in natural language processing,
code generation, and multimodal understanding. CEO Sundar Pichai described
Gemini as a breakthrough in AI technology that will transform how people
interact with computers. The model is available in three sizes: Ultra, Pro,
and Nano, designed for different computing environments. Industry analysts
predict that Gemini will intensify the AI arms race between Google, OpenAI,
and other major tech companies. Google plans to integrate Gemini across its
product lineup, including Search, Gmail, and Google Cloud. The company
invested over $10 billion in AI research and development this year.
"""

SPORT_ARTICLE = """
Manchester United secured a dramatic 3-2 victory over Manchester City in the
Premier League derby at Old Trafford. Marcus Rashford scored a stunning
hat-trick, including an injury-time winner that sent the home crowd into
delirium. The match was full of controversy, with two penalty decisions and
a red card that left City manager Pep Guardiola furious on the touchline.
United manager Erik ten Hag praised his team's resilience and fighting spirit.
The result moves United up to fourth in the table, while City's title hopes
suffered a significant blow. Over 75,000 fans witnessed one of the most
exciting derbies in recent memory. Post-match analysis highlighted
Rashford's exceptional performance and the tactical battle between the
two managers. Football pundits are calling it the match of the season.
"""


@pytest.fixture
def pipeline():
    """Create a fresh pipeline instance."""
    return NewsPipeline()


def models_available():
    """Check if trained models are available."""
    return os.path.exists(os.path.join(MODELS_DIR, SVM_MODEL_FILE))


# ────────────────────────────────────────────────
# End-to-End Pipeline Tests
# ────────────────────────────────────────────────
class TestFullPipeline:
    """End-to-end integration tests for the news analysis pipeline."""

    @pytest.fixture(autouse=True)
    def check_models(self):
        if not models_available():
            pytest.skip("Trained models not found. Run train.py first.")

    def test_text_pipeline_complete(self, pipeline):
        """Test complete pipeline with text input."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        # Verify all expected outputs are present
        assert "cleaned_text" in results
        assert "article_text" in results
        assert "category" in results
        assert "category_confidence" in results
        assert "sentiment" in results
        assert "sentiment_confidence" in results
        assert "keywords" in results
        assert "summary" in results
        assert "system_health" in results
        assert "report_json" in results
        assert "report_pdf_path" in results
        assert "qa_ready" in results

    def test_pipeline_category_output(self, pipeline):
        """Test that category output is valid."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        valid_categories = ["business", "entertainment", "politics", "sport", "tech"]
        assert results["category"] in valid_categories or results["category"] == "Unknown"
        assert 0 <= results["category_confidence"] <= 100

    def test_pipeline_sentiment_output(self, pipeline):
        """Test that sentiment output is valid."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        valid_sentiments = ["Positive", "Negative", "Neutral", "Unknown"]
        assert results["sentiment"] in valid_sentiments
        assert 0 <= results["sentiment_confidence"] <= 100

    def test_pipeline_keywords_output(self, pipeline):
        """Test that keywords are extracted."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        assert isinstance(results["keywords"], list)

    def test_pipeline_summary_output(self, pipeline):
        """Test that summary is generated."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        assert len(results["summary"]) > 0
        assert len(results["summary"]) < len(TECH_ARTICLE)

    def test_pipeline_report_json_schema(self, pipeline):
        """Test that JSON report matches expected schema."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        report = results["report_json"]
        required_keys = [
            "title", "input_type", "category", "category_confidence",
            "sentiment", "sentiment_confidence", "keywords", "summary",
            "system_health", "recovery_actions", "agent_status", "timestamp",
        ]
        for key in required_keys:
            assert key in report, f"Missing key in report: {key}"

    def test_pipeline_pdf_report_generated(self, pipeline):
        """Test that PDF report file is generated."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        pdf_path = results.get("report_pdf_path", "")
        assert pdf_path, "PDF path is empty"
        assert os.path.exists(pdf_path), f"PDF file not found: {pdf_path}"

    def test_pipeline_agent_statuses(self, pipeline):
        """Test that all agent statuses are recorded."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        agent_statuses = results.get("agent_statuses", {})
        expected_agents = [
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
        for agent_name in expected_agents:
            assert agent_name in agent_statuses, f"Missing status for: {agent_name}"

    def test_pipeline_system_health(self, pipeline):
        """Test that system health score is computed."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        results = pipeline.analyze(input_data)

        assert 0 <= results["system_health"] <= 100

    def test_sport_article_classification(self, pipeline):
        """Test classification of a sport article."""
        input_data = {"input_type": "text", "raw_text": SPORT_ARTICLE}
        results = pipeline.analyze(input_data)

        assert results["category"] in ["business", "entertainment", "politics", "sport", "tech"]


# ────────────────────────────────────────────────
# Q&A Pipeline Tests
# ────────────────────────────────────────────────
class TestQAPipeline:
    """Tests for the Q&A flow after pipeline completion."""

    @pytest.fixture(autouse=True)
    def check_models(self):
        if not models_available():
            pytest.skip("Trained models not found. Run train.py first.")

    def test_qa_after_analysis(self, pipeline):
        """Test asking a question after analysis."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        pipeline.analyze(input_data)

        response = pipeline.ask_question("What is this article about?")
        assert "answer" in response
        assert len(response["answer"]) > 0

    def test_qa_before_analysis(self, pipeline):
        """Test asking a question before analysis returns error."""
        response = pipeline.ask_question("What is this article about?")
        assert "Please analyze an article first" in response["answer"]

    def test_qa_with_history(self, pipeline):
        """Test Q&A with conversation history."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        pipeline.analyze(input_data)

        # First question
        response1 = pipeline.ask_question("What is this article about?")
        history = [{"question": "What is this article about?", "answer": response1["answer"]}]

        # Follow-up question
        response2 = pipeline.ask_question("Tell me more about it.", history)
        assert "answer" in response2


# ────────────────────────────────────────────────
# Failure Scenario Tests
# ────────────────────────────────────────────────
class TestFailureScenarios:
    """Tests for error handling and recovery."""

    @pytest.fixture(autouse=True)
    def check_models(self):
        if not models_available():
            pytest.skip("Trained models not found. Run train.py first.")

    def test_empty_text_handling(self, pipeline):
        """Test pipeline handling of empty text input."""
        input_data = {"input_type": "text", "raw_text": ""}
        results = pipeline.analyze(input_data)

        # Pipeline should handle gracefully, not crash
        assert "agent_statuses" in results

    def test_pipeline_reset(self, pipeline):
        """Test pipeline reset for new analysis."""
        input_data = {"input_type": "text", "raw_text": TECH_ARTICLE}
        pipeline.analyze(input_data)

        assert pipeline.is_ready

        pipeline.reset()
        assert not pipeline.is_ready


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

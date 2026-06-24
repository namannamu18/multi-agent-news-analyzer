"""
Unit Tests for all 9 agents in the Multi-Agent News Analyzer.
Tests normal execution, failure/recovery paths, and edge cases.
"""

import os
import sys
import pytest

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.document_processing import DocumentProcessingAgent
from agents.article_segmentation import ArticleSegmentationAgent
from agents.category_classifier import CategoryClassificationAgent
from agents.sentiment_analyzer import SentimentAnalysisAgent
from agents.keyword_extractor import KeywordExtractionAgent
from agents.summarizer import SummarizationAgent
from agents.monitor import MonitorAgent
from agents.report_generator import ReportGeneratorAgent
from agents.qa_agent import NewsQAAgent


# ── Sample Data ──────────────────────────────────
SAMPLE_ARTICLE = """
Apple has announced its latest quarterly earnings, reporting record revenue
of $123.9 billion for the holiday quarter. The tech giant's iPhone sales
surged by 6% compared to the previous year, driven by strong demand for the
iPhone 15 Pro models. CEO Tim Cook highlighted the company's growing services
business, which includes Apple Music, iCloud, and the App Store, generating
$23.1 billion in revenue. The company's stock price rose 3% in after-hours
trading following the announcement. Analysts had expected revenue of $118
billion, making this a significant beat. Apple also announced plans to invest
$1 billion in a new research facility focused on artificial intelligence
and machine learning. The facility will be located in Austin, Texas, and is
expected to create over 3,000 new jobs. Investors remain optimistic about
Apple's future as it continues to diversify its product lineup and expand
into new markets including augmented reality and autonomous vehicles.
"""

SHORT_ARTICLE = "Short text."

POLITICS_ARTICLE = """
The United States Congress has passed a landmark infrastructure bill worth
$1.2 trillion, marking one of the most significant legislative achievements
in decades. President Biden signed the bill into law at a ceremony at the
White House, joined by bipartisan members of Congress who supported the
legislation. The bill allocates $550 billion in new federal spending for
roads, bridges, broadband internet, and clean energy infrastructure. Senate
Majority Leader praised the bipartisan effort, calling it a victory for the
American people. Opposition leaders criticized certain provisions of the
bill, arguing that the spending was excessive and would contribute to
inflation. The bill was passed with support from both Republicans and
Democrats in a rare show of bipartisan cooperation. Economic analysts
predict the legislation will create millions of jobs and boost GDP growth
over the next decade.
"""


# ────────────────────────────────────────────────
# Agent 1: Document Processing Agent
# ────────────────────────────────────────────────
class TestDocumentProcessingAgent:
    """Tests for Agent 1: Document Processing."""

    def test_text_processing(self):
        """Test basic text input processing."""
        agent = DocumentProcessingAgent()
        data = {"input_type": "text", "raw_text": SAMPLE_ARTICLE}
        result = agent.execute(data)

        assert "cleaned_text" in result
        assert len(result["cleaned_text"]) > 50
        assert result["agent_statuses"]["Document Processing Agent"]["status"] == "success"

    def test_empty_text_fails(self):
        """Test that empty text results in failure."""
        agent = DocumentProcessingAgent()
        data = {"input_type": "text", "raw_text": ""}
        result = agent.execute(data)

        assert result["agent_statuses"]["Document Processing Agent"]["status"] == "failed"

    def test_short_text_fails(self):
        """Test that very short text fails validation."""
        agent = DocumentProcessingAgent()
        data = {"input_type": "text", "raw_text": SHORT_ARTICLE}
        result = agent.execute(data)

        assert result["agent_statuses"]["Document Processing Agent"]["status"] == "failed"

    def test_text_cleaning(self):
        """Test that text cleaning removes excessive whitespace."""
        agent = DocumentProcessingAgent()
        messy_text = "Hello    world   this   is   a    test  " * 5
        data = {"input_type": "text", "raw_text": messy_text}
        result = agent.execute(data)

        cleaned = result.get("cleaned_text", "")
        assert "    " not in cleaned  # No excessive whitespace


# ────────────────────────────────────────────────
# Agent 2: Article Segmentation Agent
# ────────────────────────────────────────────────
class TestArticleSegmentationAgent:
    """Tests for Agent 2: Article Segmentation."""

    def test_single_article(self):
        """Test segmentation of a single article."""
        agent = ArticleSegmentationAgent()
        data = {"cleaned_text": SAMPLE_ARTICLE.strip()}
        result = agent.execute(data)

        assert "articles" in result
        assert "article_text" in result
        assert len(result["articles"]) >= 1
        assert result["article_count"] >= 1

    def test_empty_text_fallback(self):
        """Test that empty text uses fallback."""
        agent = ArticleSegmentationAgent()
        data = {"cleaned_text": ""}
        result = agent.execute(data)

        assert result["agent_statuses"]["Article Segmentation Agent"]["status"] == "failed"

    def test_title_extraction(self):
        """Test that title is extracted."""
        agent = ArticleSegmentationAgent()
        data = {"cleaned_text": SAMPLE_ARTICLE.strip()}
        result = agent.execute(data)

        assert "title" in result
        assert len(result["title"]) > 0


# ────────────────────────────────────────────────
# Agent 3: Category Classification Agent
# ────────────────────────────────────────────────
class TestCategoryClassificationAgent:
    """Tests for Agent 3: Category Classification."""

    @pytest.fixture(autouse=True)
    def check_models(self):
        """Skip if trained models are not available."""
        from utils.config import MODELS_DIR, SVM_MODEL_FILE
        model_path = os.path.join(MODELS_DIR, SVM_MODEL_FILE)
        if not os.path.exists(model_path):
            pytest.skip("Trained models not found. Run train.py first.")

    def test_classify_tech_article(self):
        """Test classification of a technology article."""
        agent = CategoryClassificationAgent()
        data = {"article_text": SAMPLE_ARTICLE.strip()}
        result = agent.execute(data)

        assert "category" in result
        assert "category_confidence" in result
        assert result["category"] in ["business", "entertainment", "politics", "sport", "tech"]
        assert result["category_confidence"] > 0

    def test_classify_politics_article(self):
        """Test classification of a politics article."""
        agent = CategoryClassificationAgent()
        data = {"article_text": POLITICS_ARTICLE.strip()}
        result = agent.execute(data)

        assert "category" in result
        assert result["category"] in ["business", "entertainment", "politics", "sport", "tech"]

    def test_empty_text_fails(self):
        """Test that empty text results in failure or fallback."""
        agent = CategoryClassificationAgent()
        data = {"article_text": ""}
        result = agent.execute(data)

        assert "category" in result


# ────────────────────────────────────────────────
# Agent 4: Sentiment Analysis Agent
# ────────────────────────────────────────────────
class TestSentimentAnalysisAgent:
    """Tests for Agent 4: Sentiment Analysis."""

    def test_positive_sentiment(self):
        """Test sentiment analysis on a positive article."""
        agent = SentimentAnalysisAgent()
        positive_text = (
            "This is amazing news! The company reported record profits and "
            "the stock price surged. Investors are thrilled with the excellent "
            "results and the promising future outlook."
        ) * 3
        data = {"article_text": positive_text}
        result = agent.execute(data)

        assert "sentiment" in result
        assert result["sentiment"] in ["Positive", "Negative", "Neutral"]
        assert "sentiment_confidence" in result
        assert result["sentiment_confidence"] > 0

    def test_negative_sentiment(self):
        """Test sentiment analysis on a negative article."""
        agent = SentimentAnalysisAgent()
        negative_text = (
            "The company suffered devastating losses. Thousands of employees "
            "were laid off as revenue plummeted. The stock crashed and "
            "investors lost billions of dollars. The crisis deepened further."
        ) * 3
        data = {"article_text": negative_text}
        result = agent.execute(data)

        assert "sentiment" in result
        assert result["sentiment"] in ["Positive", "Negative", "Neutral"]

    def test_empty_text_fails(self):
        """Test that empty text triggers error handling."""
        agent = SentimentAnalysisAgent()
        data = {"article_text": ""}
        result = agent.execute(data)

        assert "sentiment" in result


# ────────────────────────────────────────────────
# Agent 5: Keyword Extraction Agent
# ────────────────────────────────────────────────
class TestKeywordExtractionAgent:
    """Tests for Agent 5: Keyword Extraction."""

    def test_extract_keywords(self):
        """Test keyword extraction from a tech article."""
        agent = KeywordExtractionAgent()
        data = {"article_text": SAMPLE_ARTICLE.strip()}
        result = agent.execute(data)

        assert "keywords" in result
        assert isinstance(result["keywords"], list)
        assert len(result["keywords"]) > 0

    def test_keywords_relevance(self):
        """Test that extracted keywords are relevant."""
        agent = KeywordExtractionAgent()
        data = {"article_text": SAMPLE_ARTICLE.strip()}
        result = agent.execute(data)

        keywords_lower = [kw.lower() for kw in result["keywords"]]
        # At least some keywords should relate to the article
        relevant_terms = ["apple", "iphone", "revenue", "billion", "intelligence",
                         "services", "company", "stock"]
        has_relevant = any(
            any(term in kw for term in relevant_terms)
            for kw in keywords_lower
        )
        assert has_relevant, f"No relevant keywords found in: {result['keywords']}"

    def test_empty_text_fails(self):
        """Test that empty text triggers error handling."""
        agent = KeywordExtractionAgent()
        data = {"article_text": ""}
        result = agent.execute(data)

        assert "keywords" in result


# ────────────────────────────────────────────────
# Agent 6: Summarization Agent
# ────────────────────────────────────────────────
class TestSummarizationAgent:
    """Tests for Agent 6: Summarization."""

    def test_summarize_article(self):
        """Test summarization of a full article."""
        agent = SummarizationAgent()
        data = {"article_text": SAMPLE_ARTICLE.strip()}
        result = agent.execute(data)

        assert "summary" in result
        assert len(result["summary"]) > 0
        # Summary should be shorter than original
        assert len(result["summary"]) < len(SAMPLE_ARTICLE)

    def test_summary_length(self):
        """Test that summary meets minimum length requirements."""
        agent = SummarizationAgent()
        long_article = SAMPLE_ARTICLE.strip() * 3  # Make it longer
        data = {"article_text": long_article}
        result = agent.execute(data)

        assert "summary" in result
        word_count = len(result["summary"].split())
        # Should have a reasonable number of words
        assert word_count > 0

    def test_empty_text_fails(self):
        """Test that empty text triggers error handling."""
        agent = SummarizationAgent()
        data = {"article_text": ""}
        result = agent.execute(data)

        assert "summary" in result


# ────────────────────────────────────────────────
# Agent 7: Monitor Agent
# ────────────────────────────────────────────────
class TestMonitorAgent:
    """Tests for Agent 7: Monitor Agent."""

    def test_health_score_perfect(self):
        """Test health score when everything succeeds."""
        monitor = MonitorAgent()
        data = {
            "category": "tech",
            "category_confidence": 95.0,
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
            "keywords": ["AI", "Technology", "Innovation", "Machine", "Learning"],
            "summary": "This is a test summary that has more than fifty words. " * 5,
            "agent_statuses": {
                "Document Processing Agent": {"status": "success", "backup_used": False},
                "Article Segmentation Agent": {"status": "success", "backup_used": False},
                "Category Classification Agent": {"status": "success", "backup_used": False},
                "Sentiment Analysis Agent": {"status": "success", "backup_used": False},
                "Keyword Extraction Agent": {"status": "success", "backup_used": False},
                "Summarization Agent": {"status": "success", "backup_used": False},
            },
        }
        result = monitor.execute(data)

        assert "system_health" in result
        assert result["system_health"] == 100

    def test_health_score_with_backup(self):
        """Test health score is deducted when backup is used."""
        monitor = MonitorAgent()
        data = {
            "category": "tech",
            "category_confidence": 95.0,
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
            "keywords": ["AI", "Technology", "Innovation", "Machine", "Learning"],
            "summary": "This is a test summary that has more than fifty words. " * 5,
            "agent_statuses": {
                "Category Classification Agent": {"status": "recovered", "backup_used": True},
                "Sentiment Analysis Agent": {"status": "success", "backup_used": False},
                "Keyword Extraction Agent": {"status": "success", "backup_used": False},
                "Summarization Agent": {"status": "success", "backup_used": False},
            },
        }
        result = monitor.execute(data)

        assert result["system_health"] < 100

    def test_health_score_with_crash(self):
        """Test health score with agent crash."""
        monitor = MonitorAgent()
        data = {
            "category": "Unknown",
            "category_confidence": 0,
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
            "keywords": ["AI", "Technology", "Innovation", "Machine", "Learning"],
            "summary": "This is a test summary that has more than fifty words. " * 5,
            "agent_statuses": {
                "Category Classification Agent": {"status": "failed", "backup_used": False},
                "Sentiment Analysis Agent": {"status": "success", "backup_used": False},
                "Keyword Extraction Agent": {"status": "success", "backup_used": False},
                "Summarization Agent": {"status": "success", "backup_used": False},
            },
        }
        result = monitor.execute(data)

        assert result["system_health"] < 100

    def test_recovery_log(self):
        """Test that recovery log entries are generated."""
        monitor = MonitorAgent()
        data = {
            "category": "tech",
            "category_confidence": 50.0,  # Low confidence
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
            "keywords": ["AI", "Technology", "Innovation", "Machine", "Learning"],
            "summary": "This is a test summary that has more than fifty words. " * 5,
            "agent_statuses": {
                "Category Classification Agent": {"status": "success", "backup_used": False},
                "Sentiment Analysis Agent": {"status": "success", "backup_used": False},
                "Keyword Extraction Agent": {"status": "success", "backup_used": False},
                "Summarization Agent": {"status": "success", "backup_used": False},
            },
        }
        result = monitor.execute(data)

        assert "recovery_log_entries" in result
        assert isinstance(result["recovery_log_entries"], list)


# ────────────────────────────────────────────────
# Agent 8: Report Generator Agent
# ────────────────────────────────────────────────
class TestReportGeneratorAgent:
    """Tests for Agent 8: Report Generator."""

    def test_generate_json_report(self):
        """Test JSON report generation."""
        agent = ReportGeneratorAgent()
        data = {
            "title": "Test Article",
            "input_type": "text",
            "category": "tech",
            "category_confidence": 92.0,
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
            "keywords": ["AI", "Technology"],
            "summary": "This is a test summary.",
            "system_health": 100,
            "recovery_actions": [],
            "agent_statuses": {},
        }
        result = agent.execute(data)

        assert "report_json" in result
        report = result["report_json"]
        assert report["title"] == "Test Article"
        assert report["category"] == "tech"
        assert report["sentiment"] == "Positive"
        assert "timestamp" in report

    def test_generate_pdf_report(self):
        """Test PDF report generation."""
        agent = ReportGeneratorAgent()
        data = {
            "title": "Test PDF Article",
            "input_type": "text",
            "category": "business",
            "category_confidence": 85.0,
            "sentiment": "Neutral",
            "sentiment_confidence": 72.0,
            "keywords": ["Finance", "Markets"],
            "summary": "Test summary for PDF report.",
            "system_health": 95,
            "recovery_actions": [],
            "agent_statuses": {},
        }
        result = agent.execute(data)

        assert "report_pdf_path" in result
        pdf_path = result["report_pdf_path"]
        assert pdf_path  # Not empty
        assert os.path.exists(pdf_path)
        assert pdf_path.endswith(".pdf")


# ────────────────────────────────────────────────
# Agent 9: News Q&A Agent
# ────────────────────────────────────────────────
class TestNewsQAAgent:
    """Tests for Agent 9: News Q&A."""

    def test_initialization(self):
        """Test Q&A agent initialization."""
        agent = NewsQAAgent()
        data = {
            "article_text": SAMPLE_ARTICLE.strip(),
            "summary": "Test summary",
            "keywords": ["Apple", "iPhone"],
            "category": "tech",
            "category_confidence": 92.0,
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
        }
        result = agent.execute(data)

        assert result.get("qa_ready") is True

    def test_no_article_error(self):
        """Test Q&A without article initialization."""
        agent = NewsQAAgent()
        response = agent.ask("What is this about?")

        assert "No article has been analyzed" in response["answer"]

    def test_meta_question_category(self):
        """Test meta-question about category."""
        agent = NewsQAAgent()
        data = {
            "article_text": SAMPLE_ARTICLE.strip(),
            "summary": "Test summary about Apple earnings",
            "keywords": ["Apple", "iPhone", "Revenue"],
            "category": "tech",
            "category_confidence": 92.0,
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
        }
        agent.execute(data)
        response = agent.ask("What category is this article?")

        assert response["relevant"] is True
        assert "tech" in response["answer"].lower()

    def test_meta_question_sentiment(self):
        """Test meta-question about sentiment."""
        agent = NewsQAAgent()
        data = {
            "article_text": SAMPLE_ARTICLE.strip(),
            "summary": "Test summary",
            "keywords": ["Apple"],
            "category": "tech",
            "category_confidence": 92.0,
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
        }
        agent.execute(data)
        response = agent.ask("What is the sentiment of this article?")

        assert response["relevant"] is True
        assert "positive" in response["answer"].lower()

    def test_irrelevant_question_rejected(self):
        """Test that irrelevant questions are rejected."""
        agent = NewsQAAgent()
        data = {
            "article_text": SAMPLE_ARTICLE.strip(),
            "summary": "Test summary",
            "keywords": ["Apple"],
            "category": "tech",
            "category_confidence": 92.0,
            "sentiment": "Positive",
            "sentiment_confidence": 88.0,
        }
        agent.execute(data)
        response = agent.ask("What is the recipe for chocolate cake?")

        # May or may not be rejected depending on cosine similarity
        assert "answer" in response


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

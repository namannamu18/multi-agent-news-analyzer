"""
Pipeline Orchestrator for Multi-Agent News Analyzer.
Coordinates all 9 agents in the correct execution order.
Monitor Agent wraps analysis agents (3-6) inline.
"""

from agents.document_processing import DocumentProcessingAgent
from agents.article_segmentation import ArticleSegmentationAgent
from agents.category_classifier import CategoryClassificationAgent
from agents.sentiment_analyzer import SentimentAnalysisAgent
from agents.keyword_extractor import KeywordExtractionAgent
from agents.summarizer import SummarizationAgent
from agents.monitor import MonitorAgent
from agents.report_generator import ReportGeneratorAgent
from agents.qa_agent import NewsQAAgent
from models.model_manager import model_manager
from utils.logger import setup_logger

logger = setup_logger("Pipeline")


class NewsPipeline:
    """Orchestrate the full news analysis pipeline.
    
    Execution flow:
        1. Agent 1 → Document Processing
        2. Agent 2 → Article Segmentation
        3. Monitor wraps:
            Agent 3 → Category Classification
            Agent 4 → Sentiment Analysis
            Agent 5 → Keyword Extraction
            Agent 6 → Summarization
        4. Agent 7 → Monitor (compute health score)
        5. Agent 8 → Report Generation
        6. Agent 9 → Q&A Agent (initialized, ready for questions)
    """

    def __init__(self):
        # Initialize all agents
        self.doc_processor = DocumentProcessingAgent()
        self.segmenter = ArticleSegmentationAgent()
        self.category_classifier = CategoryClassificationAgent()
        self.sentiment_analyzer = SentimentAnalysisAgent()
        self.keyword_extractor = KeywordExtractionAgent()
        self.summarizer = SummarizationAgent()
        self.monitor = MonitorAgent()
        self.report_generator = ReportGeneratorAgent()
        self.qa_agent = NewsQAAgent()

        self._analysis_complete = False
        self._results = {}

    def analyze(self, input_data: dict) -> dict:
        """Run the full analysis pipeline.
        
        Args:
            input_data: Dict with either:
                - {'input_type': 'text', 'raw_text': '...'}
                - {'input_type': 'pdf', 'pdf_file': <file-like object>}
                
        Returns:
            Complete results dict with all agent outputs.
        """
        logger.info("=" * 60)
        logger.info("STARTING NEWS ANALYSIS PIPELINE")
        logger.info("=" * 60)

        data = dict(input_data)
        self.monitor.reset()

        # ── Stage 1: Document Processing ─────────
        logger.info("[Stage 1] Document Processing...")
        data = self.doc_processor.execute(data)

        if not data.get("cleaned_text"):
            logger.error("Document processing failed — aborting pipeline")
            self._results = data
            return data

        # ── Stage 2: Article Segmentation ────────
        logger.info("[Stage 2] Article Segmentation...")
        data = self.segmenter.execute(data)

        if not data.get("article_text"):
            logger.error("Article segmentation failed — aborting pipeline")
            self._results = data
            return data

        # ── Stage 3: Analysis (Monitored) ────────
        logger.info("[Stage 3] Analysis (monitored by Agent 7)...")

        # Agent 3: Category Classification
        logger.info("  → Running Category Classification...")
        data = self.monitor.wrap_agent_execution(self.category_classifier, data)

        # Agent 4: Sentiment Analysis
        logger.info("  → Running Sentiment Analysis...")
        data = self.monitor.wrap_agent_execution(self.sentiment_analyzer, data)

        # Agent 5: Keyword Extraction
        logger.info("  → Running Keyword Extraction...")
        data = self.monitor.wrap_agent_execution(self.keyword_extractor, data)

        # Agent 6: Summarization
        logger.info("  → Running Summarization...")
        data = self.monitor.wrap_agent_execution(self.summarizer, data)

        # ── Stage 4: Monitor Health Check ────────
        logger.info("[Stage 4] Computing System Health...")
        data = self.monitor.execute(data)

        # ── Stage 5: Report Generation ───────────
        logger.info("[Stage 5] Generating Report...")
        data = self.report_generator.execute(data)

        # ── Stage 6: Q&A Agent Initialization ────
        logger.info("[Stage 6] Initializing Q&A Agent...")
        # Unload analysis models to free memory for Q&A models
        model_manager.unload_analysis_models()
        data = self.qa_agent.execute(data)

        self._analysis_complete = True
        self._results = data

        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info(f"System Health: {data.get('system_health', 0)}%")
        logger.info("=" * 60)

        return data

    def segment_articles(self, input_data: dict) -> dict:
        """
        Run only document processing and article segmentation.
        Used for newspaper mode before article selection.
        """

        data = dict(input_data)

        data = self.doc_processor.execute(data)

        if not data.get("cleaned_text"):
            return data

        data = self.segmenter.execute(data)

        return {
            "articles": data.get("articles", []),
            "article_count": data.get("article_count", 0),
        }
    
    def ask_question(self, question: str, qa_history: list[dict] | None = None) -> dict:
        """Ask a question about the analyzed article.
        
        Args:
            question: The user's question.
            qa_history: Previous Q&A pairs for context.
            
        Returns:
            Dict with 'answer', 'confidence', 'relevant' keys.
        """
        if not self._analysis_complete:
            return {
                "answer": "Please analyze an article first before asking questions.",
                "confidence": 0,
                "relevant": False,
            }

        return self.qa_agent.ask(question, qa_history)

    @property
    def is_ready(self) -> bool:
        """Check if the pipeline has completed analysis."""
        return self._analysis_complete

    @property
    def results(self) -> dict:
        """Get the latest analysis results."""
        return self._results

    def reset(self):
        """Reset the pipeline for a new analysis."""
        self.__init__()

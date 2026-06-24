"""
Agent 8: Final Report Generator Agent
Compiles all analysis results into structured JSON and downloadable PDF report.
"""

from datetime import datetime
from agents.base_agent import BaseAgent
from utils.pdf_generator import generate_pdf_report


class ReportGeneratorAgent(BaseAgent):
    """Generate professional analysis reports in JSON and PDF format."""

    def __init__(self):
        super().__init__("Report Generator Agent")

    def execute(self, data: dict) -> dict:
        """Compile analysis results into report formats.
        
        Args:
            data: Pipeline data dict with all analysis results.
            
        Returns:
            data with 'report_json' and 'report_pdf_path' added.
        """
        self._start()

        try:
            # Build standardized JSON report
            report_json = self._build_report_json(data)
            data["report_json"] = report_json

            # Generate downloadable PDF report
            pdf_path = generate_pdf_report(report_json)
            data["report_pdf_path"] = pdf_path

            self._succeed(model_used="ReportCompiler")
            self.logger.info(f"Report generated: JSON + PDF ({pdf_path})")

        except Exception as e:
            self._fail(str(e))
            # Still try to build JSON even if PDF fails
            try:
                report_json = self._build_report_json(data)
                data["report_json"] = report_json
                data["report_pdf_path"] = ""
                self.logger.warning("PDF generation failed, JSON report available")
            except Exception as json_error:
                data["report_json"] = {"error": str(json_error)}
                data["report_pdf_path"] = ""

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()
        return data

    def _build_report_json(self, data: dict) -> dict:
        """Build the standardized JSON report schema.
        
        Schema matches the specification exactly:
        {
            "title": "...",
            "input_type": "PDF",
            "category": "Technology",
            "category_confidence": 92,
            "sentiment": "Positive",
            "sentiment_confidence": 88,
            "keywords": ["AI", "Healthcare", "Innovation"],
            "summary": "...",
            "system_health": 95,
            "recovery_actions": [],
            "agent_status": {},
            "timestamp": "2026-06-10T22:00:00"
        }
        """
        report = {
            "title": data.get("title", "Untitled Article"),
            "input_type": data.get("input_type", "text").upper(),
            "category": data.get("category", "Unknown"),
            "category_confidence": round(data.get("category_confidence", 0), 1),
            "low_confidence_category": data.get(
    "low_confidence_category",
    False
),
            "sentiment": data.get("sentiment", "Unknown"),
            "sentiment_confidence": round(data.get("sentiment_confidence", 0), 1),
            "keywords": data.get("keywords", []),
            "summary": data.get("summary", "No summary available."),
            "system_health": data.get("system_health", 0),
            "recovery_actions": data.get("recovery_actions", []),
            "agent_status": data.get("agent_statuses", {}),
            "timestamp": datetime.now().isoformat(),
        }

        return report

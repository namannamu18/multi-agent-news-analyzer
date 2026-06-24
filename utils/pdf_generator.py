"""
PDF Report Generator utility.
Generates professional downloadable PDF analysis reports using fpdf2.
"""
def sanitize_pdf_text(text):
    return str(text).encode("latin-1", errors="replace").decode("latin-1")
import os
from datetime import datetime
from fpdf import FPDF
from utils.config import REPORTS_DIR
from utils.logger import setup_logger

logger = setup_logger("PDFGenerator")


class NewsReportPDF(FPDF):
    """Custom PDF class for news analysis reports."""

    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(30, 60, 120)
        self.cell(0, 12, "Multi-Agent News Analyzer", new_x="LMARGIN", new_y="NEXT", align="C")
        self.set_font("Helvetica", "", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, "News Intelligence Report", new_x="LMARGIN", new_y="NEXT", align="C")
        self.line(10, self.get_y() + 2, 200, self.get_y() + 2)
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(30, 60, 120)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(30, 60, 120)
        self.line(10, self.get_y(), 80, self.get_y())
        self.ln(4)

    def key_value(self, key: str, value: str):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(60, 60, 60)
        self.cell(55, 7, f"{key}:", align="L")
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 7, str(value))
        self.ln(1)

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 6, text)
        self.ln(2)


def generate_pdf_report(report_data: dict) -> str:
    """Generate a PDF report from the analysis results.
    
    Args:
        report_data: Dictionary containing all analysis results.
        
    Returns:
        Path to the generated PDF file.
    """
    pdf = NewsReportPDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=20)

    # ── Overview ─────────────────────────
    pdf.section_title("Analysis Overview")
    pdf.key_value("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    pdf.key_value("Input Type", report_data.get("input_type", "N/A"))
    title = report_data.get("title", "Untitled Article")
    # Sanitize title for Latin-1
    safe_title = title.encode("latin-1", errors="replace").decode("latin-1")
    pdf.key_value("Article Title", safe_title)
    pdf.ln(4)

    # ── Category ─────────────────────────
    pdf.section_title("Category Classification")
    pdf.key_value("Category", report_data.get("category", "N/A"))
    pdf.key_value("Confidence", f"{report_data.get('category_confidence', 0):.1f}%")
    if report_data.get(
    "low_confidence_category",
    False):
        pdf.body_text(
            "WARNING: This article contains "
            "characteristics of multiple news "
            "categories. Classification confidence "
            "is low."
        )
    pdf.ln(4)

    # ── Sentiment ────────────────────────
    pdf.section_title("Sentiment Analysis")
    pdf.key_value("Sentiment", report_data.get("sentiment", "N/A"))
    pdf.key_value("Confidence", f"{report_data.get('sentiment_confidence', 0):.1f}%")
    pdf.ln(4)

    # ── Keywords ─────────────────────────
    pdf.section_title("Extracted Keywords")
    keywords = report_data.get("keywords", [])
    if keywords:
        keyword_str = ", ".join(keywords)
        safe_kw = keyword_str.encode("latin-1", errors="replace").decode("latin-1")
        pdf.body_text(safe_kw)
    else:
        pdf.body_text("No keywords extracted.")
    pdf.ln(4)

    # ── Summary ──────────────────────────
    pdf.section_title("Article Summary")
    summary = report_data.get("summary", "No summary available.")
    safe_summary = summary.encode("latin-1", errors="replace").decode("latin-1")
    pdf.body_text(safe_summary)
    pdf.ln(4)

    # ── System Health ────────────────────
    pdf.section_title("System Health")
    pdf.key_value("Health Score", f"{report_data.get('system_health', 0)}%")
    pdf.ln(4)

    # ── Agent Status ─────────────────────
    pdf.section_title("Agent Status")
    agent_status = report_data.get("agent_status", {})
    for agent_name, status_info in agent_status.items():
        if isinstance(status_info, dict):
            status_str = status_info.get("status", "unknown")
            model_str = status_info.get("model_used", "")
            backup_str = " (BACKUP)" if status_info.get("backup_used", False) else ""
            line = f"{status_str.upper()}{backup_str}"
            if model_str:
                line += f" - Model: {model_str}"
            pdf.key_value(
    sanitize_pdf_text(agent_name),
    sanitize_pdf_text(line)
)
        else:
            pdf.key_value(agent_name, str(status_info))
    pdf.ln(4)

    # ── Recovery Actions ─────────────────
    pdf.section_title("Recovery Actions")
    recovery_actions = report_data.get("recovery_actions", [])
    if recovery_actions:
        for action in recovery_actions:
            safe_action = str(action).encode("latin-1", errors="replace").decode("latin-1")
            pdf.body_text(f"* {safe_action}")
    else:
        pdf.body_text("No recovery actions were required.")

    # Save PDF
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"news_report_{timestamp}.pdf"
    filepath = os.path.join(REPORTS_DIR, filename)
    pdf.output(filepath)

    logger.info(f"PDF report generated: {filepath}")
    return filepath

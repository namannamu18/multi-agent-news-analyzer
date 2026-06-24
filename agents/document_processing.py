"""
Agent 1: Document Processing Agent
Handles text input cleaning and PDF text extraction.
Self-Healing: PyPDF2 → pdfplumber fallback for PDF extraction.
"""

import re
from agents.base_agent import BaseAgent


class DocumentProcessingAgent(BaseAgent):
    """Process incoming text or PDF documents into clean text."""

    def __init__(self):
        super().__init__("Document Processing Agent")

    def execute(self, data: dict) -> dict:
        """Process the input document.
        
        Args:
            data: Must contain either:
                - 'raw_text': str — pasted article text
                - 'pdf_file': file-like object or path — uploaded PDF
                - 'input_type': str — 'text' or 'pdf'
        
        Returns:
            data with 'cleaned_text' added.
        """
        self._start()
        input_type = data.get("input_type", "text")

        try:
            if input_type == "pdf":
                raw_text = self._extract_pdf(data)
            else:
                raw_text = data.get("raw_text", "")

            if not raw_text or len(raw_text.strip()) < 20:
                raise ValueError("Input text is too short or empty after processing.")

            cleaned = self._clean_text(raw_text)
            data["cleaned_text"] = cleaned
            data["input_type"] = input_type
            self._succeed(model_used="TextProcessor")
            self.logger.info(f"Processed document: {len(cleaned)} characters")

        except Exception as e:
            self._fail(str(e))
            data["cleaned_text"] = ""
            data["processing_error"] = str(e)

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()
        return data

    def _extract_pdf(self, data: dict) -> str:
        """Extract text from PDF, with fallback from PyPDF2 to pdfplumber."""
        pdf_source = data.get("pdf_file")
        if pdf_source is None:
            raise ValueError("No PDF file provided.")

        # Try PyPDF2 first
        text = self._extract_with_pypdf2(pdf_source)
        if text and len(text.strip()) > 50:
            self.logger.info("PDF extracted successfully with PyPDF2")
            return text

        # Fallback to pdfplumber
        self.logger.warning("PyPDF2 extraction insufficient, switching to pdfplumber")
        text = self._extract_with_pdfplumber(pdf_source)
        if text and len(text.strip()) > 50:
            self.logger.info("PDF extracted successfully with pdfplumber (backup)")
            return text

        raise ValueError("Failed to extract sufficient text from PDF with both parsers.")

    def _extract_with_pypdf2(self, pdf_source) -> str:
        """Extract text using PyPDF2."""
        try:
            import PyPDF2
            import io

            # Handle file-like object vs path
            if isinstance(pdf_source, str):
                f = open(pdf_source, "rb")
            elif hasattr(pdf_source, "read"):
                pdf_source.seek(0)
                f = pdf_source
            else:
                f = io.BytesIO(pdf_source)

            reader = PyPDF2.PdfReader(f)
            pages_text = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)

            if isinstance(pdf_source, str):
                f.close()

            return "\n".join(pages_text)
        except Exception as e:
            self.logger.warning(f"PyPDF2 extraction failed: {e}")
            return ""

    def _extract_with_pdfplumber(self, pdf_source) -> str:
        """Extract text using pdfplumber (backup parser)."""
        try:
            import pdfplumber
            import io

            if isinstance(pdf_source, str):
                pdf = pdfplumber.open(pdf_source)
            elif hasattr(pdf_source, "read"):
                pdf_source.seek(0)
                pdf = pdfplumber.open(pdf_source)
            else:
                pdf = pdfplumber.open(io.BytesIO(pdf_source))

            pages_text = []
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)
            pdf.close()

            return "\n".join(pages_text)
        except Exception as e:
            self.logger.warning(f"pdfplumber extraction failed: {e}")
            return ""

    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        # Remove excessive whitespace
        text = re.sub(r"\s+", " ", text)
        # Remove excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove special characters but keep basic punctuation
        text = re.sub(r"[^\w\s.,;:!?'\"-/()\[\]%$@#&*+]", "", text)
        # Remove leading/trailing whitespace
        text = text.strip()
        # Normalize unicode
        text = text.encode("ascii", errors="ignore").decode("ascii")
        return text

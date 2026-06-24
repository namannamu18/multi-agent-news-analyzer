"""
Agent 2: Article Segmentation Agent
Handles detection and separation of multiple articles from input text.
V1: Heuristic-based segmentation for clean single-column documents.
"""

import re
from agents.base_agent import BaseAgent
from agents.gemini_segmenter import GeminiSegmenter

class ArticleSegmentationAgent(BaseAgent):
    """Detect and separate individual articles from input text."""

    def __init__(self):
        super().__init__("Article Segmentation Agent")
        self.gemini_segmenter = GeminiSegmenter()

    def execute(self, data: dict) -> dict:
        """Segment the cleaned text into individual articles.
        
        Args:
            data: Must contain 'cleaned_text'.
            
        Returns:
            data with 'articles' list added. Each article is a dict with
            'title' and 'text' keys.
        """
        self._start()

        try:
            cleaned_text = data.get("cleaned_text", "")
            if not cleaned_text:
                raise ValueError("No cleaned text available for segmentation.")

            # articles = self._segment_articles(cleaned_text)

            # if not articles:
            #     # If segmentation finds nothing, treat entire text as one article
            #     articles = [self._make_article(cleaned_text)]
            segmenter_used = "HeuristicSegmenter"
            try:
                self.logger.info("Attempting Gemini article segmentation")

                articles = self.gemini_segmenter.segment_articles(
                    cleaned_text
                )

                if not isinstance(articles, list) or len(articles) == 0:
                    raise ValueError("Gemini returned no articles")

                segmenter_used = "Gemini"

                self.logger.info(
                    f"Gemini detected {len(articles)} article(s)"
                )

            except Exception as gemini_error:

                self.logger.warning(
                    f"Gemini segmentation failed: {gemini_error}"
                )

                self.logger.info(
                    "Switching to heuristic segmenter"
                )

                articles = self._segment_articles(cleaned_text)

                if not articles:
                    articles = [self._make_article(cleaned_text)]

            data["articles"] = articles
            data["article_count"] = len(articles)

            # For pipeline, default to first article for analysis
            if "selected_article_index" not in data:
                data["selected_article_index"] = 0

            selected = data["selected_article_index"]
            data["article_text"] = articles[selected]["text"]
            data["title"] = articles[selected]["title"]

            self._succeed(model_used=segmenter_used)
            self.logger.info(f"Segmented into {len(articles)} article(s)")

        except Exception as e:
            self._fail(str(e))
            # Fallback: use entire text as one article
            cleaned_text = data.get("cleaned_text", "")
            data["articles"] = [self._make_article(cleaned_text)]
            data["article_count"] = 1
            data["selected_article_index"] = 0
            data["article_text"] = cleaned_text
            data["title"] = self._extract_title(cleaned_text)

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()
        return data

    def _segment_articles(self, text: str) -> list[dict]:
        """Segment text into articles using heuristic patterns.
        
        Heuristics used:
        1. Headlines in ALL CAPS (3+ words)
        2. Dateline patterns (CITY, Date —)
        3. Double newline + title case pattern
        4. Common article separator patterns
        """
        # Pattern: Lines that look like headlines (ALL CAPS, 3+ words, standalone)
        headline_pattern = re.compile(
            r"^([A-Z][A-Z\s,':;!?-]{15,})$", re.MULTILINE
        )

        # Pattern: Dateline (e.g., "NEW YORK, Jan 15 -" or "LONDON (Reuters) -")
        dateline_pattern = re.compile(
            r"^[A-Z]{2,}[\s,]+(?:\([^)]+\)\s*)?(?:[-–—]|,\s*\w+\s*\d+)", re.MULTILINE
        )

        # Find potential article boundaries
        boundaries = []

        for match in headline_pattern.finditer(text):
            boundaries.append(match.start())

        for match in dateline_pattern.finditer(text):
            boundaries.append(match.start())

        # Remove duplicates and sort
        boundaries = sorted(set(boundaries))

        # If no boundaries found or too few characters between them, return single article
        if len(boundaries) <= 1:
            return [self._make_article(text)]

        # Filter out boundaries that are too close together (< 200 chars apart)
        filtered = [boundaries[0]]
        for b in boundaries[1:]:
            if b - filtered[-1] >= 200:
                filtered.append(b)
        boundaries = filtered

        if len(boundaries) <= 1:
            return [self._make_article(text)]

        # Split text at boundaries
        articles = []
        for i, start in enumerate(boundaries):
            end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            segment = text[start:end].strip()
            if len(segment) >= 100:  # Minimum viable article length
                articles.append(self._make_article(segment))

        # Add any text before the first boundary if substantial
        if boundaries[0] > 200:
            prefix = text[: boundaries[0]].strip()
            if len(prefix) >= 100:
                articles.insert(0, self._make_article(prefix))

        return articles if articles else [self._make_article(text)]

    def _make_article(self, text: str) -> dict:
        """Create an article dict with extracted title and text."""
        return {
            "title": self._extract_title(text),
            "text": text,
        }

    def _extract_title(self, text: str) -> str:
        """Extract a title from the beginning of the text."""
        lines = text.strip().split("\n")
        for line in lines[:5]:
            line = line.strip()
            if 10 <= len(line) <= 200:
                # Clean the title
                title = re.sub(r"\s+", " ", line)
                return title[:150]

        # Fallback: first 80 characters
        return text[:80].strip() + "..." if len(text) > 80 else text.strip()

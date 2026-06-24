"""
Agent 5: Keyword Extraction Agent
Extracts important keywords from articles.
Primary: TF-IDF based extraction | Backup: KeyBERT
"""

import re
import math
from collections import Counter
from agents.base_agent import BaseAgent
from models.model_manager import model_manager
from utils.config import KEYWORD_MIN_COUNT, TFIDF_TOP_KEYWORDS, KEYBERT_TOP_KEYWORDS


class KeywordExtractionAgent(BaseAgent):
    """Extract keywords from article text."""

    # Common English stop words for TF-IDF keyword extraction
    STOP_WORDS = frozenset({
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "shall", "can", "need", "must",
        "it", "its", "this", "that", "these", "those", "i", "you", "he", "she",
        "we", "they", "me", "him", "her", "us", "them", "my", "your", "his",
        "our", "their", "what", "which", "who", "whom", "when", "where", "why",
        "how", "all", "each", "every", "both", "few", "more", "most", "other",
        "some", "such", "no", "not", "only", "same", "so", "than", "too",
        "very", "just", "because", "as", "until", "while", "about", "between",
        "through", "during", "before", "after", "above", "below", "up", "down",
        "out", "off", "over", "under", "again", "further", "then", "once",
        "here", "there", "also", "said", "says", "new", "one", "two", "like",
        "get", "make", "go", "see", "know", "take", "come", "think", "look",
        "want", "give", "use", "find", "tell", "ask", "work", "seem", "feel",
        "try", "leave", "call", "well", "still", "even", "back", "way", "much",
        "many", "however", "mr", "mrs", "ms", "say", "year", "years", "people",
    })

    def __init__(self):
        super().__init__("Keyword Extraction Agent")

    def execute(self, data: dict) -> dict:
        """Extract keywords from the article text.
        
        Args:
            data: Must contain 'article_text'.
            
        Returns:
            data with 'keywords', 'keyword_model_used' added.
        """
        self._start()

        try:
            article_text = data.get("article_text", "")
            if not article_text:
                raise ValueError("No article text available for keyword extraction.")

            # Primary: TF-IDF based extraction
            keywords = self._extract_tfidf(article_text)

            if len(keywords) >= KEYWORD_MIN_COUNT:
                data["keywords"] = keywords
                data["keyword_model_used"] = "TF-IDF"
                self._succeed(model_used="TF-IDF")
                self.logger.info(f"Extracted {len(keywords)} keywords with TF-IDF")
            else:
                # Backup: KeyBERT
                self.logger.warning(
                    f"TF-IDF extracted only {len(keywords)} keywords "
                    f"(minimum: {KEYWORD_MIN_COUNT}), switching to KeyBERT"
                )
                kb_keywords = self._extract_keybert(article_text)

                if len(kb_keywords) >= len(keywords):
                    data["keywords"] = kb_keywords
                    data["keyword_model_used"] = "KeyBERT"
                    self._recover(model_used="KeyBERT")
                    self.logger.info(f"Extracted {len(kb_keywords)} keywords with KeyBERT")
                else:
                    # TF-IDF still better, keep it
                    data["keywords"] = keywords
                    data["keyword_model_used"] = "TF-IDF"
                    self._succeed(model_used="TF-IDF")

        except Exception as e:
            # Try KeyBERT as backup on complete failure
            try:
                self.logger.error(f"TF-IDF extraction failed: {e}, trying KeyBERT")
                article_text = data.get("article_text", "")
                kb_keywords = self._extract_keybert(article_text)
                data["keywords"] = kb_keywords
                data["keyword_model_used"] = "KeyBERT"
                self._recover(model_used="KeyBERT")
            except Exception as backup_error:
                self._fail(f"Both TF-IDF and KeyBERT failed: {e} | {backup_error}")
                data["keywords"] = []
                data["keyword_model_used"] = "None"

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()
        return data

    def _extract_tfidf(self, text: str) -> list[str]:
        """Extract keywords using TF-IDF scoring on the article text.
        
        Computes TF-IDF scores for each word in the article
        using term frequency and inverse document frequency approximations.
        """
        # Tokenize and clean
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        
        # Remove stop words
        filtered_words = [w for w in words if w not in self.STOP_WORDS]

        if not filtered_words:
            return []

        # Compute term frequency
        word_counts = Counter(filtered_words)
        total_words = len(filtered_words)

        # TF-IDF approximation: TF * log(1 + 1/DF_proxy)
        # Use word length and rarity as IDF proxy
        scores = {}
        for word, count in word_counts.items():
            tf = count / total_words
            # IDF proxy: longer words and less common words get higher scores
            idf_proxy = math.log(1 + total_words / (count + 1))
            # Bonus for capitalized words in original text (proper nouns)
            capital_bonus = 1.0
            if any(w[0].isupper() for w in re.findall(r"\b" + re.escape(word) + r"\b", text, re.IGNORECASE) 
                   if w[0].isupper()):
                capital_bonus = 1.3
            scores[word] = tf * idf_proxy * capital_bonus

        # Sort by score and take top N
        sorted_keywords = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        keywords = [word.title() for word, _ in sorted_keywords[:TFIDF_TOP_KEYWORDS]]

        return keywords

    def _extract_keybert(self, text: str) -> list[str]:
        """Extract keywords using KeyBERT (backup model)."""
        kw_model = model_manager.get_keybert_model()

        # Extract keywords with KeyBERT
        keywords_with_scores = kw_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=KEYBERT_TOP_KEYWORDS,
            use_mmr=True,
            diversity=0.5,
        )

        keywords = [kw for kw, _ in keywords_with_scores]
        return keywords

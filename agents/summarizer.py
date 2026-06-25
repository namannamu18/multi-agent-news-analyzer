"""
Agent 6: Summarization Agent
Generates concise article summaries.
Primary: BART (facebook/bart-large-cnn)
Backup: TextRank via sumy
"""

from agents.base_agent import BaseAgent
from models.model_manager import model_manager
from utils.config import (
    SUMMARY_MIN_WORDS,
    SUMMARY_MIN_RATIO,
    SUMMARY_MAX_RATIO,
    TEXTRANK_SENTENCE_COUNT,
)


class SummarizationAgent(BaseAgent):
    """Generate concise article summaries."""

    def __init__(self):
        super().__init__("Summarization Agent")

    def execute(self, data: dict) -> dict:
        self._start()

        try:
            article_text = data.get("article_text", "")
            if not article_text:
                raise ValueError("No article text available for summarization.")

            article_word_count = len(article_text.split())

            target_min = max(
                min(SUMMARY_MIN_WORDS, article_word_count // 2),
                int(article_word_count * SUMMARY_MIN_RATIO)
            )

            target_max = max(
                target_min + 20,
                int(article_word_count * SUMMARY_MAX_RATIO)
            )

            # Primary: BART
            summary = self._summarize_bart(
                article_text,
                target_min,
                target_max
            )

            summary_word_count = len(summary.split())

            minimum_words = min(
                max(15, target_min),
                article_word_count // 3
            )

            valid_summary = bool(summary.strip())
            if summary.strip():

                data["summary"] = summary
                data["summary_model_used"] = "BART"

                self._succeed(model_used="BART")

            else:

                self.logger.warning(
                    f"Poor BART summary detected "
                    f"({summary_word_count}/{article_word_count} words). "
                    f"Switching to TextRank."
                )

                textrank_summary = self._summarize_textrank(
                    article_text,
                    target_min,
                    target_max
                )

                textrank_word_count = len(textrank_summary.split())

                if  textrank_summary.strip():

                    data["summary"] = textrank_summary
                    data["summary_model_used"] = "TextRank"

                    self._recover(model_used="TextRank")

                    self.logger.info(
                        f"TextRank summary accepted: "
                        f"{textrank_word_count} words"
                    )

                else:

                    data["summary"] = summary
                    data["summary_model_used"] = "BART"

                    self._succeed(model_used="BART")

        except Exception as e:

            try:

                self.logger.error(
                    f"BART failed: {e}. "
                    f"Attempting TextRank recovery."
                )

                article_text = data.get("article_text", "")
                article_word_count = len(article_text.split())

                target_min = max(
                    min(SUMMARY_MIN_WORDS, article_word_count // 2),
                    int(article_word_count * SUMMARY_MIN_RATIO)
                )

                target_max = max(
                    target_min + 20,
                    int(article_word_count * SUMMARY_MAX_RATIO)
                )

                textrank_summary = self._summarize_textrank(
                    article_text,
                    target_min,
                    target_max
                )

                data["summary"] = textrank_summary
                data["summary_model_used"] = "TextRank"

                self._recover(model_used="TextRank")

            except Exception as backup_error:

                self._fail(
                    f"Both BART and TextRank failed: "
                    f"{e} | {backup_error}"
                )

                data["summary"] = "Summary generation failed."
                data["summary_model_used"] = "None"

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()

        return data

    def _summarize_textrank(
        self,
        text: str,
        target_min: int,
        target_max: int
    ) -> str:

        from sumy.parsers.plaintext import PlaintextParser
        from sumy.nlp.tokenizers import Tokenizer
        from sumy.summarizers.text_rank import TextRankSummarizer
        from sumy.nlp.stemmers import Stemmer
        from sumy.utils import get_stop_words

        parser = PlaintextParser.from_string(
            text,
            Tokenizer("english")
        )

        stemmer = Stemmer("english")

        summarizer = TextRankSummarizer(stemmer)
        summarizer.stop_words = get_stop_words("english")

        sentence_count = 3
        max_attempts = 4

        best_summary = ""

        for _ in range(max_attempts):

            sentences = summarizer(
                parser.document,
                sentence_count
            )

            summary = " ".join(
                str(sentence)
                for sentence in sentences
            )

            word_count = len(summary.split())

            if (
                target_min <= word_count <= target_max
            ):
                return summary

            if word_count < len(text.split()):
                best_summary = summary

            sentence_count += 1

        if not best_summary:
            raise ValueError(
                "TextRank unable to generate "
                "a valid summary."
            )

        if len(best_summary.split()) > len(text.split()) * 0.75:
            raise ValueError(
                "TextRank summary too similar "
                "to original article."
            )

        return best_summary

    def _summarize_bart(
        self,
        text: str,
        target_min: int,
        target_max: int
    ) -> str:

        pipe = model_manager.get_bart_summarizer()

        max_chars = 4000

        input_text = (
            text[:max_chars]
            if len(text) > max_chars
            else text
        )

        min_length = max(30, target_min)

        max_length = min(
            250,
            max(target_max, min_length + 20)
        )
        print(f"Article words: {len(input_text.split())}")
        print(f"min_length={min_length}, max_length={max_length}")
        result = pipe(
            input_text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
        )

        # return result[0]["summary_text"]
        summary = result[0]["summary_text"].strip()
        print(f"BART summary words: {len(summary.split())}")
        print(summary)

        # Remove incomplete ending if present
        if not summary.endswith((".", "!", "?")):
            last_period = max(
                summary.rfind("."),
                summary.rfind("!"),
                summary.rfind("?")
            )

            if last_period > 0:
                summary = summary[:last_period + 1]

        return summary
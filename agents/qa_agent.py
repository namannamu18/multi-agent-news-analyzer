"""
Agent 9: News Q&A Agent
Provides conversational question-answering based on the analyzed article.
Uses relevance detection + extractive QA with hallucination prevention.
"""

import re
import numpy as np
from agents.base_agent import BaseAgent
from models.model_manager import model_manager
from agents.gemini_qa_agent import GeminiQAAgent
from utils.config import RELEVANCE_THRESHOLD, QA_CONFIDENCE_MIN, QA_CONTEXT_HISTORY_SIZE


class NewsQAAgent(BaseAgent):
    """Interactive Q&A agent for article-based question answering."""

    IRRELEVANT_RESPONSE = (
        "This question is not related to the uploaded news article. "
        "Please ask questions relevant to the analyzed news content."
    )
    NOT_FOUND_RESPONSE = (
        "I could not find this information in the uploaded news article."
    )

    def __init__(self):
        
        super().__init__("News Q&A Agent")

        self._article_embedding = None
        self._article_text = ""
        self._analysis_context = {}

        # Gemini backup agent
        self.gemini_agent = GeminiQAAgent()

    def execute(self, data: dict) -> dict:
        """Initialize the Q&A agent with article context.
        
        Args:
            data: Pipeline data dict with article text and analysis results.
            
        Returns:
            data with 'qa_ready' flag set.
        """
        self._start()

        try:
            self._article_text = data.get("article_text", "")
            if not self._article_text:
                raise ValueError("No article text available for Q&A.")

            # Store analysis context for meta-questions
            self._analysis_context = {
                "article_text": self._article_text,
                "summary": data.get("summary", ""),
                "keywords": data.get("keywords", []),
                "category": data.get("category", ""),
                "category_confidence": data.get("category_confidence", 0),
                "sentiment": data.get("sentiment", ""),
                "sentiment_confidence": data.get("sentiment_confidence", 0),
            }

            # Pre-compute article embedding for relevance checking
            self._article_embedding = self._embed_text(self._article_text)

            data["qa_ready"] = True
            self._succeed(model_used="QAPipeline")
            self.logger.info("Q&A Agent initialized and ready")

        except Exception as e:
            self._fail(str(e))
            data["qa_ready"] = False

        data["agent_statuses"] = data.get("agent_statuses", {})
        data["agent_statuses"][self.name] = self.get_status()
        return data

    def ask(self, question: str, qa_history: list[dict] | None = None) -> dict:
        """Process a user question and return an answer.
        
        Args:
            question: The user's question.
            qa_history: List of previous Q&A pairs for context.
            
        Returns:
            Dict with 'answer', 'confidence', 'relevant' keys.
        """
        if not self._article_text:
            return {
                "answer": "No article has been analyzed yet. Please analyze an article first.",
                "confidence": 0,
                "relevant": False,
            }

        try:
            # Check if it's a meta-question about the analysis
            meta_answer = self._handle_meta_question(question)
            if meta_answer:
                return {
                    "answer": meta_answer,
                    "confidence": 100,
                    "relevant": True,
                }

            # Step 1: Check relevance using embeddings
            relevant, similarity = self._check_relevance(question)

            if not relevant:
                self.logger.info(
                    f"Question rejected (similarity: {similarity:.3f}): {question[:50]}..."
                )
                return {
                    "answer": self.IRRELEVANT_RESPONSE,
                    "confidence": 0,
                    "relevant": False,
                }

            # Step 2: Build context with conversation history
            context = self._build_context(question, qa_history)

            # Step 3: Run extractive QA
            answer, confidence = self._extractive_qa(question, context)

            # Step 4: Check confidence threshold
            if confidence < QA_CONFIDENCE_MIN:
                self.logger.info(f"Low QA confidence ({confidence:.2%}), switching to Gemini backup")

                try:
                    gemini_answer = self.gemini_agent.answer_question(
                        self._article_text,
                        question
                    )

                    return {
                        "answer": gemini_answer,
                        "confidence": 95.0,
                        "relevant": True,
                    }

                except Exception as gemini_error:
                    self.logger.error(f"Gemini backup failed: {gemini_error}")

                    return {
                        "answer": self.NOT_FOUND_RESPONSE,
                        "confidence": confidence * 100,
                        "relevant": True,
                    }

            self.logger.info(
                f"Q&A answer (confidence: {confidence:.2%}): {answer[:50]}..."
            )
            return {
                "answer": answer,
                "confidence": round(confidence * 100, 1),
                "relevant": True,
            }

        except Exception as e:
            self.logger.error(f"QA pipeline failed: {e}, trying keyword backup")
            # Emergency backup: keyword-based retrieval
            try:
                answer = self._keyword_backup(question)
                return {
                    "answer": answer,
                    "confidence": 30,
                    "relevant": True,
                }
            except Exception as backup_error:
                self.logger.error(f"Keyword backup also failed: {backup_error}")
                return {
                    "answer": "An error occurred while processing your question. Please try again.",
                    "confidence": 0,
                    "relevant": False,
                }

    def _embed_text(self, text: str) -> np.ndarray:
        """Embed text using Sentence Transformer (all-MiniLM-L6-v2)."""
        model = model_manager.get_sentence_transformer()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding

    def _check_relevance(self, question: str) -> tuple[bool, float]:
        """
        Improved relevance checking.

        Instead of comparing the question against the entire article,
        compare it against the most relevant article sentence.
        """

        import re
        import numpy as np

        model = model_manager.get_sentence_transformer()

        question_embedding = model.encode(
            question,
            convert_to_numpy=True
        )

        sentences = re.split(r"[.!?]+", self._article_text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        if not sentences:
            return False, 0.0

        sentence_embeddings = model.encode(
            sentences,
            convert_to_numpy=True
        )

        similarities = []

        for emb in sentence_embeddings:
            similarity = np.dot(question_embedding, emb) / (
                np.linalg.norm(question_embedding)
                * np.linalg.norm(emb)
            )

            similarities.append(float(similarity))

        best_similarity = max(similarities)

        return best_similarity >= RELEVANCE_THRESHOLD, best_similarity

    def _build_context(self, question: str, qa_history: list[dict] | None) -> str:
        """Build context for QA, prepending recent conversation history."""
        context = self._article_text

        # Prepend last N Q&A pairs for coreference resolution
        if qa_history:
            recent = qa_history[-QA_CONTEXT_HISTORY_SIZE:]
            history_text = ""
            for qa_pair in recent:
                q = qa_pair.get("question", "")
                a = qa_pair.get("answer", "")
                if q and a:
                    history_text += f"Previous Q: {q}\nPrevious A: {a}\n"

            if history_text:
                context = history_text + "\n" + context

        return context

    def _extractive_qa(self, question: str, context: str) -> tuple[str, float]:
        """Run extractive QA using roberta-base-squad2."""
        qa_pipe = model_manager.get_qa_pipeline()

        # Truncate context for model limits (512 tokens ≈ 2000 chars)
        max_context_chars = 3000
        if len(context) > max_context_chars:
            context = context[:max_context_chars]

        result = qa_pipe(question=question, context=context)
        answer = result["answer"]
        confidence = result["score"]

        return answer, confidence

    def _handle_meta_question(self, question: str) -> str | None:
        """Handle meta-questions about the analysis results.
        
        Questions like "Why was this classified as Technology?" or
        "What is the sentiment?" are answered from analysis context.
        """
        q_lower = question.lower().strip()

        # Article overview questions
        if any(
            phrase in q_lower
            for phrase in [
                "what is this article about",
                "what is the article about",
                "what's this article about",
                "what does this article discuss",
            ]
        ):
            summary = self._analysis_context.get("summary", "")
            if summary and summary != "No summary available.":
                return f"This article is about: {summary}"

        # Category questions
        if any(
            phrase in q_lower
            for phrase in [
                "why was this classified",
                "what category",
                "what is the category",
                "which category",
                "why is this categorized",
                "why classified",
            ]
        ):
            cat = self._analysis_context.get("category", "Unknown")
            conf = self._analysis_context.get("category_confidence", 0)
            keywords = self._analysis_context.get("keywords", [])
            kw_str = ", ".join(keywords[:5]) if keywords else "N/A"
            return (
                f"This article was classified as '{cat}' with {conf:.1f}% confidence. "
                f"Key topics that influenced this classification include: {kw_str}."
            )

        # Sentiment questions
        if any(
            phrase in q_lower
            for phrase in [
                "why was this classified as positive",
                "why was this classified as negative",
                "why was this classified as neutral",
                "what is the sentiment",
                "what sentiment",
                "why positive",
                "why negative",
                "why neutral",
            ]
        ):
            sent = self._analysis_context.get("sentiment", "Unknown")
            conf = self._analysis_context.get("sentiment_confidence", 0)
            return (
                f"The sentiment of this article was analyzed as '{sent}' "
                f"with {conf:.1f}% confidence. This was determined by analyzing "
                f"the overall tone and language patterns in the article text."
            )

        # Summary questions
        if any(
            phrase in q_lower
            for phrase in [
                "give me a short explanation",
                "summarize",
                "give me a summary",
                "key takeaway",
                "main point",
                "what's the key takeaway",
            ]
        ):
            summary = self._analysis_context.get("summary", "")
            if summary and summary != "No summary available.":
                return summary

        # Keyword questions
        if any(
            phrase in q_lower
            for phrase in [
                "what are the keywords",
                "what keywords",
                "key topics",
                "main topics",
                "important terms",
            ]
        ):
            keywords = self._analysis_context.get("keywords", [])
            if keywords:
                return f"The key topics and keywords extracted from this article are: {', '.join(keywords)}."

        return None

    def _keyword_backup(self, question: str) -> str:
        """Emergency backup: Simple keyword-based text retrieval.
        
        Finds the most relevant sentence based on keyword overlap with the question.
        """
        question_words = set(
            re.findall(r"\b[a-zA-Z]{3,}\b", question.lower())
        )

        # Split article into sentences
        sentences = re.split(r"[.!?]+", self._article_text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        if not sentences:
            return self.NOT_FOUND_RESPONSE

        # Score sentences by keyword overlap
        scored = []
        for sentence in sentences:
            sentence_words = set(
                re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower())
            )
            overlap = len(question_words & sentence_words)
            if overlap > 0:
                scored.append((overlap, sentence))

        if not scored:
            return self.NOT_FOUND_RESPONSE

        scored.sort(key=lambda x: x[0], reverse=True)
        # Return top 2 most relevant sentences
        top_sentences = [s for _, s in scored[:2]]
        return ". ".join(top_sentences) + "."

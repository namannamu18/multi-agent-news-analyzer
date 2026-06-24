import os
from dotenv import load_dotenv
from google import genai

load_dotenv()


class GeminiQAAgent:
    """
    Backup QA Agent using Gemini.
    Used when RoBERTa confidence is too low
    or answer cannot be found.
    """

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found.")

        self.client = genai.Client(api_key=api_key)

    def answer_question(self, article_text: str, question: str) -> str:
        prompt = f"""
You are a news article question-answering assistant.

IMPORTANT RULES:
1. Answer ONLY using information from the article.
2. Do NOT use external knowledge.
3. If the answer is not found in the article, reply exactly:

I could not find this information in the uploaded news article.

ARTICLE:
{article_text}

QUESTION:
{question}
"""

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text.strip()
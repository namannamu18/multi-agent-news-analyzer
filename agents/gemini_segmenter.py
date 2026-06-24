import os
import json
from dotenv import load_dotenv
from google import genai

load_dotenv()


class GeminiSegmenter:
    """
    Uses Gemini to identify and separate multiple
    news articles from a newspaper or PDF.
    """

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found.")

        self.client = genai.Client(api_key=api_key)

    def segment_articles(self, text: str) -> list:
        """
        Returns:
        [
            {
                "title": "...",
                "text": "..."
            }
        ]
        """

        prompt = f"""
You are a newspaper article segmentation system.

Your task:

1. Detect all distinct news articles in the text.
2. Generate a short meaningful title for each article.
3. Return ONLY valid JSON.
4. Do not explain anything.
5. Do not use markdown.
6. Output format:

[
  {{
    "title": "Article Title",
    "text": "Full article text"
  }}
]

If only one article exists,
return a JSON array with one item.

TEXT:

{text[:30000]}
"""

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        result = response.text.strip()

        if result.startswith("```json"):
            result = result.replace("```json", "")
            result = result.replace("```", "")
            result = result.strip()

        return json.loads(result)
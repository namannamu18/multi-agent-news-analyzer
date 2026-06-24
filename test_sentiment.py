# from transformers import pipeline

# pipe = pipeline(
#     "sentiment-analysis",
#     model="cardiffnlp/twitter-roberta-base-sentiment-latest"
# )

# text = """
# Google announced a new artificial intelligence platform designed to improve software development productivity.
# The platform uses advanced machine learning models to assist programmers.
# Industry experts believe the innovation could significantly reduce software development time.
# Following the announcement, Google's stock price rose by 3%, reflecting investor confidence.
# """

# print(pipe(text))


# from agents.gemini_qa_agent import GeminiQAAgent

# agent = GeminiQAAgent()

# article = """
# Microsoft announced a new AI platform for software developers.
# The platform supports Python, Java, C++, and JavaScript.
# The company plans to roll out the platform globally over the next six months.
# """

# answer = agent.answer_question(
#     article,
#     "Which programming languages are supported?"
# )

# print(answer)




from agents.gemini_segmenter import GeminiSegmenter

segmenter = GeminiSegmenter()

text = """
Microsoft today announced a new artificial intelligence platform for software developers.

The company plans to roll out the platform globally.

India defeated Australia by 5 wickets in the final T20 match.

Captain Rohit Sharma scored a brilliant century.
"""

articles = segmenter.segment_articles(text)

print(articles)
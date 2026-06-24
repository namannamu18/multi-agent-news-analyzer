# Multi-Agent News Analyzer

A production-style Multi-Agent News Intelligence System that processes news articles from text input and PDF documents. The system uses **9 specialized AI agents** that collaboratively analyze news content, generate professional intelligence reports, and support interactive conversational Q&A.

## Features

- **Category Classification** — SVM + Naive Bayes with self-healing backup
- **Sentiment Analysis** — DistilBERT with VADER emergency fallback
- **Keyword Extraction** — TF-IDF with KeyBERT backup
- **Summarization** — TextRank with BART backup
- **System Health Monitoring** — Real-time agent health scoring
- **Self-Healing** — Automatic fallback to backup models on failure
- **PDF Reports** — Downloadable professional analysis reports
- **Interactive Q&A** — Ask questions about analyzed articles
- **Hallucination Prevention** — Extractive QA only (never fabricates)

## Architecture

```
User Input (Text or PDF)
       ↓
  Agent 1: Document Processing (PyPDF2 → pdfplumber fallback)
       ↓
  Agent 2: Article Segmentation (heuristic-based)
       ↓
  Agent 7: Monitor (wraps Agents 3-6 inline)
       ├── Agent 3: Category Classification (SVM → Naive Bayes)
       ├── Agent 4: Sentiment Analysis (DistilBERT → VADER)
       ├── Agent 5: Keyword Extraction (TF-IDF → KeyBERT)
       └── Agent 6: Summarization (TextRank → BART)
       ↓
  Agent 8: Report Generator (JSON + PDF)
       ↓
  Agent 9: News Q&A (Sentence Transformers + RoBERTa)
       ↓
  User Conversation
```

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| Backend | Python 3.11+ |
| NLP | NLTK, Transformers, KeyBERT, Sumy, Sentence-Transformers |
| ML | Scikit-Learn (SVM, Naive Bayes, TF-IDF) |
| PDF Processing | PyPDF2, pdfplumber |
| PDF Reports | fpdf2 |
| Visualization | Plotly |

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download NLTK Data

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('vader_lexicon')
```

### 3. Train Models

```bash
python train.py
```

This trains the TF-IDF + SVM and TF-IDF + Naive Bayes classifiers on the BBC News dataset. Models are saved to `models/trained/`.

### 4. Run the Application

```bash
streamlit run app.py
```

## Project Structure

```
newsproject/
├── agents/
│   ├── base_agent.py              # Abstract Agent base class
│   ├── document_processing.py     # Agent 1: PDF/text processing
│   ├── article_segmentation.py    # Agent 2: Article splitting
│   ├── category_classifier.py     # Agent 3: SVM/NB classification
│   ├── sentiment_analyzer.py      # Agent 4: DistilBERT/VADER
│   ├── keyword_extractor.py       # Agent 5: TF-IDF/KeyBERT
│   ├── summarizer.py              # Agent 6: TextRank/BART
│   ├── monitor.py                 # Agent 7: Health monitoring
│   ├── report_generator.py        # Agent 8: JSON + PDF reports
│   └── qa_agent.py                # Agent 9: Interactive Q&A
├── models/
│   ├── trained/                   # Saved models (.joblib)
│   └── model_manager.py           # Lazy loading/unloading
├── datasets/
│   └── BBC/bbc/                   # BBC News training dataset
├── utils/
│   ├── config.py                  # Thresholds, constants
│   ├── logger.py                  # Logging + RecoveryLog
│   └── pdf_generator.py           # PDF report generation
├── pipeline/
│   └── orchestrator.py            # Pipeline coordination
├── tests/
│   ├── test_agents.py             # Unit tests for all agents
│   ├── test_pipeline.py           # Integration tests
│   └── test_models.py             # Model loading/prediction tests
├── app.py                         # Streamlit UI
├── train.py                       # Model training script
├── requirements.txt               # Dependencies
└── README.md
```

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_agents.py -v
python -m pytest tests/test_pipeline.py -v
python -m pytest tests/test_models.py -v
```

## Self-Healing Mechanisms

| Primary Model | Backup Model | Trigger |
|--------------|-------------|---------|
| PyPDF2 | pdfplumber | PDF extraction failure |
| TF-IDF + SVM | TF-IDF + Naive Bayes | Confidence < 70% |
| DistilBERT | VADER | Model crash/OOM only |
| TF-IDF (keywords) | KeyBERT | Keywords < 5 |
| TextRank (sumy) | BART | Summary < 50 words |

## System Health Score

```
health_score = 100
health_score -= 10  # per agent using backup model
health_score -= 20  # per agent crash
health_score -= 5   # per low-confidence result
health_score = max(0, health_score)
```

## Dataset

- **BBC News Dataset** — 2,225 articles across 5 categories (Business, Entertainment, Politics, Sport, Tech)
- Used to train SVM and Naive Bayes classifiers
- Target accuracy: > 85%

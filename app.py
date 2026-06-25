"""
Multi-Agent News Analyzer — Streamlit UI
Main application interface for news article analysis.
"""

import os
import sys
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline.orchestrator import NewsPipeline
from utils.config import AGENT_NAMES

# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent News Analyzer",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Main header styling */
    .main-header {
        text-align: center;
        padding: 1.2rem 0 0.5rem 0;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        color: #e0e0ff;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 20px rgba(15, 52, 96, 0.3);
    }
    .main-header h1 {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 0.2rem;
    }
    .main-header p {
        font-size: 0.95rem;
        opacity: 0.85;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.15);
    }
    .metric-card h3 {
        color: #94a3b8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }
    .metric-card .value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #e2e8f0;
    }
    .metric-card .confidence {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: 0.3rem;
    }

    /* Status badges */
    .status-success { color: #22c55e; font-weight: 600; }
    .status-recovered { color: #f59e0b; font-weight: 600; }
    .status-failed { color: #ef4444; font-weight: 600; }
    .status-idle { color: #6b7280; font-weight: 600; }

    /* Recovery log */
    .log-INFO { color: #60a5fa; }
    .log-WARNING { color: #fbbf24; }
    .log-ACTION { color: #a78bfa; }
    .log-SUCCESS { color: #34d399; }
    .log-ERROR { color: #f87171; }

    /* Keywords tag */
    .keyword-tag {
        display: inline-block;
        background: linear-gradient(135deg, #1e40af, #3b82f6);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        margin: 0.15rem;
        font-size: 0.85rem;
        font-weight: 500;
    }

    /* Section headers */
    .section-header {
        color: #e2e8f0;
        border-bottom: 2px solid #3b82f6;
        padding-bottom: 0.4rem;
        margin-bottom: 0.8rem;
        font-size: 1.1rem;
    }

    /* Hide default streamlit header */
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Chat styling */
    .stChatMessage {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Session State Initialization
# ──────────────────────────────────────────────
def init_session_state():
    """Initialize Streamlit session state variables."""
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = NewsPipeline()
    if "results" not in st.session_state:
        st.session_state.results = None
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []
    if "analysis_complete" not in st.session_state:
        st.session_state.analysis_complete = False

    if "detected_articles" not in st.session_state:
        st.session_state.detected_articles = []

    if "selected_article_index" not in st.session_state:
        st.session_state.selected_article_index = 0
    


init_session_state()


# ──────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────
def create_gauge(value: float, title: str, color: str = "#3b82f6") -> go.Figure:
    """Create a Plotly gauge chart."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 14, "color": "#94a3b8"}},
        number={"suffix": "%", "font": {"size": 28, "color": "#e2e8f0"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569"},
            "bar": {"color": color},
            "bgcolor": "#1e293b",
            "borderwidth": 1,
            "bordercolor": "#334155",
            "steps": [
                {"range": [0, 40], "color": "rgba(239,68,68,0.15)"},
                {"range": [40, 70], "color": "rgba(251,191,36,0.15)"},
                {"range": [70, 100], "color": "rgba(34,197,94,0.15)"},
            ],
            "threshold": {
                "line": {"color": "#ef4444", "width": 2},
                "thickness": 0.8,
                "value": 70,
            },
        },
    ))
    fig.update_layout(
        height=200,
        margin=dict(t=40, b=10, l=30, r=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
    )
    return fig


def status_icon(status: str) -> str:
    """Return status icon based on agent status."""
    icons = {
        "success": "✅",
        "recovered": "🔄",
        "failed": "❌",
        "running": "⏳",
        "idle": "⚪",
    }
    return icons.get(status, "❓")


def status_color_class(status: str) -> str:
    """Return CSS class for status."""
    return f"status-{status}"


# ──────────────────────────────────────────────
# Main UI
# ──────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📰 MULTI-AGENT NEWS ANALYZER</h1>
        <p>AI-Powered News Intelligence with Self-Healing Multi-Agent System</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar: Input Section ───────────────────
    with st.sidebar:
        st.markdown("## 📥 Input")
        input_type = st.radio(
            "Select Input Type",
            ["Text Input", "PDF Upload"],
            horizontal=True,
            key="input_type_radio",
        )

        raw_text = ""
        pdf_file = None

        if input_type == "Text Input":
            raw_text = st.text_area(
                "Paste your news article here:",
                height=250,
                placeholder="Paste a complete news article...",
                key="text_input",
            )
        else:
            pdf_file = st.file_uploader(
                "Upload a PDF document:",
                type=["pdf"],
                key="pdf_upload",
            )


        detect_button = st.button(
            "📰 Detect Articles",
            use_container_width=True,
            key="detect_articles_btn",
        )

        st.markdown(
    "<h5 style='text-align: center;'>OR</h5>",
    unsafe_allow_html=True
)

        analyze_button = st.button(
            "🔍 Analyze Article",
            type="primary",
            use_container_width=True,
            key="analyze_btn",
        )


        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown(
            "A production-style Multi-Agent system with **9 specialized AI agents** "
            "that collaboratively analyze news articles."
        )
        st.markdown(
            "Features: Category Classification, Sentiment Analysis, "
            "Keyword Extraction, Summarization, Self-Healing, Q&A"
        )


    # ── Detect Articles ──────────────────────────
    if detect_button:

        if input_type == "Text Input" and not raw_text.strip():
            st.error("⚠️ Please provide text.")
            return

        if input_type == "PDF Upload" and pdf_file is None:
            st.error("⚠️ Please upload a PDF.")
            return

        if input_type == "Text Input":
            input_data = {
                "input_type": "text",
                "raw_text": raw_text,
            }
        else:
            input_data = {
                "input_type": "pdf",
                "pdf_file": pdf_file,
            }

        with st.spinner("📰 Detecting articles..."):
            segmented = st.session_state.pipeline.segment_articles(input_data)

        st.session_state.detected_articles = segmented.get("articles", [])

        st.success(
            f"Detected {len(st.session_state.detected_articles)} article(s)"
        )

    # ── Run Analysis ─────────────────────────────
    if analyze_button:
        # Validate input
        if input_type == "Text Input" and not raw_text.strip():
            st.error("⚠️ Please paste a news article to analyze.")
            return
        if input_type == "PDF Upload" and pdf_file is None:
            st.error("⚠️ Please upload a PDF document to analyze.")
            return

        # Reset state
        st.session_state.qa_history = []
        st.session_state.pipeline = NewsPipeline()

        # Prepare input data
        # If article was selected from detected articles,
# analyze that article directly

        if st.session_state.detected_articles:

            selected_article = (
                st.session_state.detected_articles[
                    st.session_state.selected_article_index
                ]
            )

            input_data = {
                "input_type": "text",
                "raw_text": selected_article["text"]
            }

        else:
            if input_type == "Text Input":
                input_data = {
                    "input_type": "text",
                    "raw_text": raw_text
                }
            else:
                input_data = {
                    "input_type": "pdf",
                    "pdf_file": pdf_file
                }

        # Run pipeline with progress
        with st.spinner("🔄 Analyzing article with 9 AI agents..."):
            progress_bar = st.progress(0, text="Starting pipeline...")

            progress_bar.progress(10, text="📄 Processing document...")
            results = st.session_state.pipeline.analyze(input_data)
            progress_bar.progress(100, text="✅ Analysis complete!")

        st.session_state.results = results
        st.session_state.analysis_complete = True
        st.rerun()


    # ── Display Detected Articles ────────────────
    if st.session_state.detected_articles:

        st.markdown("## 📰 Detected Articles")

        article_titles = [
            article.get("title", f"Article {i+1}")
            for i, article in enumerate(st.session_state.detected_articles)
        ]

        selected_index = min(
        st.session_state.selected_article_index,
        len(article_titles) - 1
    )

        selected_title = st.selectbox(
            "Select an article",
            article_titles,
            index=selected_index
        )

        st.session_state.selected_article_index = (
            article_titles.index(selected_title)
        )

        selected_article = (
            st.session_state.detected_articles[
                st.session_state.selected_article_index
            ]
        )
        
        st.info(
            f"Selected article length: "
            f"{len(selected_article['text'])} characters"
        )


    # ── Display Results ──────────────────────────
    if st.session_state.analysis_complete and st.session_state.results:
        results = st.session_state.results
        report = results.get("report_json", {})

        # ── Article Title ────────────────────────
        title = report.get("title", "Untitled Article")
        st.markdown(f"### 📑 {title}")
        st.markdown(f"**Input Type:** {report.get('input_type', 'N/A')} | "
                     f"**Analyzed at:** {report.get('timestamp', 'N/A')[:19]}")
        st.markdown("---")

        # ── Analysis Cards ───────────────────────
        col1, col2, col3 = st.columns(3)

        with col1:
            category = report.get("category", "Unknown")
            cat_conf = report.get("category_confidence", 0)
            st.markdown(f"""
            <div class="metric-card">
                <h3>📂 Category</h3>
                <div class="value">{category.title()}</div>
                <div class="confidence">Confidence: {cat_conf:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
            if cat_conf < 34:
                st.warning(
                    "⚠ Low Confidence Classification\n\n"
                    "This article contains characteristics of multiple news "
                    "categories. Prediction should be interpreted with caution."
                )


        with col2:
            sentiment = report.get("sentiment", "Unknown")
            sent_conf = report.get("sentiment_confidence", 0)
            sent_emoji = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}.get(sentiment, "❓")
            st.markdown(f"""
            <div class="metric-card">
                <h3>💭 Sentiment</h3>
                <div class="value">{sent_emoji} {sentiment}</div>
                <div class="confidence">Confidence: {sent_conf:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            health = report.get("system_health", 0)
            health_emoji = "🟢" if health >= 80 else "🟡" if health >= 50 else "🔴"
            st.markdown(f"""
            <div class="metric-card">
                <h3>🏥 System Health</h3>
                <div class="value">{health_emoji} {health}%</div>
                <div class="confidence">Overall system status</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")

        # ── Confidence Gauges ────────────────────
        gauge_col1, gauge_col2, gauge_col3 = st.columns(3)
        with gauge_col1:
            fig = create_gauge(cat_conf, "Category Confidence", "#3b82f6")
            st.plotly_chart(fig, use_container_width=True)
        with gauge_col2:
            fig = create_gauge(sent_conf, "Sentiment Confidence", "#8b5cf6")
            st.plotly_chart(fig, use_container_width=True)
        with gauge_col3:
            fig = create_gauge(health, "System Health", "#22c55e")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # ── Keywords Section ─────────────────────
        st.markdown("### 🏷️ Extracted Keywords")
        keywords = report.get("keywords", [])
        if keywords:
            keyword_html = " ".join(
                f'<span class="keyword-tag">{kw}</span>' for kw in keywords
            )
            st.markdown(keyword_html, unsafe_allow_html=True)
        else:
            st.info("No keywords extracted.")

        st.markdown("")

        # ── Summary Section ──────────────────────
        st.markdown("### 📝 Article Summary")
        summary = report.get("summary", "No summary available.")
        st.markdown(f"> {summary}")

        st.markdown("---")

        # ── Agent Status ─────────────────────────
        st.markdown("### 🤖 Agent Status")
        agent_status = report.get("agent_status", {})

        # Build status table
        status_data = []
        for agent_name in AGENT_NAMES:
            info = agent_status.get(agent_name, {})
            if isinstance(info, dict):
                status = info.get("status", "idle")
                model = info.get("model_used", "—")
                backup = "Yes" if info.get("backup_used", False) else "No"
                duration = info.get("duration_seconds")
                dur_str = f"{duration:.2f}s" if duration else "—"
            else:
                status = "idle"
                model = "—"
                backup = "—"
                dur_str = "—"

            icon = status_icon(status)
            status_data.append({
                "Agent": f"{icon} {agent_name}",
                "Status": status.upper(),
                "Model": model,
                "Backup Used": backup,
                "Duration": dur_str,
            })

        st.dataframe(
            status_data,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")

        # ── Recovery Log ─────────────────────────
        st.markdown("### 📋 Recovery Log")
        log_entries = results.get("recovery_log_entries", [])
        if log_entries:
            for entry in log_entries:
                level = entry.get("level", "INFO")
                agent = entry.get("agent", "")
                message = entry.get("message", "")
                timestamp = entry.get("timestamp", "")

                color_class = f"log-{level}"
                st.markdown(
                    f'<span class="{color_class}">[{level}]</span> '
                    f'<span style="color:#64748b">{timestamp}</span> '
                    f'**{agent}**: {message}',
                    unsafe_allow_html=True,
                )
        else:
            st.success("No recovery actions needed — all agents ran successfully!")

        st.markdown("---")

        # ── PDF Report Download ──────────────────
        st.markdown("### 📄 Export Report")
        pdf_path = results.get("report_pdf_path", "")
        if pdf_path and os.path.exists(pdf_path):
            with open(pdf_path, "rb") as f:
                pdf_data = f.read()
            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_data,
                file_name=os.path.basename(pdf_path),
                mime="application/pdf",
                type="primary",
                key="download_pdf_btn",
            )
        else:
            st.warning("PDF report not available.")

        st.markdown("---")

        # ── Q&A Chat Section ─────────────────────
        st.markdown("### 💬 Ask Questions About the Article")

        if not results.get("qa_ready", False):
            st.warning("Q&A Agent is not ready. The article may not have been processed correctly.")
        else:
            # Display chat history
            for qa_pair in st.session_state.qa_history:
                with st.chat_message("user"):
                    st.write(qa_pair["question"])
                with st.chat_message("assistant"):
                    st.write(qa_pair["answer"])
                    if qa_pair.get("confidence", 0) > 0:
                        st.caption(f"Confidence: {qa_pair['confidence']:.1f}%")

            # Chat input
            user_question = st.chat_input(
                "Ask a question about the analyzed article...",
                key="qa_chat_input",
            )

            if user_question:
                # Display user message
                with st.chat_message("user"):
                    st.write(user_question)

                # Get answer
                with st.spinner("🤔 Thinking..."):
                    response = st.session_state.pipeline.ask_question(
                        user_question, st.session_state.qa_history
                    )

                # Display answer
                with st.chat_message("assistant"):
                    st.write(response["answer"])
                    if response.get("confidence", 0) > 0:
                        st.caption(f"Confidence: {response['confidence']:.1f}%")

                # Save to history
                st.session_state.qa_history.append({
                    "question": user_question,
                    "answer": response["answer"],
                    "confidence": response.get("confidence", 0),
                    "relevant": response.get("relevant", False),
                })

    else:
        # No analysis yet — show instructions
        st.markdown("""
        <div style="text-align: center; padding: 3rem 2rem; color: #64748b;">
            <h2 style="color: #94a3b8;">Welcome to the Multi-Agent News Analyzer</h2>
            <p style="font-size: 1.1rem; max-width: 600px; margin: 1rem auto;">
                Paste a news article or upload a PDF document using the sidebar,
                then click <strong>Analyze Article</strong> to begin.
            </p>
            <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 2rem; flex-wrap: wrap;">
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem;">📄</div>
                    <div style="font-size: 0.9rem; margin-top: 0.3rem;">Text Input</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem;">📁</div>
                    <div style="font-size: 0.9rem; margin-top: 0.3rem;">PDF Upload</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem;">🤖</div>
                    <div style="font-size: 0.9rem; margin-top: 0.3rem;">9 AI Agents</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem;">📊</div>
                    <div style="font-size: 0.9rem; margin-top: 0.3rem;">Intelligence Report</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem;">💬</div>
                    <div style="font-size: 0.9rem; margin-top: 0.3rem;">Interactive Q&A</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

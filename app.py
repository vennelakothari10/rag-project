"""
app.py — Streamlit dashboard for the RAG pipeline

Run with:
    streamlit run app.py
"""

import streamlit as st
import time
import re

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    #MainMenu, footer, header { visibility: hidden; }

    /* Input box — bigger text */
    .stTextInput input {
        font-size: 16px !important;
        padding: 12px 16px !important;
        background-color: #1e2130 !important;
        border: 1px solid #2d3250 !important;
        border-radius: 6px !important;
        color: #e0e6f0 !important;
    }
    .stTextInput input:focus {
        border-color: #4f8ef7 !important;
        box-shadow: 0 0 0 2px rgba(79,142,247,0.15) !important;
    }

    /* Answer card */
    .answer-card {
        background-color: #1e2130;
        border: 1px solid #2d3250;
        border-left: 4px solid #4f8ef7;
        border-radius: 6px;
        padding: 22px 26px;
        margin: 12px 0;
        font-size: 17px;
        line-height: 1.8;
        color: #e0e6f0;
    }

    /* Highlighted keywords inside answer */
    .highlight {
        background-color: rgba(79,142,247,0.18);
        color: #7eb8ff;
        border-radius: 3px;
        padding: 1px 4px;
        font-weight: 500;
    }

    /* No-answer card */
    .no-answer-card {
        background-color: #1e2130;
        border: 1px solid #2d3250;
        border-left: 4px solid #555;
        border-radius: 6px;
        padding: 22px 26px;
        margin: 12px 0;
        font-size: 16px;
        color: #666;
        font-style: italic;
    }

    /* Confidence badges */
    .badge-high {
        display: inline-block;
        background-color: #1a3a2a;
        color: #4caf7d;
        border: 1px solid #4caf7d;
        border-radius: 4px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .badge-low {
        display: inline-block;
        background-color: #3a2e1a;
        color: #e0a040;
        border: 1px solid #e0a040;
        border-radius: 4px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .badge-nocontext {
        display: inline-block;
        background-color: #2a1a1a;
        color: #e05555;
        border: 1px solid #e05555;
        border-radius: 4px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    /* Metric boxes */
    .metric-box {
        background-color: #1e2130;
        border: 1px solid #2d3250;
        border-radius: 6px;
        padding: 16px;
        text-align: center;
    }
    .metric-label {
        font-size: 11px;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #e0e6f0;
    }
    .metric-sub {
        font-size: 11px;
        color: #555;
        margin-top: 4px;
    }
    .score-bar-wrap {
        background-color: #2d3250;
        border-radius: 3px;
        height: 6px;
        width: 100%;
        margin-top: 6px;
    }
    .score-bar-fill {
        height: 6px;
        border-radius: 3px;
        background-color: #4f8ef7;
    }

    /* Section headers */
    .section-header {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #555;
        margin: 24px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid #2d3250;
    }

    /* Query pills */
    .query-pill {
        display: inline-block;
        background-color: #1e2130;
        border: 1px solid #2d3250;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 12px;
        color: #aab;
        margin: 3px 3px 3px 0;
    }
    .query-pill-original {
        display: inline-block;
        background-color: #1a2540;
        border: 1px solid #4f8ef7;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 12px;
        color: #4f8ef7;
        margin: 3px 3px 3px 0;
    }

    /* Chunk cards */
    .chunk-kept {
        background-color: #1a2a1a;
        border: 1px solid #2a4a2a;
        border-radius: 5px;
        padding: 12px 16px;
        margin-bottom: 8px;
        font-size: 13px;
        color: #c0d8c0;
    }

    /* Sidebar */
    .sidebar-stat {
        background-color: #1e2130;
        border: 1px solid #2d3250;
        border-radius: 5px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 12px;
        color: #aab;
    }
    .sidebar-stat-value {
        font-size: 20px;
        font-weight: 700;
        color: #e0e6f0;
        display: block;
        margin-top: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ── Load pipeline once ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models and index...")
def load_pipeline():
    from search import run_pipeline
    return run_pipeline


run_pipeline = load_pipeline()


# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "last_query" not in st.session_state:
    st.session_state.last_query = ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def highlight_answer(answer: str, query: str) -> str:
    """
    Highlight words from the query that appear in the answer.
    Case-insensitive. Wraps matched words in <span class="highlight">.
    Skips very short or stopword tokens.
    """
    STOPWORDS = {
        "the","a","an","and","or","but","in","on","at","to","for","of","with",
        "by","from","is","are","was","were","be","been","has","have","had",
        "do","does","did","will","would","could","should","may","might","it",
        "its","this","that","these","those","i","you","he","she","we","they",
        "not","so","if","as","into","about","than","then","what","how","which",
        "who","can","me","my","do","how","why","when","where",
    }

    # Extract meaningful tokens from the query
    query_tokens = [
        t for t in re.findall(r"\b[a-zA-Z]{3,}\b", query)
        if t.lower() not in STOPWORDS
    ]

    if not query_tokens:
        return answer

    # Build a regex that matches any query token (case-insensitive, whole word)
    pattern = r"\b(" + "|".join(re.escape(t) for t in query_tokens) + r")\b"

    highlighted = re.sub(
        pattern,
        r'<span class="highlight">\1</span>',
        answer,
        flags=re.IGNORECASE,
    )
    return highlighted


def metric_html(label: str, value, sub: str = "") -> str:
    """
    Render a metric box with a score bar.
    value can be a float in [0,1] or a display string (latency).
    The bar only renders for float values.
    """
    if isinstance(value, float):
        bar_width = int(value * 100)
        val_display = f"{value:.2f}"
    else:
        # Latency or other string — no bar
        bar_width = 0
        val_display = str(value)

    return f"""
    <div class="metric-box">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{val_display}</div>
        <div class="score-bar-wrap">
            <div class="score-bar-fill" style="width:{bar_width}%"></div>
        </div>
        <div class="metric-sub">{sub}</div>
    </div>"""


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## RAG Assistant")
    st.markdown("---")

    total  = len(st.session_state.history)
    high   = sum(1 for r in st.session_state.history if r["confidence"] == "HIGH")
    low    = sum(1 for r in st.session_state.history if r["confidence"] == "LOW")
    no_ctx = sum(1 for r in st.session_state.history if r["confidence"] == "NO_CONTEXT")

    st.markdown(f"""
    <div class="sidebar-stat">Queries this session
        <span class="sidebar-stat-value">{total}</span></div>
    <div class="sidebar-stat">High confidence
        <span class="sidebar-stat-value" style="color:#4caf7d">{high}</span></div>
    <div class="sidebar-stat">Low confidence
        <span class="sidebar-stat-value" style="color:#e0a040">{low}</span></div>
    <div class="sidebar-stat">No context found
        <span class="sidebar-stat-value" style="color:#e05555">{no_ctx}</span></div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    if st.session_state.history:
        st.markdown("**Query History**")
        for r in reversed(st.session_state.history[-10:]):
            conf  = r["confidence"]
            color = {"HIGH": "#4caf7d", "LOW": "#e0a040", "NO_CONTEXT": "#e05555"}.get(conf, "#888")
            label = r["query"][:38] + "..." if len(r["query"]) > 38 else r["query"]
            st.markdown(
                f'<div style="font-size:12px;color:#888;padding:4px 0;'
                f'border-bottom:1px solid #2d3250;">'
                f'<span style="color:{color}">&#9679;</span> {label}</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown(
        '<div style="font-size:11px;color:#444;line-height:1.6;">'
        'Pipeline: FAISS · Cross-Encoder · Llama 3.2<br>'
        'Embeddings: all-MiniLM-L6-v2<br>'
        'Reranker: ms-marco-MiniLM-L-6-v2'
        '</div>',
        unsafe_allow_html=True,
    )


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown(
    '<h1 style="font-size:26px;font-weight:700;color:#e0e6f0;margin-bottom:4px;">'
    'RAG Knowledge Assistant</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p style="color:#555;font-size:13px;margin-bottom:20px;">'
    'Retrieval-augmented generation with query rewriting, '
    'cross-encoder reranking, and deterministic evaluation.</p>',
    unsafe_allow_html=True,
)

# ── Query input — Enter key submits via form ──────────────────────────────────
with st.form(key="query_form", clear_on_submit=False):
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        query_input = st.text_input(
            label="question",
            placeholder="Ask a question about AI engineering, machine learning, or career advice...",
            label_visibility="collapsed",
            value=st.session_state.last_query,
        )
    with col_btn:
        submitted = st.form_submit_button(
            "Search",
            use_container_width=True,
            type="primary",
        )

# ── Run pipeline ──────────────────────────────────────────────────────────────
if submitted:
    query = query_input.strip()
    if not query:
        st.warning("Please enter a question.")
    else:
        st.session_state.last_query = query
        with st.spinner("Running pipeline..."):
            t0 = time.time()
            result = run_pipeline(query, evaluate=True)
            wall_time = round(time.time() - t0, 2)
        result["wall_time"] = wall_time
        st.session_state.history.append(result)


# ── Display latest result ─────────────────────────────────────────────────────
if st.session_state.history:
    result   = st.session_state.history[-1]
    conf     = result["confidence"]
    answer   = result["answer"]
    scores   = result.get("scores") or {}
    chunks   = result.get("chunks", [])
    queries  = result.get("queries_used", [result["query"]])
    reason   = result.get("confidence_reason", "")
    wall     = result.get("wall_time", 0)

    # ── Confidence badge ──────────────────────────────────────────────────────
    badge_map = {
        "HIGH":       '<span class="badge-high">High Confidence</span>',
        "LOW":        '<span class="badge-low">Low Confidence</span>',
        "NO_CONTEXT": '<span class="badge-nocontext">No Context Found</span>',
    }
    st.markdown(
        f'<div style="margin:16px 0 8px 0;">{badge_map.get(conf,"")}'
        f'<span style="font-size:12px;color:#555;margin-left:12px;">{reason}</span></div>',
        unsafe_allow_html=True,
    )

    # ── Answer ────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Answer</div>', unsafe_allow_html=True)

    is_sentinel = "not found in provided data" in answer.lower()
    if is_sentinel:
        st.markdown(
            f'<div class="no-answer-card">{answer}</div>',
            unsafe_allow_html=True,
        )
    else:
        # Highlight query keywords in the answer
        highlighted = highlight_answer(answer, result["query"])
        st.markdown(
            f'<div class="answer-card">{highlighted}</div>',
            unsafe_allow_html=True,
        )

    # ── Evaluation scores ─────────────────────────────────────────────────────
    if scores:
        st.markdown('<div class="section-header">Evaluation</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.markdown(
                metric_html("Faithfulness", scores.get("faithfulness", 0.0), "grounded in context"),
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                metric_html("Relevance", scores.get("answer_relevance", 0.0), "addresses question"),
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                metric_html("Precision", scores.get("context_precision", 0.0), "retrieval quality"),
                unsafe_allow_html=True,
            )
        with m4:
            # Pass wall_time as a plain float — metric_html handles it cleanly
            st.markdown(
                metric_html("Latency", f"{wall}s", "wall-clock time"),
                unsafe_allow_html=True,
            )

    # ── Query variants ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Query Variants Searched</div>', unsafe_allow_html=True)
    pills = ""
    for i, q in enumerate(queries):
        css = "query-pill-original" if i == 0 else "query-pill"
        tag = "original" if i == 0 else f"rewrite {i}"
        pills += f'<span class="{css}">{tag}: {q}</span>'
    st.markdown(f'<div style="margin-bottom:8px">{pills}</div>', unsafe_allow_html=True)

    # ── Retrieval details ─────────────────────────────────────────────────────
    with st.expander("Retrieval Details", expanded=False):
        if chunks:
            st.markdown(
                '<div class="section-header" style="margin-top:4px">Chunks Used</div>',
                unsafe_allow_html=True,
            )
            for i, chunk in enumerate(chunks, 1):
                rs  = chunk.get("rerank_score", 0)
                ret = chunk.get("retrieval_score", 0)
                src = chunk.get("source", "unknown")
                preview = chunk.get("content", "")[:220]
                st.markdown(f"""
                <div class="chunk-kept">
                    <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                        <span style="font-weight:600;color:#4caf7d;font-size:11px;">
                            KEPT — Rank {i}
                        </span>
                        <span style="font-size:11px;color:#888;">{src}</span>
                    </div>
                    <div style="font-size:12px;color:#888;margin-bottom:8px;">
                        Rerank score: <strong style="color:#e0e6f0">{rs:.4f}</strong>
                        &nbsp;|&nbsp;
                        Retrieval score: <strong style="color:#e0e6f0">{ret:.4f}</strong>
                    </div>
                    <div style="font-size:12px;color:#aab;line-height:1.6;">{preview}...</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown(
                '<p style="color:#555;font-size:13px;">'
                'No chunks passed the rerank threshold.</p>',
                unsafe_allow_html=True,
            )

    # ── Previous queries ──────────────────────────────────────────────────────
    if len(st.session_state.history) > 1:
        with st.expander(
            f"Previous queries this session ({len(st.session_state.history) - 1})",
            expanded=False,
        ):
            for r in reversed(st.session_state.history[:-1]):
                c = r["confidence"]
                color = {"HIGH": "#4caf7d", "LOW": "#e0a040", "NO_CONTEXT": "#e05555"}.get(c, "#888")
                st.markdown(
                    f'<div style="padding:8px 0;border-bottom:1px solid #2d3250;">'
                    f'<span style="font-size:11px;color:{color};text-transform:uppercase;'
                    f'font-weight:600;">{c}</span>'
                    f'<span style="font-size:13px;color:#aab;margin-left:12px;">{r["query"]}</span>'
                    f'<div style="font-size:12px;color:#555;margin-top:4px;padding-left:70px;">'
                    f'{r["answer"][:120]}{"..." if len(r["answer"]) > 120 else ""}'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center;padding:80px 0;color:#333;">
        <div style="font-size:13px;color:#444;margin-top:8px;">
            Enter a question above to query the knowledge base.
        </div>
        <div style="font-size:12px;color:#333;margin-top:6px;">
            Try: "What is machine learning?" &nbsp;|&nbsp;
            "How do I prepare for AI engineering interviews?"
        </div>
    </div>
    """, unsafe_allow_html=True)

"""
app.py — Streamlit frontend for the Medical Multimodal RAG system.

Sidebar:  PDF upload + ingestion trigger
Main:     Clinical Q&A with source display
"""

from __future__ import annotations

import requests
import streamlit as st

# ── Config ─────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="🏥 Medical RAG Assistant",
    page_icon="🏥",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f6f8fc 0%, #edf2f7 100%);
        color: #10233d;
    }
    [data-testid="stSidebar"] {
        background: #0f172a;
        color: #f8fafc;
    }
    [data-testid="stSidebar"] * {
        color: #f8fafc;
    }
    [data-testid="stSidebar"] .stFileUploader,
    [data-testid="stSidebar"] .stButton,
    [data-testid="stSidebar"] .stMetric,
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] .stSubheader {
        color: #f8fafc;
    }
    .block-container {
        color: #10233d;
    }
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #10233d;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #4b5d73;
        margin-bottom: 2rem;
    }
    .stTextInput label,
    .stMarkdown,
    .stCaption,
    .stSubheader,
    .stHeader {
        color: #10233d;
    }
    .stTextInput input {
        background: #ffffff !important;
        color: #10233d !important;
        border: 1px solid #cbd5e1 !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #ef4444 0%, #f97316 100%);
        color: #ffffff !important;
        border: none;
        font-weight: 600;
    }
    .stButton > button:hover {
        opacity: 0.95;
    }
    .source-box {
        background: #ffffff;
        color: #10233d;
        border-left: 4px solid #2563eb;
        border: 1px solid #dbe4f0;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
        font-size: 0.85rem;
        line-height: 1.45;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    }
    .source-box strong,
    .source-box br,
    .source-box div,
    .source-box span {
        color: #10233d;
    }
    .metric-card {
        background: #ffffff;
        color: #10233d;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        border: 1px solid #dbe4f0;
    }
    [data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #dbe4f0;
        border-radius: 0.75rem;
        padding: 0.75rem 1rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ─────────────────────────────────────────────────
st.markdown('<div class="main-header">🏥 Medical Multimodal RAG Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Upload Indian medical PDFs and ask clinical questions — '
    "powered by Gemini 1.5 Flash + CLIP + Hybrid Retrieval</div>",
    unsafe_allow_html=True,
)

# ── Sidebar: Upload & Ingest ──────────────────────────────
with st.sidebar:
    st.header("📄 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload medical PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("🔄 Ingest Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            for uf in uploaded_files:
                with st.spinner(f"Ingesting {uf.name}..."):
                    try:
                        resp = requests.post(
                            f"{API_BASE}/ingest",
                            files={"file": (uf.name, uf.getvalue(), "application/pdf")},
                            timeout=300,
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            st.success(
                                f"✅ **{uf.name}** — "
                                f"{data['chunks_stored']} chunks, "
                                f"{data['images_captioned']} images"
                            )
                        else:
                            st.error(f"❌ {uf.name}: {resp.json().get('detail', 'Unknown error')}")
                    except requests.ConnectionError:
                        st.error("Cannot connect to API. Is the FastAPI server running on port 8000?")
                    except Exception as exc:
                        st.error(f"Error: {exc}")

    st.divider()

    # Health check
    st.subheader("🩺 System Status")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=5).json()
        col1, col2 = st.columns(2)
        col1.metric("Chunks", health["chunks_indexed"])
        col2.metric("Images", health["images_indexed"])
        st.caption(f"Model: `{health['model']}`")
    except Exception:
        st.caption("⚠️ API offline")

# ── Main Panel: Query ──────────────────────────────────────
st.subheader("💬 Ask a Clinical Question")

query = st.text_input(
    "Enter your question:",
    placeholder="e.g., What percentage of hospitals had dedicated emergency care funds?",
)

if st.button("🔍 Get Answer", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching documents and generating answer..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/query",
                    json={"query": query},
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()

                    # Answer
                    st.markdown("### 📋 Answer")
                    st.markdown(data["answer"])

                    # Sources
                    if data.get("sources"):
                        st.markdown("### 📚 Source Chunks Used")
                        for idx, src in enumerate(data["sources"], 1):
                            st.markdown(
                                f'<div class="source-box"><strong>[Chunk {idx}]</strong><br>{src}</div>',
                                unsafe_allow_html=True,
                            )
                else:
                    st.error(resp.json().get("detail", "Query failed."))
            except requests.ConnectionError:
                st.error("Cannot connect to API. Is the FastAPI server running?")
            except Exception as exc:
                st.error(f"Error: {exc}")

# ── Footer ─────────────────────────────────────────────────
st.divider()
st.caption("Built with 🤖 Gemini 1.5 Flash · CLIP · ChromaDB · FAISS · LangChain · FastAPI · Streamlit")

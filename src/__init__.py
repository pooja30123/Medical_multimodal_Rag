"""
Medical Multimodal RAG — Configuration
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Load environment ───────────────────────────────────────
load_dotenv()

# ── Paths ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"

# ── API Keys ───────────────────────────────────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

# ── Models ─────────────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
CLIP_MODEL: str = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")

# ── Vector store paths ─────────────────────────────────────
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "data/vectorstore/chroma")
FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "data/vectorstore/image.index")
FAISS_META_PATH: str = os.getenv("FAISS_META_PATH", "data/vectorstore/image_meta.pkl")

# ── Chunking ───────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K: int = int(os.getenv("TOP_K", "5"))

# ── Ensure directories exist ──────────────────────────────
for d in [RAW_DIR, PROCESSED_DIR, VECTORSTORE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

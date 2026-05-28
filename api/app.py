"""
app.py — FastAPI REST API for the Medical Multimodal RAG system.

Endpoints
---------
POST /ingest  — Upload a PDF, run full ingestion pipeline
POST /query   — Ask a clinical question, get a grounded answer
GET  /health  — Health check
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src import LLM_MODEL, RAW_DIR
from src.pipeline import answer_query, ingest_pdf

# ── Logging ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-28s │ %(levelname)-7s │ %(message)s",
)
logger = logging.getLogger(__name__)

# ── FastAPI app ────────────────────────────────────────────
app = FastAPI(
    title="Medical Multimodal RAG API",
    description="AI-powered medical report analyzer using Gemini + CLIP + hybrid retrieval",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory state ───────────────────────────────────────
CORPUS: list[str] = []
CAPTIONS: list[str] = []


# ── Schemas ────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


class IngestResponse(BaseModel):
    filename: str
    chunks_stored: int
    images_captioned: int


class HealthResponse(BaseModel):
    status: str
    model: str
    chunks_indexed: int
    images_indexed: int


# ── Endpoints ──────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check — returns status and model info."""
    return HealthResponse(
        status="ok",
        model=LLM_MODEL,
        chunks_indexed=len(CORPUS),
        images_indexed=len(CAPTIONS),
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(file: UploadFile = File(...)) -> IngestResponse:
    """
    Upload a medical PDF and run the full ingestion pipeline.

    The file is saved to ``data/raw/`` and then processed through:
    text extraction → chunking → embedding → image extraction →
    captioning → CLIP embedding.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Save uploaded file
    save_path = RAW_DIR / file.filename
    try:
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        logger.info("Saved upload: %s", save_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {exc}")

    # Run ingestion
    try:
        result = ingest_pdf(save_path)
        CORPUS.extend(result["corpus"])
        CAPTIONS.extend(result["captions"])
        return IngestResponse(
            filename=file.filename,
            chunks_stored=result["chunks_stored"],
            images_captioned=result["images_captioned"],
        )
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest) -> QueryResponse:
    """
    Ask a clinical question — runs hybrid retrieval, reranking,
    and Gemini generation.
    """
    if not CORPUS:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. Upload a PDF first via /ingest.",
        )

    try:
        result = answer_query(
            query=request.query,
            corpus=CORPUS,
            captions=CAPTIONS if CAPTIONS else None,
        )
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
        )
    except Exception as exc:
        logger.error("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}")


# ── Run directly ───────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)

# Medical Multimodal RAG — Detailed Project Documentation

This document explains the Medical Multimodal RAG project in detail: architecture, components, setup, run instructions, troubleshooting, and extension points.

---

## 1. Purpose

Medical Multimodal RAG (Retrieval-Augmented Generation) is an end-to-end system that ingests medical PDFs, extracts text and images, indexes them into vector stores, and answers clinical questions grounded in the uploaded documents. It combines sparse retrieval (BM25) and dense retrieval (Gemini embeddings + Chroma), with image captioning and CLIP-based image retrieval.

## 2. High-level Features
- PDF ingestion (text + images)
- Text chunking and embedding
- Image captioning via Gemini vision
- Hybrid retrieval (BM25 + dense) with cross-encoder reranking
- Grounded generation using Gemini LLM
- REST API (FastAPI) and Streamlit UI
- Persistent vector stores: Chroma (text) and FAISS (images)

## 3. Repo Layout (important files & folders)

- `api/app.py` — FastAPI entrypoint exposing `/ingest`, `/query`, `/health`.
- `ui/app.py` — Streamlit frontend for upload, ingestion and Q&A.
- `src/` — core source code:
  - `src/__init__.py` — configuration and constants (paths, models, env vars).
  - `src/pipeline.py` — orchestrates ingestion + query pipeline.
  - `src/ingestion/` — PDF parsing and image processing (`pdf_loader.py`, `chunker.py`, `image_processor.py`).
  - `src/embeddings/` — text and image embedders (`text_embedder.py`, `image_embedder.py`).
  - `src/retrieval/` — BM25 + hybrid retriever and reranker.
  - `src/vectorstore/` — wrappers for ChromaDB and FAISS (`chroma_store.py`, `faiss_store.py`).
  - `src/generation/` — prompt builder and LLM chain (`prompt_builder.py`, `llm_chain.py`).
- `data/` — raw PDFs, processed images, and persisted vector stores.
- `notebooks/` — demonstration notebooks for ingestion, embedding, retrieval.
- `tests/` — unit tests (run with `pytest`).

## 4. Architecture & Data Flow

1. Upload PDF via UI or POST `/ingest`.
2. `pdf_loader` extracts text pages and images.
3. `chunker` slices text into overlapping chunks for indexing.
4. `text_embedder` calls Gemini embedding API to compute dense vectors.
5. `chroma_store` upserts text chunks with embeddings.
6. Images are captioned via Gemini vision (`image_processor`) and embedded with CLIP (`image_embedder`) then stored in FAISS.
7. Query flow: user question → BM25 over chunks (sparse) + dense retrieval from Chroma (dense) → merge and rerank → build prompt → Gemini LLM generates grounded answer.

## 5. Configuration & Environment

Environment variables (set in `.env` or system env):
- `GOOGLE_API_KEY` — API key for Google generative APIs.
- `LLM_MODEL` — default LLM model id (e.g., `gemini-2.5-flash`).
- `EMBEDDING_MODEL` — embedding model id (e.g., `gemini-embedding-001`).
- Optional: `CHROMA_PERSIST_DIR`, `FAISS_INDEX_PATH`, `CHUNK_SIZE`, `TOP_K`, etc. See `src/__init__.py`.

Install dependencies:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
pip install -r requirements.txt
```

## 6. Running Locally

- Start API (FastAPI/uvicorn):

```bash
uvicorn api.app:app --reload --port 8000
```

- Start UI (Streamlit) in a second terminal:

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501` for the UI. Upload PDF(s) and click **Ingest Documents**. Ask questions in the main panel.

## 7. Docker

The project includes a `docker-compose.yml` and `Dockerfile`. Example:

```bash
# copy .env then
docker-compose up --build
```

Services:
- API: `http://localhost:8000`
- UI: `http://localhost:8501`

## 8. Testing

Run unit tests:

```bash
pytest tests/ -v
```

## 9. Troubleshooting (common issues & fixes)

- BM25 ZeroDivisionError on empty corpus: The retriever now checks for an empty corpus before constructing BM25. If you see `ZeroDivisionError`, ensure documents were ingested or update to the latest `src/retrieval/hybrid_retriever.py`.
- Chroma embedding dimension mismatch: If you previously stored embeddings with a different model (e.g., 768-dim) and switched to a new Gemini model (3072-dim), ingestion may fail with `Collection expecting embedding with dimension X, got Y`. The code now auto-detects the mismatch and resets the collection; re-ingest documents.
- Gemini SDK null responses: The code now guards against `response.text` being None and handles missing embeddings safely.
- Cannot connect to API from UI: ensure backend is running on port 8000 and CORS is allowed (the API sets permissive CORS in `api/app.py`).

## 10. Extending the Project

- Swap LLMs or embedding models by changing env vars in `.env` and adapting the prompt builder if needed.
- Add more rerankers or cross-encoders for improved precision under `src/retrieval/reranker.py`.
- Add persistence or a remote DB for metadata instead of local files.

## 11. Developer notes

- Code is organized to keep stores and models as singletons to speed up repeated requests (`pipeline.get_chroma()` / `get_faiss()`).
- Tests exercise the main retrieval and prompt-building components; add tests for new models/components.

## 12. Where to look in the code

- API: `api/app.py`
- UI: `ui/app.py`
- Pipeline: `src/pipeline.py`
- Text embedder: `src/embeddings/text_embedder.py`
- Image embedder: `src/embeddings/image_embedder.py`
- Chroma wrapper: `src/vectorstore/chroma_store.py`
- FAISS wrapper: `src/vectorstore/faiss_store.py`

---

If you want, I can also generate a condensed `README_QUICKSTART.md` for users who only need the minimal commands and one-line explanations.
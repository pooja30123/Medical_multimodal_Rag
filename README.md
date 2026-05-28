# 🏥 Medical Multimodal RAG

**AI-powered Medical Report Analyzer** — an end-to-end Retrieval-Augmented Generation system that ingests Indian medical PDFs, extracts both text and images, and answers clinical questions grounded in the uploaded documents.

## ✨ Features

- **Multimodal ingestion** — extracts text (PyMuPDF) and images from medical PDFs
- **Image captioning** — Gemini 1.5 Flash vision generates clinical descriptions
- **Hybrid retrieval** — BM25 sparse + Gemini dense vector search, fused and deduplicated
- **Cross-encoder reranking** — ms-marco-MiniLM for precision
- **CLIP image search** — find relevant medical images by natural-language query
- **Grounded generation** — Gemini 1.5 Flash answers with source citations
- **REST API** — FastAPI with `/ingest`, `/query`, `/health` endpoints
- **Interactive UI** — Streamlit frontend with PDF upload and Q&A

## 🏗️ Architecture

```
PDF Upload → Text Extraction → Chunking → Gemini Embeddings → ChromaDB
           → Image Extraction → CLIP Embeddings → FAISS
           → Gemini Vision Captioning

Query → BM25 + Dense Hybrid → Cross-Encoder Rerank → Prompt Builder → Gemini 1.5 Flash → Answer
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Google Gemini 1.5 Flash (free tier) |
| Text Embeddings | Gemini embedding-001 |
| Image Embeddings | CLIP (openai/clip-vit-base-patch32) |
| Text Vector Store | ChromaDB |
| Image Vector Store | FAISS |
| Sparse Retrieval | BM25 (rank-bm25) |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| PDF Parsing | PyMuPDF (fitz) |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| API | FastAPI + uvicorn |
| UI | Streamlit |
| Testing | pytest |
| Evaluation | RAGAS |

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/medical-rag.git
cd medical-rag
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY from https://aistudio.google.com
```

### 3. Run the API

```bash
uvicorn api.app:app --reload --port 8000
```

### 4. Run the UI

```bash
streamlit run ui/app.py
```

### 5. Usage

1. Open `http://localhost:8501` in your browser
2. Upload a medical PDF via the sidebar
3. Click **Ingest Documents**
4. Ask clinical questions in the main panel

## 🐳 Docker

```bash
# Copy and configure env
cp .env.example .env

# Build and run
docker-compose up --build
```

- API: `http://localhost:8000`
- UI: `http://localhost:8501`

## 📁 Project Structure

```
medical-rag/
├── src/
│   ├── ingestion/        # PDF text/image extraction, chunking
│   ├── embeddings/       # Gemini text + CLIP image embedders
│   ├── vectorstore/      # ChromaDB + FAISS stores
│   ├── retrieval/        # Hybrid BM25+dense retriever, reranker
│   ├── generation/       # Prompt builder + Gemini LLM chain
│   └── pipeline.py       # Main orchestrator
├── api/app.py            # FastAPI REST API
├── ui/app.py             # Streamlit frontend
├── notebooks/            # Phase-by-phase demo notebooks
├── tests/                # pytest test suite
├── data/                 # Raw PDFs, processed images, vector stores
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 🧪 Testing

```bash
pytest tests/ -v
```

## 📊 Sample Queries

- "What percentage of hospitals had dedicated emergency care funds?"
- "What were the main findings about trauma care in Eastern Zone?"
- "How many hospitals were studied and across how many states?"
- "What recommendations were made for improving emergency services?"

## 📈 Evaluation (RAGAS)

The pipeline is evaluated on:
- **Faithfulness** — is the answer grounded in retrieved context?
- **Answer Relevancy** — does the answer address the question?
- **Context Precision** — are the retrieved chunks relevant?
- **Context Recall** — did retrieval find all relevant information?

## 📝 License

MIT

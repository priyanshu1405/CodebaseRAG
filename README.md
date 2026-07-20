# Codebase RAG System

A production-grade RAG system for asking natural language questions over any code repository — with hybrid retrieval, file+line citations, and an automated LLM-as-judge evaluation pipeline.

## Results

| Metric | Score |
|---|---|
| Answer Relevancy | **0.80** |
| Context Recall | **0.30** (↑ 650% after context expansion fix) |
| Faithfulness | 0.37 |
| Overall | **0.49** |

## Architecture

```
User question
     ↓
FastAPI POST /api/v1/query
     ↓
Hybrid Retrieval (BM25 + Semantic search over ChromaDB)
     ↓
Context Expansion (±2 chunks around each hit, same file)
     ↓
Gemini 2.0 Flash (answer + file:line citations)
     ↓
LLM-as-judge Evaluation (faithfulness, relevancy, recall)
```

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | Google Gemini 2.5 Flash · Groq Llama 3.1 70B (swappable) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (local, free) |
| Vector Store | ChromaDB (local persistent) |
| Retrieval | Hybrid BM25 + semantic + context expansion |
| Backend | FastAPI + Pydantic |
| Orchestration | LangChain |
| Evaluation | LLM-as-judge (faithfulness, answer relevancy, context recall) |

## Key Engineering Decisions

**Hybrid retrieval over pure semantic search** — camelCase identifiers like `MidnightSnapshot` have no semantic meaning to embedding models. BM25 keyword matching (weight 0.65) catches exact identifier matches that semantic search misses entirely.

**Language-aware code splitting** — uses LangChain's `RecursiveCharacterTextSplitter.from_language()` per file extension (`.py`, `.cs`, `.java` etc) instead of fixed-size splitting, preserving function and class boundaries.

**Context expansion** — retrieved chunks are expanded ±2 chunks within the same file before generation, solving the problem of answers being split across chunk boundaries (e.g. a function's signature in one chunk, its body in the next).

**Swappable LLM layer** — single config change in `.env` switches between Gemini (accuracy) and Groq (3x faster) without touching application code.

## Project Structure

```
codebase-rag/
├── src/
│   ├── ingestion/          # Repo loading, language-aware splitting, embeddings
│   │   ├── loader.py       # Walks repo, filters extensions, skips junk dirs
│   │   ├── splitter.py     # Language-aware chunking with exact line tracking
│   │   ├── embedder.py     # Cached HuggingFace embedder (loads once)
│   │   └── pipeline.py     # Orchestrates ingestion, batched ChromaDB writes
│   ├── retrieval/
│   │   └── retriever.py    # Hybrid BM25+semantic retrieval + context expansion
│   ├── generation/
│   │   ├── llm_factory.py  # Swappable Gemini/Groq provider
│   │   ├── prompt.py       # System + human prompt templates
│   │   └── chain.py        # Full RAG chain (retrieve → expand → generate)
│   ├── evaluation/
│   │   └── ragas_eval.py   # LLM-as-judge evaluation pipeline
│   └── api/
│       ├── main.py         # FastAPI app with lifespan embedding warmup
│       ├── routes.py       # POST /query, POST /ingest, GET /collections
│       └── schemas.py      # Pydantic request/response models
├── scripts/                # Standalone test and debug scripts
├── .env.example            # Environment variable template
└── requirements.txt
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
cp .env.example .env         # fill in your API keys
```

Get free API keys:
- Gemini: https://aistudio.google.com
- Groq: https://console.groq.com

## Run

**1. Ingest a repository:**
```bash
# Edit scripts/test_ingestion.py to point repo_path at your codebase
python -m scripts.test_ingestion
```

**2. Start the API:**
```bash
uvicorn src.api.main:app --reload
```
Open http://localhost:8000/docs for Swagger UI.

**3. Query via Swagger or curl:**
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How is the database connection managed?", "collection_name": "your_collection", "top_k": 10}'
```

**4. Run evaluation:**
```bash
python -m src.evaluation.ragas_eval
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/ingest` | Index a code repository |
| POST | `/api/v1/query` | Ask a question, get answer with citations |
| GET | `/api/v1/collections` | List indexed repositories |
| DELETE | `/api/v1/collections/{name}` | Delete a collection |
| GET | `/api/v1/health` | Health check |

### Example response from `/api/v1/query`

```json
{
  "answer": "Database connections are opened using OpenDBConnection() from BaseDAL...",
  "sources": [
    {
      "file_path": "S1SP.DAL.RequestSCM\\RequestSCMDAL.cs",
      "start_line": 44,
      "end_line": 93,
      "code_snippet": "...",
      "relevance_score": 0.8954
    }
  ],
  "model": "gemini",
  "latency_ms": 4821.3
}
```

## Engineering Challenges Solved

| Problem | Root Cause | Fix |
|---|---|---|
| ChromaDB batch limit exceeded | 29K chunks > 5,461 single-call limit | Batched writes of 5,000 chunks |
| Negative relevance scores | L2 distance used instead of cosine | Cosine distance collection metadata |
| CamelCase identifiers not found | Embedding models have no semantic knowledge of code identifiers | BM25 keyword pre-filter + CamelCase variant generation |
| Context expansion returning zero results | ChromaDB `where` filter fails on Windows backslash paths | In-memory Python filtering with `lru_cache` |
| Wrong line numbers in citations | `str.find()` estimation drifts on large files | Character-to-line map built in O(n) over full file content |
| Model not found error | `gemini-1.5-flash` deprecated | Updated to `gemini-2.0-flash` |

## Environment Variables

```env
GOOGLE_API_KEY=your_gemini_key_here
GROQ_API_KEY=your_groq_key_here
LLM_PROVIDER=gemini                              # or groq
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_PATH=./chroma_db
COLLECTION_NAME=codebase
```
# Codebase RAG System

A production-grade RAG (Retrieval-Augmented Generation) system that lets you 
ask natural language questions over any code repository.

## Tech Stack
- **LLM**: Google Gemini 1.5 Flash (free tier)
- **Embeddings**: HuggingFace `all-MiniLM-L6-v2` (runs locally)
- **Vector Store**: ChromaDB (local persistent storage)
- **Backend**: FastAPI
- **Orchestration**: LangChain
- **Evaluation**: RAGAS (faithfulness, answer relevancy, context recall)

## Architecture
- Ingestion pipeline: loads repo → language-aware code splitting → embeddings → ChromaDB
- Query pipeline: embeds question → hybrid retrieval → Gemini generation → cited answer
- Evaluation: automated RAGAS scoring across all pipeline variants

## Project Structure

\`\`\`
codebase-rag/
├── src/
│   ├── ingestion/       # Repo loading, code splitting, embedding
│   ├── retrieval/       # Vector search and hybrid retrieval
│   ├── generation/      # LLM chain with Gemini/Groq
│   ├── evaluation/      # RAGAS scoring pipeline
│   └── api/             # FastAPI endpoints and schemas
├── scripts/             # Standalone test scripts
├── .env.example         # Environment variable template
└── requirements.txt
\`\`\`

## Setup
\`\`\`bash
python -m venv venv
venv/Scripts/activate  # Windows
source venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
cp .env.example .env  # add your API keys
\`\`\`

## Run
\`\`\`bash
uvicorn src.api.main:app --reload
\`\`\`
Then open http://localhost:8000/docs
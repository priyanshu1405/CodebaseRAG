from fastapi import APIRouter, HTTPException
from src.api.schemas import (
    IngestRequest, IngestResponse,
    QueryRequest, QueryResponse,
    CollectionsResponse, HealthResponse
)
import chromadb
import os

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health():
    try: 
        client = chromadb.PersistentClient(path="./chroma_db")
        client.list_collections()
        chroma_ok = True
    except Exception:
        chroma_ok = False
    
    return HealthResponse(
        status = "ok" if chroma_ok else "degraded",
        chroma_connected = chroma_ok,
        embed_model_loaded = True
    )

@router.post("/ingest", response_model=IngestResponse)
async def ingest(req: IngestRequest):
    from src.ingestion.pipeline import run_ingestion
    try:
        return await run_ingestion(req)
    except Exception as e:
        raise HTTPException(status_code=500, detail = str(e))

@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    from src.generation.chain import run_rag_chain
    try:
        return await run_rag_chain(req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/collections", response_model=CollectionsResponse)
async def list_collections():
    client = chromadb.PersistentClient(path="./chroma_db")
    cols = client.list_collections()
    return CollectionsResponse(
        collections = [
            {"name": c.name, "document_count": c.count()}
            for c in cols
        ]
    )

@router.delete("/collections/{name}")
async def delete_collection(name: str):
    client = chromadb.PersistentClient(path="./chroma_db")
    client.delete_collection(name)
    return {"status": "deleted", "collection": name}
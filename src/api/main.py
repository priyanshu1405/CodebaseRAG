from fastapi import FastAPI
from contextlib import asynccontextmanager
from src.api.routes import router
from src.ingestion.embedder import get_embedder
from dotenv import load_dotenv

load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Warming up embedding model...")
    get_embedder()
    print("Ready.")
    yield

app = FastAPI(
    title="Codebase RAG API",
    description="Ask natural language questions over any code repository",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router, prefix="/api/v1")

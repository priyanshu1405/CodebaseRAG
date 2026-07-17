from pydantic import BaseModel, Field
from typing import Optional

class IngestRequest(BaseModel):
    repo_path: str = Field("", description="Local path to code repo")
    collection_name: Optional[str] = Field(None, description = "Defaults to 'default_repo'")
    file_extensions: list[str] = Field(
        default = [".py", ".js", ".ts", ".java", ".go", ".rs", ".cpp", ".c", ".md", ".cs"]
    )

class IngestResponse(BaseModel):
    status: str
    collection_name: str
    files_processed: int
    chunks_created: int
    time_taken_seconds: float
    
class Source(BaseModel):
    file_path: str
    start_line: int
    end_line: int
    code_snippet: str
    relevance_score: float

class QueryRequest(BaseModel):
    question: str = Field(..., min_length = 5)
    collection_name: str
    top_k: int = Field(default=5, ge=1, le=20)

class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    model: str
    latency_ms: float

class CollectionInfo(BaseModel):
    name: str
    document_count: int

class CollectionsResponse(BaseModel):
    collections: list[CollectionInfo]

class HealthResponse(BaseModel):
    status: str
    chroma_connected: bool
    embed_model_loaded: bool

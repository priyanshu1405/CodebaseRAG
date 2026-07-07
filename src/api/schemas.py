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

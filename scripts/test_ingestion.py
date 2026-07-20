import asyncio
from src.api.schemas import IngestRequest
from src.ingestion.pipeline import run_ingestion

async def main():
    req = IngestRequest(
        repo_path = r"repoPath", 
        collection_name = "test_run"
    )
    result = await run_ingestion(req)
    print(result)

asyncio.run(main())
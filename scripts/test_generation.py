import asyncio
from src.api.schemas import QueryRequest
from src.generation.chain import run_rag_chain

async def main():
    questions = [
        "How midnight Snapshot data is read from DB?"
    ]
    
    req = QueryRequest(
        question=questions[0],
        collection_name="test_run",
        top_k=10
    )
    
    print(f"Question: {req.question}\n")
    result = await run_rag_chain(req)
    
    print(f"Answer:\n{result.answer}")
    print(f"\nLatency: {result.latency_ms}ms")
    print(f"\nModel: {result.model}")
    print(f"\nSource cited:")
    for s in result.sources:
        print(f" {s.file_path} (lines {s.start_line}-{s.end_line}) - score {s.relevance_score}")

asyncio.run(main())
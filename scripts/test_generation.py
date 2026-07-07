import asyncio
from src.api.schemas import QueryRequest
from src.generation.chain import run_rag_chain

async def main():
    questions = [
        "How does the code knows the caalorie count of different food items?",
        "What is the Entity-Relationship model used in this code?"
    ]
    
    req = QueryRequest(
        question=questions[0],
        collection_name="test_run",
        top_k=3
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
import time
from src.retrieval.retriever import retrieve_chunks
from src.generation.llm_factory import get_llm
from src.generation.prompt import get_prompt
from src.api.schemas import QueryRequest, QueryResponse, Source
import os
from dotenv import load_dotenv

load_dotenv()

async def run_rag_chain(req: QueryRequest) -> QueryResponse:
    start_time = time.time()
    
    # step 1 - retrieve relevant chunks
    chunks = retrieve_chunks(
        question=req.question,
        collection_name=req.collection_name,
        top_k=req.top_k
    )
    
    if not chunks:
        raise ValueError(f"Collection '{req.collection_name}' is empty or not found")
    
    # step 2 - build context string with citations
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[Chunk {i+1}] File: {chunk['file_path']}"
            f"(lines {chunk['start_line']}-{chunk['end_line']})\n"
            f"{chunk['content']}"
        )
    context = "\n\n---\n\n".join(context_parts)
    
    # step 3 - call LLM
    llm = get_llm()
    prompt = get_prompt()
    chain = prompt | llm
    
    response = await chain.ainvoke({
        "context": context,
        "question": req.question
    })
    
    # step 4 - build response 
    sources = [
        Source(
            file_path = c["file_path"],
            start_line = c["start_line"],
            end_line = c["end_line"],
            code_snippet = c["content"][:200],
            relevance_score = c["relevance_score"]
        )
        for c in chunks
    ]
    
    return QueryResponse(
        answer = response.content,
        sources = sources,
        model = os.getenv("LLM_PROVIDER", "gemini"),
        latency_ms = round((time.time() - start_time) * 1000, 2)
    )
import time
import chromadb
from src.ingestion.loader import load_repo_files
from src.ingestion.splitter import split_file
from src.ingestion.embedder import get_embedder
from src.api.schemas import IngestRequest, IngestResponse

async def run_ingestion(req: IngestRequest) -> IngestResponse:
    start_time = time.time()

    files = load_repo_files(req.repo_path, req.file_extensions)
    if not files:
        raise ValueError("No matching files found in repo_path")
    
    all_chunks = []
    for f in files:
        chunks = split_file(f["file_path"], f["content"])
        all_chunks.extend(chunks)

    embedder = get_embedder()
    texts = [c["content"] for c in all_chunks]
    embeddings = embedder.embed_documents(texts)

    collection_name = req.collection_name or "default_repo"
    client = chromadb.PersistentClient(path="./chroma_db")

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    
    collection = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

    BATCH_SIZE = 5000
    for batch_start in range(0, len(all_chunks), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(all_chunks))
        batch_chunks = all_chunks[batch_start:batch_end]
        batch_texts = texts[batch_start:batch_end]
        batch_embeddings = embeddings[batch_start:batch_end]

        collection.add(
            ids=[f"chunk_{i}" for i in range(batch_start, batch_end)],
            embeddings=batch_embeddings,
            documents=batch_texts,
            metadatas=[
                {
                    "file_path": c["file_path"],
                    "start_line": c["start_line"],
                    "end_line": c["end_line"]
                }
                for c in batch_chunks
            ]
        )
        print(f"Stored batch {batch_start}–{batch_end} of {len(all_chunks)}")

    return IngestResponse(
        status = "success", 
        collection_name = collection_name,
        files_processed = len(files), 
        chunks_created = len(all_chunks), 
        time_taken_seconds = round(time.time() - start_time, 2)
    )
import chromadb
from src.ingestion.embedder import get_embedder

def retrieve_chunks(question: str, collection_name: str, top_k: int = 5) -> list[dict]:
    """
    Embed the question and find the top_k most relevant chunks from ChromaDB.
    Returns a list of {content, file_path, start_line, end_line, relevance_score}.
    """

    embedder = get_embedder()
    query_embedding = embedder.embed_query(question)

    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection(collection_name)

    results = collection.query(
        query_embeddings = [query_embedding],
        n_results = min(top_k, collection.count()),
        include = ["documents", "metadatas", "distances"]
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "content": doc,
            "file_path": meta["file_path"],
            "start_line": meta["start_line"],
            "end_line": meta["end_line"],
            "relevance_score": round(1 - (dist/2), 4)
        })

    return chunks

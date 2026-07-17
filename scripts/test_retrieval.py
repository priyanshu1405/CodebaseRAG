from src.retrieval.retriever import retrieve_chunks

question = "How midnight Snapshot data is read from DB?"
chunks = retrieve_chunks(question, collection_name="test_run", top_k=3)

for i, chunk in enumerate(chunks):
    print(f"\n── Result {i+1} ──────────────────────────")
    print(f"File       : {chunk['file_path']}")
    print(f"Lines      : {chunk['start_line']} - {chunk['end_line']}")
    print(f"Relevance  : {chunk['relevance_score']}")
    print(f"Preview    : {chunk['content'][:150]}...") 
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("test_run")  # your collection name

# Directly search for the exact term in ChromaDB
results = collection.query(
    query_texts=["MidnightSnapshot"],
    where_document={"$contains": "MidnightSnapshot"},
    n_results=5,
    include=["documents", "metadatas"]
)

print(f"Total chunks in DB: {collection.count()}")
print(f"\nChunks containing 'MidnightSnapshot': {len(results['documents'][0])}")
for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print(f"\n  File : {meta['file_path']}")
    print(f"  Lines: {meta['start_line']}–{meta['end_line']}")
    print(f"  Preview: {doc[:150]}")
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("test_run")

# Step 1: Find the keyword chunk
print("=== Step 1: Keyword search ===")
results = collection.query(
    query_texts=["MidnightSnapshot"],
    where_document={"$contains": "MidnightSnapshot"},
    n_results=5,
    include=["documents", "metadatas"]
)

for meta in results["metadatas"][0]:
    file_path = meta["file_path"]
    print(f"\nFound chunk:")
    print(f"  file_path repr : {repr(file_path)}")
    print(f"  lines          : {meta['start_line']}–{meta['end_line']}")

    # Step 2: Try fetching all chunks from same file
    print(f"\n=== Step 2: Fetch all chunks from same file ===")
    file_results = collection.get(
        where={"file_path": {"$eq": file_path}},
        include=["documents", "metadatas"]  # add "documents" here
    )
    print(f"  Chunks returned: {len(file_results['documents'] or [])}")
    if len(file_results['documents']) == 0:
        print("  !! ZERO RESULTS - path matching is broken !!")
        
    # Step 3: Check what paths actually look like in DB
    print(f"\n=== Step 3: Sample paths in DB ===")
    sample = collection.get(limit=3, include=["metadatas"])
    for m in sample["metadatas"]:
        print(f"  {repr(m['file_path'])}")
    break  # just check first hit
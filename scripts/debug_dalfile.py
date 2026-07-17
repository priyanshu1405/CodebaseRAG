# scripts/debug_dalfile.py
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("test_run")

# Get ALL chunks from the specific DAL file
results = collection.get(
    where={"file_path": {"$eq": "S1SP.DAL.RequestSCM\\RequestSCMDAL.cs"}},
    include=["documents", "metadatas"]
)

print(f"Total chunks from RequestSCMDAL.cs: {len(results['documents'])}")
for doc, meta in zip(results["documents"], results["metadatas"]):
    print(f"\nLines {meta['start_line']}–{meta['end_line']}")
    print(doc[:300])
    print("---")
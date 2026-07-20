import chromadb
from rank_bm25 import BM25Okapi
from src.ingestion.embedder import get_embedder
from functools import lru_cache

@lru_cache(maxsize=1)
def _load_all_chunks(collection_name: str) -> dict:
    """
    Load all chunks from ChromaDB into memory once, grouped by file_path.
    Cached so subsequent calls are instant.
    """
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection(collection_name)
    
    all_results = collection.get(include=["documents", "metadatas"])
    
    file_chunk_map = {}
    for doc, meta in zip(all_results["documents"], all_results["metadatas"]):
        fp = meta["file_path"]
        if fp not in file_chunk_map:
            file_chunk_map[fp] = []
        file_chunk_map[fp].append((doc, meta))
    
    # Sort each file's chunks by start_line once
    for fp in file_chunk_map:
        file_chunk_map[fp].sort(key=lambda x: x[1]["start_line"])
    
    return file_chunk_map

def _extract_keywords(question: str) -> list[str]:
    import re
    # Original words from question
    words = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]{3,}\b', question)
    
    # Also generate CamelCase and concatenated variants
    # "midnight Snapshot" → "MidnightSnapshot", "midnightSnapshot", "midnight_snapshot"
    clean = [w for w in words if len(w) > 3]
    variants = set(clean)
    
    # Concatenated variants (covers CamelCase identifiers in code)
    if len(clean) >= 2:
        joined = "".join(clean)                          # midnightSnapshot
        joined_pascal = "".join(w.capitalize() for w in clean)  # MidnightSnapshot
        joined_snake = "_".join(w.lower() for w in clean)      # midnight_snapshot
        variants.update([joined, joined_pascal, joined_snake])
    
    return list(variants)

def expand_context(
    chunks: list[dict],
    collection_name: str,
    window: int = 2
) -> list[dict]:
    # Use cached chunk map — no ChromaDB where-filter, no Windows path issues
    file_chunk_map = _load_all_chunks(collection_name)
    
    expanded = []
    seen_keys = set()

    for chunk in chunks:
        file_path = chunk["file_path"]
        start_line = chunk["start_line"]
        file_chunks = file_chunk_map.get(file_path, [])

        if not file_chunks:
            expanded.append(chunk)
            continue

        chunk_idx = next(
            (i for i, (_, meta) in enumerate(file_chunks) 
             if meta["start_line"] == start_line),
            None
        )

        if chunk_idx is None:
            expanded.append(chunk)
            continue

        start_idx = max(0, chunk_idx - window)
        end_idx = min(len(file_chunks), chunk_idx + window + 1)
        window_chunks = file_chunks[start_idx:end_idx]

        combined_content = "\n".join(doc for doc, _ in window_chunks)
        first_meta = window_chunks[0][1]
        last_meta = window_chunks[-1][1]

        key = (file_path, first_meta["start_line"])
        if key not in seen_keys:
            seen_keys.add(key)
            expanded.append({
                "content": combined_content,
                "file_path": file_path,
                "start_line": first_meta["start_line"],
                "end_line": last_meta["end_line"],
                "relevance_score": chunk["relevance_score"]
            })

    return expanded

def retrieve_chunks(
    question: str,
    collection_name: str,
    top_k: int = 10
) -> list[dict]:
    embedder = get_embedder()
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection(collection_name)
    total = collection.count()

    # ── 1. Keyword pre-filter: find chunks containing exact terms ──
    keywords = _extract_keywords(question)
    keyword_docs, keyword_metas = [], []

    for kw in keywords:
        try:
            res = collection.query(
                query_texts=[kw],
                where_document={"$contains": kw},
                n_results=min(50, total),
                include=["documents", "metadatas"]
            )
            keyword_docs.extend(res["documents"][0])
            keyword_metas.extend(res["metadatas"][0])
        except Exception:
            pass

    # ── 2. Semantic search: broad net ─────────────────────────────
    query_embedding = embedder.embed_query(question)
    sem_res = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k * 15, total),
        include=["documents", "metadatas", "distances"]
    )
    sem_docs      = sem_res["documents"][0]
    sem_metas     = sem_res["metadatas"][0]
    sem_distances = sem_res["distances"][0]

    # ── 3. Merge candidate pools, deduplicate ─────────────────────
    seen = set()
    all_docs, all_metas = [], []

    # keyword hits go first (higher priority)
    for doc, meta in zip(keyword_docs, keyword_metas):
        key = (meta["file_path"], meta["start_line"])
        if key not in seen:
            seen.add(key)
            all_docs.append(doc)
            all_metas.append(meta)

    for doc, meta in zip(sem_docs, sem_metas):
        key = (meta["file_path"], meta["start_line"])
        if key not in seen:
            seen.add(key)
            all_docs.append(doc)
            all_metas.append(meta)

    if not all_docs:
        return []

    # ── 4. BM25 over the full merged pool ─────────────────────────
    tokenized = [d.lower().split() for d in all_docs]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(question.lower().split())

    # ── 5. Semantic scores for merged pool ────────────────────────
    sem_score_map = {}
    for doc, meta, dist in zip(sem_docs, sem_metas, sem_distances):
        key = (meta["file_path"], meta["start_line"])
        sem_score_map[key] = 1 - (dist / 2)

    # ── 6. Combine scores ─────────────────────────────────────────
    bm25_max = max(bm25_scores) if max(bm25_scores) > 0 else 1
    results = []
    for i, (doc, meta) in enumerate(zip(all_docs, all_metas)):
        key = (meta["file_path"], meta["start_line"])
        sem_score = sem_score_map.get(key, 0.3)   # keyword-only hits get a base semantic score
        bm25_norm = bm25_scores[i] / bm25_max

        combined = (0.35 * sem_score) + (0.65 * bm25_norm)
        results.append({
            "content": doc,
            "file_path": meta["file_path"],
            "start_line": meta["start_line"],
            "end_line": meta["end_line"],
            "relevance_score": round(combined, 4)
        })

    # ── 7. Sort and return top_k ──────────────────────────────────
    # Expand context around each retrieved chunk
    results = expand_context(results[:top_k], collection_name, window=2)
    results.sort(key=lambda x: x["relevance_score"], reverse=True)
    return results[:top_k]


# import chromadb
# from rank_bm25 import BM25Okapi
# from src.ingestion.embedder import get_embedder

# def retrieve_chunks(
#     question: str,
#     collection_name: str,
#     top_k: int = 10
# ) -> list[dict]:
#     """
#     Hybrid retrieval: semantic search + BM25 keyword search, scores merged.
#     """
#     embedder = get_embedder()
#     client = chromadb.PersistentClient(path="./chroma_db")
#     collection = client.get_collection(collection_name)

#     total_chunks = collection.count()
#     fetch_k = min(top_k * 10, total_chunks)  # cast a wide net first

#     # ── 1. Semantic search ────────────────────────────────────────
#     query_embedding = embedder.embed_query(question)
#     semantic_results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=fetch_k,
#         include=["documents", "metadatas", "distances"]
#     )

#     docs      = semantic_results["documents"][0]
#     metadatas = semantic_results["metadatas"][0]
#     distances = semantic_results["distances"][0]

#     # ── 2. BM25 keyword search over the same candidate pool ───────
#     tokenized_docs = [doc.lower().split() for doc in docs]
#     bm25 = BM25Okapi(tokenized_docs)
#     tokenized_query = question.lower().split()
#     bm25_scores = bm25.get_scores(tokenized_query)

#     # ── 3. Normalize and merge scores ─────────────────────────────
#     # Semantic: convert cosine distance → similarity, normalize 0-1
#     semantic_scores = [1 - (d / 2) for d in distances]
#     sem_max = max(semantic_scores) or 1
#     semantic_norm = [s / sem_max for s in semantic_scores]

#     # BM25: normalize 0-1
#     bm25_max = max(bm25_scores) if max(bm25_scores) > 0 else 1
#     bm25_norm = [s / bm25_max for s in bm25_scores]

#     # Weighted combination — keyword gets higher weight for code
#     SEMANTIC_WEIGHT = 0.4
#     BM25_WEIGHT = 0.6
#     combined = [
#         (SEMANTIC_WEIGHT * s) + (BM25_WEIGHT * b)
#         for s, b in zip(semantic_norm, bm25_norm)
#     ]

#     # ── 4. Sort by combined score, return top_k ───────────────────
#     ranked = sorted(
#         zip(docs, metadatas, combined),
#         key=lambda x: x[2],
#         reverse=True
#     )[:top_k]

#     return [
#         {
#             "content": doc,
#             "file_path": meta["file_path"],
#             "start_line": meta["start_line"],
#             "end_line": meta["end_line"],
#             "relevance_score": round(score, 4)
#         }
#         for doc, meta, score in ranked
#     ]


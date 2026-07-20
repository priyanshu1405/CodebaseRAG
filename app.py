import streamlit as st
import asyncio
import httpx
import json

API_BASE = "http://127.0.0.1:8000/api/v1"

st.set_page_config(
    page_title="Codebase RAG",
    page_icon="💻",
    layout="wide"
)

st.markdown("""
<style>
.source-card{background:#f8f9fa;border:1px solid #e9ecef;border-radius:8px;padding:12px;margin-bottom:10px;}
.metric-card{text-align:center;padding:16px;border:1px solid #e9ecef;border-radius:8px;}
.metric-val{font-size:28px;font-weight:600;margin:0;}
.metric-lbl{font-size:12px;color:#6c757d;margin:0;}
.answer-box{border-left:4px solid #0d6efd;padding:12px 16px;background:#f8f9ff;border-radius:0 8px 8px 0;margin-bottom:16px;}
</style>
""", unsafe_allow_html=True)

def api_get(endpoint):
    try:
        r = httpx.get(f"{API_BASE}{endpoint}", timeout=60)
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def api_post(endpoint, data):
    try:
        r = httpx.post(f"{API_BASE}{endpoint}", json=data, timeout=120)
        return r.json()
    except Exception as e:
        return {"error": str(e)}

# Header
col1, col2 = st.columns([3, 1])
with col1:
    st.title("💻 Codebase RAG")
    st.caption("Ask natural language questions over any code repository")
with col2:
    health = api_get("/health")
    if health.get("status") == "ok":
        st.success("API online")
    else:
        st.error("API offline — start uvicorn first")

st.divider()

# Tab
tab_query, tab_ingest, tab_eval = st.tabs(["💬 Query", "📁 Ingest repo", "📊 Evaluation"])

# Query Tab
with tab_query:
    collections_res = api_get("/collections")
    collections = collections_res.get("collections", [])
    collection_names = [c["name"] for c in collections]

    if not collection_names:
        st.warning("No collections found. Ingest a repository first.")
    else:
        col1, col2 = st.columns([3, 1])
        with col1:
            selected_collection = st.selectbox(
                "Collection",
                collection_names,
                format_func=lambda n: f"{n} ({next((c['document_count'] for c in collections if c['name']==n), 0):,} chunks)"
            )
        with col2:
            top_k = st.number_input("Top K", min_value=1, max_value=20, value=10)

        question = st.text_input(
            "Your question",
            placeholder="How is the database connection managed?",
            label_visibility="collapsed"
        )

        ask = st.button("Ask ↗", type="primary", use_container_width=True)

        if ask and question.strip():
            with st.spinner("Retrieving and generating answer..."):
                result = api_post("/query", {
                    "question": question,
                    "collection_name": selected_collection,
                    "top_k": top_k
                })

            if "error" in result:
                st.error(f"Error: {result['error']}")
            elif "detail" in result:
                st.error(f"API error: {result['detail']}")
            elif "answer" not in result:
                st.error(f"Unexpected response: {result}")
            else:
                # Answer
                st.markdown("**Answer**")
                st.markdown(
                    f'<div class="answer-box">{result["answer"]}</div>',
                    unsafe_allow_html=True
                )

                # Stats row
                m1, m2, m3 = st.columns(3)
                m1.metric("Model", result.get("model", "—").title())
                m2.metric("Latency", f"{result.get('latency_ms', 0)/1000:.1f}s")
                m3.metric("Sources", len(result.get("sources", [])))

                st.divider()

                # Sources
                st.markdown("**Sources**")
                for i, source in enumerate(result.get("sources", [])):
                    with st.expander(
                        f"`{source['file_path']}` — lines {source['start_line']}–{source['end_line']} — score {source['relevance_score']:.3f}",
                        expanded=i == 0
                    ):
                        st.code(source["code_snippet"], language="csharp")

# Ingest Tab
with tab_ingest:
    st.markdown("### Index a new repository")
    st.caption("Point this at any local folder with code. The pipeline will load, split, embed, and store it in ChromaDB.")

    col1, col2 = st.columns(2)
    with col1:
        repo_path = st.text_input(
            "Repository path",
            placeholder=r"C:\Users\you\projects\my-repo"
        )
    with col2:
        collection_name = st.text_input(
            "Collection name",
            placeholder="my_repo"
        )

    extensions = st.multiselect(
        "File extensions to index",
        [".py", ".cs", ".js", ".ts", ".java", ".go", ".rs", ".cpp", ".c", ".md"],
        default=[".py", ".cs", ".js", ".ts", ".java", ".go", ".md"]
    )

    if st.button("Start ingestion ↗", type="primary", use_container_width=True):
        if not repo_path:
            st.error("Please enter a repository path.")
        else:
            with st.spinner("Ingesting... this may take several minutes for large repos."):
                result = api_post("/ingest", {
                    "repo_path": repo_path,
                    "collection_name": collection_name or None,
                    "file_extensions": extensions
                })

            if "error" in result:
                st.error(f"Ingestion failed: {result['error']}")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Files processed", result.get("files_processed", 0))
                c2.metric("Chunks created", f"{result.get('chunks_created', 0):,}")
                c3.metric("Time taken", f"{result.get('time_taken_seconds', 0):.1f}s")
                st.success(f"Collection '{result['collection_name']}' is ready to query.")

    st.divider()
    st.markdown("### Existing collections")
    if collections:
        for c in collections:
            col1, col2 = st.columns([3, 1])
            col1.write(f"**{c['name']}** — {c['document_count']:,} chunks")
            if col2.button("Delete", key=f"del_{c['name']}"):
                httpx.delete(f"{API_BASE}/collections/{c['name']}", timeout=30)
                st.rerun()
    else:
        st.info("No collections yet.")

# Evaluation Tab
with tab_eval:
    st.markdown("### LLM-as-judge evaluation")
    st.caption("Runs your evaluation questions through the full pipeline and scores answers on faithfulness, answer relevancy, and context recall.")

    if "eval_results" not in st.session_state:
        st.session_state.eval_results = None

    col1, col2 = st.columns([3, 1])
    with col1:
        eval_collection = st.selectbox(
            "Collection to evaluate",
            collection_names if collection_names else ["—"],
            key="eval_col"
        )

    if st.button("Run evaluation ↗", type="primary"):
        from src.evaluation.ragas_eval import EVAL_DATASET, JUDGE_PROMPT
        from src.generation.llm_factory import get_llm
        from src.generation.chain import run_rag_chain
        from src.api.schemas import QueryRequest
        from langchain_core.messages import HumanMessage
        import json as _json

        llm = get_llm()
        scores = {"faithfulness": [], "answer_relevancy": [], "context_recall": []}
        results = []

        progress = st.progress(0, text="Starting evaluation...")

        for i, item in enumerate(EVAL_DATASET):
            progress.progress((i) / len(EVAL_DATASET), text=f"Evaluating: {item['question'][:50]}...")
            try:
                req = QueryRequest(
                    question=item["question"],
                    collection_name=eval_collection,
                    top_k=10
                )
                result = asyncio.run(run_rag_chain(req))
                context = " | ".join([s.code_snippet for s in result.sources[:3]])

                prompt = JUDGE_PROMPT.format(
                    question=item["question"],
                    ground_truth=item["ground_truth"],
                    answer=result.answer,
                    context=context[:2000]
                )
                response = asyncio.run(llm.ainvoke([HumanMessage(content=prompt)]))
                text = response.content.strip()
                if "```" in text:
                    text = text.split("```")[1]
                    if text.startswith("json"):
                        text = text[4:]
                data = _json.loads(text.strip())

                scores["faithfulness"].append(data["faithfulness"])
                scores["answer_relevancy"].append(data["answer_relevancy"])
                scores["context_recall"].append(data["context_recall"])

                results.append({
                    "question": item["question"],
                    "answer": result.answer,
                    "faithfulness": data["faithfulness"],
                    "answer_relevancy": data["answer_relevancy"],
                    "context_recall": data["context_recall"],
                    "reasoning": data["reasoning"]
                })
            except Exception as e:
                results.append({"question": item["question"], "error": str(e)})

        progress.progress(1.0, text="Done.")
        st.session_state.eval_results = {"scores": scores, "results": results}

    if st.session_state.eval_results:
        scores = st.session_state.eval_results["scores"]
        results = st.session_state.eval_results["results"]

        def avg(lst): return sum(lst) / len(lst) if lst else 0

        f  = avg(scores["faithfulness"])
        ar = avg(scores["answer_relevancy"])
        cr = avg(scores["context_recall"])
        ov = (f + ar + cr) / 3

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Faithfulness", f"{f:.2f}")
        c2.metric("Answer Relevancy", f"{ar:.2f}")
        c3.metric("Context Recall", f"{cr:.2f}")
        c4.metric("Overall", f"{ov:.2f}")

        st.divider()
        st.markdown("**Per-question breakdown**")

        for r in results:
            if "error" in r:
                st.error(f"{r['question']} — {r['error']}")
                continue
            with st.expander(r["question"]):
                col1, col2, col3 = st.columns(3)
                col1.metric("Faithfulness", f"{r['faithfulness']:.2f}")
                col2.metric("Answer Relevancy", f"{r['answer_relevancy']:.2f}")
                col3.metric("Context Recall", f"{r['context_recall']:.2f}")
                st.caption(r["reasoning"])
                st.markdown("**Answer:**")
                st.write(r["answer"])
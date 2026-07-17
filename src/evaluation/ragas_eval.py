import asyncio
import json
from src.generation.chain import run_rag_chain
from src.api.schemas import QueryRequest
from src.generation.llm_factory import get_llm

EVAL_DATASET = [
    {
        "question": "How is the database connection opened and managed?",
        "ground_truth": "Database connections are opened using OpenDBConnection() from BaseDAL using NpgsqlConnection with using statement for proper disposal."
    },
    {
        "question": "How are SCM requests inserted into the database?",
        "ground_truth": "SCM requests are inserted using InsertScmRequest in RequestSCMDAL which executes INSERT INTO reqscm.scm_requests using NpgsqlCommand with parameters."
    },
    {
        "question": "How is error logging handled in the codebase?",
        "ground_truth": "Logging uses Log.DebugFormat with LoggerConstants for structured logging including correlation IDs and method elapsed time."
    },
    {
        "question": "What is the purpose of AbstractNpgsqlDataMapper?",
        "ground_truth": "AbstractNpgsqlDataMapper is a base DAL class that provides common database operations using NpgsqlConnection for reading and mapping data."
    },
    {
        "question": "How are SUA mappings retrieved?",
        "ground_truth": "SUA mappings are retrieved via GetSUAMappings in RequestSCMDAL which caches results in dcoSuaMappings after first DB fetch."
    }
]

JUDGE_PROMPT = """You are an evaluator for a RAG system. Score the answer on three metrics.

Question: {question}
Ground Truth: {ground_truth}
Generated Answer: {answer}
Retrieved Context: {context}

Score each metric from 0.0 to 1.0 and respond ONLY with valid JSON:
{{
    "faithfulness": <score>,
    "answer_relevancy": <score>,
    "context_recall": <score>,
    "reasoning": "<one line explanation>"
}}

Faithfulness: Is the answer supported by the context? (1.0 = fully supported)
Answer Relevancy: Does the answer address the question? (1.0 = perfectly relevant)
Context Recall: Does the context contain the information needed? (1.0 = all info present)"""


async def evaluate():
    llm = get_llm()
    scores = {"faithfulness": [], "answer_relevancy": [], "context_recall": []}

    print("Running evaluation...\n")

    for i, item in enumerate(EVAL_DATASET):
        print(f"[{i+1}/{len(EVAL_DATASET)}] {item['question'][:60]}...")
        try:
            # Get RAG answer
            req = QueryRequest(
                question=item["question"],
                collection_name="test_run",
                top_k=10
            )
            result = await run_rag_chain(req)
            context = " | ".join([s.code_snippet for s in result.sources[:3]])

            # Judge with Gemini
            from langchain_core.messages import HumanMessage
            prompt = JUDGE_PROMPT.format(
                question=item["question"],
                ground_truth=item["ground_truth"],
                answer=result.answer,
                context=context[:2000]
            )
            response = await llm.ainvoke([HumanMessage(content=prompt)])
            
            # Parse scores
            text = response.content.strip()
            # Strip markdown fences if present
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            
            data = json.loads(text.strip())
            scores["faithfulness"].append(data["faithfulness"])
            scores["answer_relevancy"].append(data["answer_relevancy"])
            scores["context_recall"].append(data["context_recall"])

            print(f"  F={data['faithfulness']:.2f} | AR={data['answer_relevancy']:.2f} | CR={data['context_recall']:.2f} | {data['reasoning']}")

        except Exception as e:
            print(f"  Error: {e}")
            continue

    # Final scores
    def avg(lst): return sum(lst) / len(lst) if lst else 0

    f  = avg(scores["faithfulness"])
    ar = avg(scores["answer_relevancy"])
    cr = avg(scores["context_recall"])
    overall = (f + ar + cr) / 3

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Faithfulness     : {f:.4f}")
    print(f"Answer Relevancy : {ar:.4f}")
    print(f"Context Recall   : {cr:.4f}")
    print("=" * 50)
    print(f"Overall Score    : {overall:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(evaluate())
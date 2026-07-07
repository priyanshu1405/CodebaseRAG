from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are an expert code assistant. You answer questions about a codebase using ONLY provided code chunks.

Rules:
   - Always cite the file and line numbers when referencing code 
   - If the answer is not in the provided chunks, say "I don't have enough context"
   - Be concise and technical
   - Format code reference as : 'filename.py' (lines X-Y)
"""

HUMAN_PROMPT = """Here are the relevant code chunks retrieved from the codebase:

{context}

Question: {question}

Answer with file and line citations:"""

def get_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT)
    ])

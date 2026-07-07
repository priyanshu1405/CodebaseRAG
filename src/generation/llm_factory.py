from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
import os 
from dotenv import load_dotenv

load_dotenv

def get_llm(provider: str = None):
    provider = provider or os.getenv("LLM_PROVIDER", "gemini")
    
    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model = "gemini-2.0-flash",
            google_api_key = os.getenv("GOOGLE_API_KEY"),
            temperature = 0
        )
    elif provider == "groq":
        return ChatGroq(
            model = "llama-3.1-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")
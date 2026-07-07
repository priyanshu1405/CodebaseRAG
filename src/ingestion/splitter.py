# This splits code into chunks and track line numbers

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

EXT_TO_LANGUAGE = {
    ".py": Language.PYTHON, 
    ".js": Language.JS,
    ".ts": Language.TS,
    ".java": Language.JAVA, 
    ".go": Language.GO,
    ".rs": Language.RUST, 
    ".cpp": Language.CPP, 
    ".c": Language.C, 
    ".cs": Language.CSHARP
}

def split_file(file_path: str, content: str, chunk_size: int = 800, chunk_overlap: int = 100) -> list[dict]:
    ext = "." + file_path.split(".")[-1]
    language = EXT_TO_LANGUAGE.get(ext)

    if language:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language = language, chunk_size = chunk_size, chunk_overlap = chunk_overlap
        )
    else:
        splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size, chunk_overlap = chunk_overlap)

    chunks = splitter.split_text(content)

    results = []
    search_start = 0
    for chunk in chunks:
        start_idx = content.find(chunk[:50], search_start)
        if start_idx == -1:
            start_idx = search_start
        start_line = content[:start_idx].count("\n") + 1
        end_line = start_line + chunk.count("\n")

        results.append({
            "file_path": file_path, 
            "content": chunk,
            "start_line": start_line,
            "end_line": end_line
        })

        search_start = start_idx + 1
    
    return results
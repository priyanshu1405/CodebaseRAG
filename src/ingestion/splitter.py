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
    ".cs": Language.CSHARP,
}

def split_file(file_path: str, content: str, chunk_size: int = 800, chunk_overlap: int = 100) -> list[dict]:
    ext = "." + file_path.split(".")[-1]
    language = EXT_TO_LANGUAGE.get(ext)

    if language:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=language, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    # Build a character-index → line-number map once, use it for all chunks
    # This is O(n) and exact, no estimation
    char_to_line = []
    line_num = 1
    for ch in content:
        char_to_line.append(line_num)
        if ch == "\n":
            line_num += 1
    total_lines = line_num

    chunks = splitter.split_text(content)
    results = []
    search_from = 0

    for chunk in chunks:
        # Find exact position of this chunk in the original content
        idx = content.find(chunk[:80], search_from)
        if idx == -1:
            idx = search_from

        start_line = char_to_line[idx] if idx < len(char_to_line) else total_lines
        end_idx = min(idx + len(chunk) - 1, len(char_to_line) - 1)
        end_line = char_to_line[end_idx]

        results.append({
            "file_path": file_path,
            "content": chunk,
            "start_line": start_line,
            "end_line": end_line
        })
        search_from = idx + 1

    return results
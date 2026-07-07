import os
from pathlib import Path

def load_repo_files(repo_path: str, extensions: list[str]) -> list[dict]:
    '''
    Go through the repo path and return a list of {file path, content} dicts
    for every file matching the given extensions.
    '''
    repo_path = Path(repo_path)
    skip_dirs = {".git", "node_modules", "codebase-rag", "__pycache__", ".venv", "dist", "build", "codebase-rag"}
    files = []

    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in skip_dirs]

        for filename in filenames:
            if any(filename.endswith(ext) for ext in extensions):
                full_path = Path(root)/filename
                try:
                    content = full_path.read_text(encoding = "utf-8", errors = "ignore")    
                    if content.strip():
                        files.append({
                            "file_path": str(full_path.relative_to(repo_path)),
                            "content": content
                        })
                except Exception as e:
                    print(f"Skipped {full_path}: {e}")
    return files
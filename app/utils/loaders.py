import os, glob
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.schema import Document

def load_documents(input_dir: str) -> List[Document]:
    if not os.path.exists(input_dir):
        return []
    docs = []
    for path in glob.glob(os.path.join(input_dir, "**/*"), recursive=True):
        if os.path.isdir(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(path)
                docs.extend(loader.load())
            elif ext in [".txt", ".md"]:
                loader = TextLoader(path, encoding="utf-8")
                docs.extend(loader.load())
        except Exception as e:
            print(f"[load_documents] Skipped {path}: {e}")
    return docs

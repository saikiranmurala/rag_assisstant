import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from app.utils.env import get_settings

_embedder = None

def embedder():
    global _embedder
    if _embedder is None:
        model_name = get_settings().EMBEDDING_MODEL
        _embedder = SentenceTransformerEmbeddings(model_name=model_name)
    return _embedder

def get_or_create_vectorstore(persist_dir: str, recreate: bool = False) -> Chroma:
    if recreate and os.path.exists(persist_dir):
        import shutil
        shutil.rmtree(persist_dir)
    os.makedirs(persist_dir, exist_ok=True)
    return Chroma(
        embedding_function=embedder(),
        persist_directory=persist_dir
    )

# rag.py
import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.utils.vectorstore import get_or_create_vectorstore
from langchain.docstore.document import Document

VECTORSTORE_DIR = "vectorstore"

class RAGPipeline:
    def __init__(self):
        # Ensure vectorstore directory exists
        os.makedirs(VECTORSTORE_DIR, exist_ok=True)
        # Initialize vectorstore with persistence
        self.db = get_or_create_vectorstore(persist_dir=VECTORSTORE_DIR)

    def ingest(self, file_path: str):
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(file_path)
            else:
                loader = TextLoader(file_path, encoding="utf-8")
            docs: List[Document] = loader.load()
        except Exception as e:
            raise Exception(f"Failed to load document: {e}")

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        split_docs = splitter.split_documents(docs)

        # Add to vectorstore
        try:
            self.db.add_documents(split_docs)
        except Exception as e:
            raise Exception(f"Failed to add documents to vectorstore: {e}")

    def query(self, query: str, top_k: int = 4) -> str:
        """Return a single clean answer without repeated questions."""
        try:
            retriever = self.db.as_retriever(search_kwargs={"k": top_k})
            results: List[Document] = retriever.get_relevant_documents(query)
        except Exception as e:
            raise Exception(f"Query failed: {e}")

        # Remove duplicates and combine
        seen = set()
        answer_chunks = []
        for doc in results:
            text = doc.page_content.strip()
            if text not in seen:
                seen.add(text)
                answer_chunks.append(text)

        # Join into a single string
        answer = " ".join(answer_chunks)
        return answer

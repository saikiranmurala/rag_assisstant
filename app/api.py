# main.py
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from app.core.rag import RAGPipeline
from app.utils.vectorstore import get_or_create_vectorstore

app = FastAPI(title="RAG Study Assistant (Gemini)")

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize vectorstore and RAG pipeline
vectorstore = get_or_create_vectorstore(persist_dir="vectorstore")
rag = RAGPipeline()

# Directory to save uploaded files
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 4

@app.post("/query")
async def query(req: QueryRequest):
    try:
        answer = rag.query(req.query, top_k=req.top_k)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}

@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    """Ingest uploaded PDFs/TXT/MD into the vectorstore"""
    filenames = []
    errors = []
    for file in files:
        try:
            file_path = os.path.join(UPLOAD_DIR, file.filename)
            with open(file_path, "wb") as f:
                f.write(await file.read())
            rag.ingest(file_path)
            filenames.append(file.filename)
        except Exception as e:
            errors.append({"file": file.filename, "error": str(e)})
    return {"files": filenames, "errors": errors}

@app.get("/health")
def health():
    return {"ok": True}

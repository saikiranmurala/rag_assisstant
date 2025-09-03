import argparse
from app.core.rag import RAGPipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw", help="Folder with source files")
    parser.add_argument("--persist", default="storage/vectorstore", help="Chroma persist dir")
    args = parser.parse_args()

    rag = RAGPipeline()
    print("Rebuilding vector store from:", args.input)
    rag.rebuild()
    print("Ingestion complete.")

if __name__ == "__main__":
    main()

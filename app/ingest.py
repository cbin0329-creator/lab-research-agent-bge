from __future__ import annotations

import argparse
from pathlib import Path
from langchain_core.documents import Document
from app.config import settings
from app.loaders import load_documents_from_dir
from app.splitter import split_documents
from app.utils import write_jsonl
from app.vectorstore import build_vectorstore

def save_processed_chunks(chunks: list[Document]) -> Path:
    output = settings.processed_dir / "chunks.jsonl"
    write_jsonl(output, [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks])
    return output

def ingest(reset: bool = False) -> dict:
    settings.ensure_dirs()
    documents = load_documents_from_dir(settings.raw_data_dir)
    chunks = split_documents(documents)
    chunks_file = save_processed_chunks(chunks)
    build_vectorstore(chunks, reset=reset)
    summary = {"documents_loaded": len(documents), "chunks_created": len(chunks), "vectorstore_dir": str(settings.chroma_dir), "processed_chunks_file": str(chunks_file)}
    print("[INGEST]", summary)
    return summary

def main() -> None:
    parser = argparse.ArgumentParser(description="Build local RAG knowledge base from data/raw.")
    parser.add_argument("--reset", action="store_true", help="Clear old Chroma index before rebuilding.")
    args = parser.parse_args()
    ingest(reset=args.reset)

if __name__ == "__main__":
    main()

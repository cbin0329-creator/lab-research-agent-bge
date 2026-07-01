from __future__ import annotations

import shutil
from typing import Any
from langchain_chroma import Chroma
from langchain_core.documents import Document
from app.config import settings
from app.embeddings import get_embeddings

def reset_vectorstore() -> None:
    if settings.chroma_dir.exists():
        shutil.rmtree(settings.chroma_dir)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)

def get_vectorstore() -> Chroma:
    return Chroma(collection_name=settings.chroma_collection, persist_directory=str(settings.chroma_dir), embedding_function=get_embeddings())

def build_vectorstore(chunks: list[Document], reset: bool = False) -> Chroma:
    if reset:
        reset_vectorstore()
    if not chunks:
        return get_vectorstore()
    return Chroma.from_documents(documents=chunks, embedding=get_embeddings(), collection_name=settings.chroma_collection, persist_directory=str(settings.chroma_dir))

def make_filter(paper_id: str | None = None) -> dict[str, Any] | None:
    if not paper_id:
        return None
    return {"paper_id": paper_id}

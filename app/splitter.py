from __future__ import annotations

import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import settings

def get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n# ", "\n## ", "\n### ", "\n\n", "\n", "。", ". ", " ", ""],
    )

def _chunk_id(metadata: dict, index: int, content: str) -> str:
    paper_id = str(metadata.get("paper_id", "unknown"))
    digest = hashlib.md5(content.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"{paper_id}_{index:05d}_{digest}"

def split_documents(documents: list[Document]) -> list[Document]:
    chunks = get_text_splitter().split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = _chunk_id(chunk.metadata, index, chunk.page_content)
    return chunks

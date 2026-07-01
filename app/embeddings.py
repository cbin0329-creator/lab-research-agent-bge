from __future__ import annotations

import hashlib
import math
from typing import List
from langchain_core.embeddings import Embeddings
from app.config import settings

class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = 384):
        self.dim = dim
    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = text.lower().split()
        if not tokens:
            return vec
        for token in tokens:
            h = int(hashlib.md5(token.encode("utf-8", errors="ignore")).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 1) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]
    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

def get_embeddings() -> Embeddings:
    provider = settings.embedding_provider
    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY.")
        from langchain_openai import OpenAIEmbeddings
        kwargs = {"model": settings.openai_embedding_model, "api_key": settings.openai_api_key}
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        return OpenAIEmbeddings(**kwargs)
    if provider == "bge":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=settings.bge_model_name,
            model_kwargs={"device": settings.bge_device},
            encode_kwargs={"normalize_embeddings": settings.bge_normalize},
        )
    if provider == "hashing":
        return HashingEmbeddings()
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {provider}.")

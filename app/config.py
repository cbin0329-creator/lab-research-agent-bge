from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}

@dataclass(frozen=True)
class Settings:
    raw_data_dir: Path = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
    processed_dir: Path = Path(os.getenv("PROCESSED_DIR", "data/processed"))
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", "chroma_db"))
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "lab_research_agent")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "180"))
    top_k: int = int(os.getenv("TOP_K", "5"))

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "bge").lower()
    bge_model_name: str = os.getenv("BGE_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
    bge_device: str = os.getenv("BGE_DEVICE", "cpu")
    bge_normalize: bool = _bool_env("BGE_NORMALIZE", True)

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "deepseek-chat")
    openai_temperature: float = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    def ensure_dirs(self) -> None:
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

settings = Settings()
settings.ensure_dirs()

from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field

class IngestRequest(BaseModel):
    reset: bool = True

class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_created: int
    vectorstore_dir: str
    processed_chunks_file: str

class SearchRequest(BaseModel):
    question: str
    top_k: int | None = None
    paper_id: str | None = None

class SearchResponse(BaseModel):
    question: str
    results: list[dict[str, Any]]

class AnswerRequest(BaseModel):
    question: str
    top_k: int | None = None
    paper_id: str | None = None

class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict[str, Any]]

class AgentRequest(BaseModel):
    question: str
    top_k: int | None = None
    paper_id: str | None = None

class AgentResponse(BaseModel):
    route: str
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    debug: Any = None

class MetricScanRequest(BaseModel):
    metric: str
    paper_id: str | None = None
    max_hits: int = 20

class MetricScanResponse(BaseModel):
    metric: str
    paper_id: str | None = None
    hits: list[dict[str, Any]]
    count: int

class UploadResponse(BaseModel):
    message: str
    saved_path: str
    next_step: str

class PaperInfo(BaseModel):
    paper_id: str
    title: str | None = None
    raw_dir: str
    files: list[str]
    metadata: dict[str, Any]

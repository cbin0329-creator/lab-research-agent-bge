from __future__ import annotations

from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile
from app.agent import run_agent
from app.config import settings
from app.ingest import ingest
from app.rag import answer_question, search_documents
from app.schemas import AgentRequest, AgentResponse, AnswerRequest, AnswerResponse, IngestRequest, IngestResponse, MetricScanRequest, MetricScanResponse, PaperInfo, SearchRequest, SearchResponse, UploadResponse
from app.tools import scan_metric_occurrences
from app.utils import read_json

app = FastAPI(title="Lab Research Agent BGE", description="FastAPI + LangChain + BGE + Chroma research knowledge base Agent.", version="1.0.0")

@app.get("/")
def home():
    return {"message": "Lab Research Agent BGE is running.", "docs": "/docs", "embedding_provider": settings.embedding_provider, "bge_model_name": settings.bge_model_name, "llm_model": settings.openai_model, "llm_base_url": settings.openai_base_url}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(request: IngestRequest):
    return IngestResponse(**ingest(reset=request.reset))

@app.post("/rag/search", response_model=SearchResponse)
def rag_search(request: SearchRequest):
    results = search_documents(request.question, top_k=request.top_k, paper_id=request.paper_id)
    return SearchResponse(question=request.question, results=results)

@app.post("/rag/answer", response_model=AnswerResponse)
def rag_answer(request: AnswerRequest):
    result = answer_question(request.question, top_k=request.top_k, paper_id=request.paper_id)
    return AnswerResponse(question=request.question, answer=result["answer"], sources=result["sources"])

@app.post("/agent/chat", response_model=AgentResponse)
def agent_chat(request: AgentRequest):
    return AgentResponse(**run_agent(request.question, top_k=request.top_k, paper_id=request.paper_id))

@app.post("/tools/metrics", response_model=MetricScanResponse)
def metrics_scan(request: MetricScanRequest):
    result = scan_metric_occurrences(metric=request.metric, paper_id=request.paper_id, max_hits=request.max_hits)
    return MetricScanResponse(**result)

@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...), paper_id: str = Form(...)):
    folder = settings.raw_data_dir / paper_id
    folder.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "uploaded_file").name
    output_path = folder / safe_name
    output_path.write_bytes(await file.read())
    return UploadResponse(message="File uploaded successfully.", saved_path=str(output_path), next_step="Run POST /ingest with reset=true or python -m app.ingest --reset to update the knowledge base.")

@app.get("/papers", response_model=list[PaperInfo])
def list_papers():
    papers = []
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    for folder in settings.raw_data_dir.iterdir():
        if not folder.is_dir():
            continue
        metadata = read_json(folder / "metadata.json")
        paper_id = metadata.get("paper_id", folder.name)
        files = [p.name for p in folder.iterdir() if p.is_file()]
        papers.append(PaperInfo(paper_id=paper_id, title=metadata.get("title"), raw_dir=str(folder), files=files, metadata=metadata))
    return papers

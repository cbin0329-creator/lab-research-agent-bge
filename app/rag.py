from __future__ import annotations

from langchain_core.documents import Document
from app.config import settings
from app.llm import run_llm_or_fallback
from app.prompts import RAG_PROMPT, WRITING_PROMPT
from app.vectorstore import get_vectorstore, make_filter

def _format_context(docs: list[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata
        parts.append(
            f"[资料{i}]\n"
            f"title: {meta.get('title', meta.get('paper_id', 'unknown'))}\n"
            f"source: {meta.get('source_file', 'unknown')}\n"
            f"page: {meta.get('page', '')}\n"
            f"chunk_id: {meta.get('chunk_id', '')}\n"
            f"content:\n{doc.page_content}\n"
        )
    return "\n---\n".join(parts)

def search_documents(question: str, top_k: int | None = None, paper_id: str | None = None) -> list[dict]:
    k = top_k or settings.top_k
    results = get_vectorstore().similarity_search_with_score(question, k=k, filter=make_filter(paper_id))
    return [{"content": doc.page_content, "metadata": doc.metadata, "score": float(score)} for doc, score in results]

def answer_question(question: str, top_k: int | None = None, paper_id: str | None = None, writing_mode: bool = False) -> dict:
    raw_results = search_documents(question, top_k=top_k, paper_id=paper_id)
    docs = [Document(page_content=item["content"], metadata=item["metadata"]) for item in raw_results]
    context = _format_context(docs)
    if not docs:
        return {"answer": "本地知识库没有检索到相关资料。请确认是否已经运行 python -m app.ingest --reset，并检查 data/raw 是否有资料。", "sources": []}
    prompt = WRITING_PROMPT if writing_mode else RAG_PROMPT
    fallback = "当前未配置 OPENAI_API_KEY，因此先返回本地知识库检索到的相关资料。\n\n" + context
    answer = run_llm_or_fallback(prompt, {"question": question, "context": context}, fallback)
    return {"answer": answer, "sources": raw_results}

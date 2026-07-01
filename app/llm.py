from __future__ import annotations
from langchain_core.prompts import ChatPromptTemplate
from app.config import settings

def get_chat_model():
    if not settings.openai_api_key:
        return None
    from langchain_openai import ChatOpenAI
    kwargs = {"model": settings.openai_model, "temperature": settings.openai_temperature, "api_key": settings.openai_api_key}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return ChatOpenAI(**kwargs)

def run_llm_or_fallback(prompt: ChatPromptTemplate, variables: dict, fallback: str) -> str:
    model = get_chat_model()
    if model is None:
        return fallback
    result = (prompt | model).invoke(variables)
    return getattr(result, "content", str(result))

def general_chat(question: str) -> str:
    model = get_chat_model()
    if model is None:
        return "当前未配置 OPENAI_API_KEY，因此无法调用在线大模型生成普通回答。本项目的 RAG 检索仍可使用本地 BGE + Chroma 完成。"
    result = model.invoke(question)
    return getattr(result, "content", str(result))

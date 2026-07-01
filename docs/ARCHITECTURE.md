# Architecture

## Build Pipeline

```text
python -m app.ingest --reset
↓
load_documents_from_dir()
↓
split_documents()
↓
build_vectorstore()
↓
BGE Embedding
↓
Chroma
```

## QA Pipeline

```text
POST /agent/chat
↓
run_agent()
↓
RAG / Tools / LLM fallback
```

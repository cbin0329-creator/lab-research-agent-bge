# Lab Research Agent BGE

A local RAG Agent system for research document management, built with **FastAPI**, **LangChain**, **BGE Embedding**, and **Chroma**.

本项目是一个面向课题组科研资料管理的本地 RAG Agent 系统，支持论文、专利、实验记录、投稿材料等多类型文档的统一入库、语义检索、问答生成、科研指标扫描与写作辅助。系统采用 BGE 作为本地 Embedding 模型，使用 Chroma 进行向量持久化存储，并通过 FastAPI 提供完整的后端接口服务。

## Features

- **Local Research Knowledge Base**：支持将论文、专利、实验记录、投稿材料等本地资料构建为可检索知识库。
- **Multi-format Document Loading**：支持 PDF、Word、TXT、Markdown、LaTeX、Excel 等多种文件格式。
- **BGE-based Embedding**：默认使用 `BAAI/bge-small-zh-v1.5` 进行本地向量化，不依赖云端 Embedding 服务。
- **Chroma Vector Store**：使用 Chroma 对文本 chunk、embedding 和 metadata 进行本地持久化存储。
- **RAG Question Answering**：基于语义检索结果构造上下文，并调用 OpenAI-Compatible LLM 生成回答。
- **Agent Router**：根据用户问题自动路由到论文问答、跨文档检索、写作辅助、指标扫描或普通问答流程。
- **Research Metric Scanner**：支持对 mAP50、mAP50:95、Params、GFLOPs、FPS、Latency 等科研指标进行全文扫描与定位。
- **OpenAI-Compatible LLM Layer**：支持通过 `base_url` 切换 GPT、DeepSeek 等兼容 OpenAI API 的大模型服务。
- **FastAPI Backend**：提供 `/docs` 在线接口文档，便于调试和演示。
- **Docker Support**：提供 Dockerfile 和 docker-compose 配置，便于部署与复现。

## Tech Stack

- Python
- FastAPI
- LangChain
- BGE Embedding
- Chroma
- Pydantic
- Docker
- OpenAI-Compatible API

## Project Structure

```text
lab-research-agent-bge/
├── app/
│   ├── config.py          # Project configuration and environment variables
│   ├── loaders.py         # Multi-format document loaders
│   ├── splitter.py        # Text chunking logic
│   ├── embeddings.py      # BGE / OpenAI / Hashing embedding providers
│   ├── vectorstore.py     # Chroma vector store construction and retrieval
│   ├── ingest.py          # Knowledge base building pipeline
│   ├── rag.py             # RAG retrieval and answer generation
│   ├── agent.py           # Lightweight Agent Router
│   ├── tools.py           # Research metric scanning tools
│   ├── llm.py             # OpenAI-compatible LLM calling layer
│   ├── schemas.py         # Pydantic request / response schemas
│   └── main.py            # FastAPI application entry point
├── data/
│   ├── raw/               # Raw research documents
│   └── processed/         # Processed chunks
├── docs/                  # Project documentation
├── examples/              # Example metadata files
├── scripts/               # Utility scripts
├── tests/                 # Unit tests
├── .env.example           # Environment variable template
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## System Workflow

```text
Research documents
        ↓
Document loading
        ↓
LangChain Document conversion
        ↓
Text chunking
        ↓
BGE embedding
        ↓
Chroma vector storage
        ↓
User question
        ↓
Agent Router
        ↓
RAG retrieval / metric scanning / writing assistance
        ↓
LLM generation or fallback context return
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Create environment file

```bash
cp .env.example .env
```

For DeepSeek, configure `.env` as follows:

```env
EMBEDDING_PROVIDER=bge
BGE_MODEL_NAME=BAAI/bge-small-zh-v1.5
BGE_DEVICE=cpu
BGE_NORMALIZE=true

OPENAI_API_KEY=your_deepseek_api_key
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_MODEL=deepseek-chat
OPENAI_TEMPERATURE=0.2
```

For OpenAI, configure:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
OPENAI_TEMPERATURE=0.2
```

> Do not commit `.env` to GitHub. Use `.env.example` as the public template.

### 3. Create demo data

```bash
python -m scripts.create_demo_data
```

### 4. Build the local knowledge base

```bash
python -m app.ingest --reset
```

This command will load documents from `data/raw`, split them into chunks, generate embeddings with BGE, and store them in Chroma.

### 5. Start the FastAPI service

```bash
uvicorn app.main:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service status |
| GET | `/health` | Health check |
| POST | `/ingest` | Build or rebuild the knowledge base |
| POST | `/rag/search` | Retrieve relevant document chunks |
| POST | `/rag/answer` | Retrieve context and generate an answer |
| POST | `/agent/chat` | Main Agent entry point |
| POST | `/tools/metrics` | Scan research metrics in local documents |
| POST | `/documents/upload` | Upload documents to the local knowledge base |
| GET | `/papers` | List available paper folders and metadata |

## Example Request

### Agent Chat

```json
{
  "question": "LFC-YOLO 的核心创新是什么？",
  "top_k": 5,
  "paper_id": "demo_lfc_yolo"
}
```

### Metric Scan

```json
{
  "metric": "mAP50",
  "paper_id": "demo_lfc_yolo",
  "max_hits": 20
}
```

## Core Modules

### Document Loading

The system supports multiple file formats and converts them into LangChain `Document` objects with metadata such as `paper_id`, `title`, `source_file`, `file_type`, and `page`.

### Text Splitting

Documents are split into smaller chunks using `RecursiveCharacterTextSplitter`. Each chunk is assigned a unique `chunk_id` to support traceability.

### Embedding and Vector Storage

The default embedding provider is BGE. Chunks are embedded and stored in Chroma for local semantic retrieval.

### RAG Pipeline

For each user query, the system retrieves the most relevant chunks from Chroma, formats them as context, and passes them to the LLM. If no API key is configured, the system returns the retrieved context as fallback output.

### Agent Router

The Agent Router classifies user questions into different task types:

- research paper question answering
- multi-document question answering
- paper comparison
- academic writing assistance
- metric scanning
- general chat

### Research Metric Scanner

The metric scanner searches processed chunks for common research indicators such as:

- mAP50
- mAP50:95
- AP50
- Params
- GFLOPs
- FPS
- Latency

This is useful for checking experimental consistency in papers, patents, and reports.

## Docker Usage

Build and run with Docker Compose:

```bash
docker-compose up --build
```

Then open:

```text
http://127.0.0.1:8000/docs
```

## Security Notes

The following files and folders should not be uploaded to GitHub:

```text
.env
chroma_db/
data/raw/
data/processed/
```

Only `.env.example` should be committed as the configuration template.

## Project Highlights

This project demonstrates a complete RAG application workflow, including document ingestion, vector storage, semantic retrieval, prompt construction, LLM generation, tool invocation, and API service deployment. It is designed for research-oriented knowledge management scenarios and can be extended to support more LLM providers, frontend interfaces, permission control, and team-level document collaboration.

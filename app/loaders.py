from __future__ import annotations

from pathlib import Path
from typing import Iterable
import openpyxl
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from app.utils import flatten_metadata, read_json, safe_paper_id

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".tex", ".xlsx", ".xls"}

def _metadata_for_file(path: Path, raw_dir: Path) -> dict:
    try:
        relative = path.relative_to(raw_dir)
        paper_folder = raw_dir / relative.parts[0]
    except Exception:
        paper_folder = path.parent
    metadata = read_json(paper_folder / "metadata.json")
    if "paper_id" not in metadata:
        metadata["paper_id"] = safe_paper_id(paper_folder)
    metadata.setdefault("title", metadata.get("paper_id"))
    metadata["raw_dir"] = str(paper_folder)
    metadata["source_file"] = str(path)
    metadata["file_name"] = path.name
    metadata["file_type"] = path.suffix.lower()
    return flatten_metadata(metadata)

def _load_excel(path: Path, base_metadata: dict) -> list[Document]:
    workbook = openpyxl.load_workbook(path, data_only=True)
    docs = []
    for sheet_name in workbook.sheetnames:
        ws = workbook[sheet_name]
        lines = []
        for row in ws.iter_rows(values_only=True):
            values = [str(cell) if cell is not None else "" for cell in row]
            if any(v.strip() for v in values):
                lines.append("\t".join(values).strip())
        content = "\n".join(lines).strip()
        if content:
            metadata = dict(base_metadata)
            metadata["sheet_name"] = sheet_name
            docs.append(Document(page_content=content, metadata=metadata))
    return docs

def load_one_file(path: Path, raw_dir: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return []
    base_metadata = _metadata_for_file(path, raw_dir)
    if suffix == ".pdf":
        docs = PyPDFLoader(str(path)).load()
        for doc in docs:
            doc.metadata.update(base_metadata)
            if "page" in doc.metadata:
                doc.metadata["page"] = int(doc.metadata["page"]) + 1
        return docs
    if suffix == ".docx":
        docs = Docx2txtLoader(str(path)).load()
        for doc in docs:
            doc.metadata.update(base_metadata)
        return docs
    if suffix in {".txt", ".md", ".tex"}:
        docs = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()
        for doc in docs:
            doc.metadata.update(base_metadata)
        return docs
    if suffix in {".xlsx", ".xls"}:
        return _load_excel(path, base_metadata)
    return []

def iter_source_files(raw_dir: Path) -> Iterable[Path]:
    for path in raw_dir.rglob("*"):
        if path.is_file() and path.name != "metadata.json" and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path

def load_documents_from_dir(raw_dir: Path) -> list[Document]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    documents = []
    for path in iter_source_files(raw_dir):
        try:
            documents.extend(load_one_file(path, raw_dir))
        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
    return documents

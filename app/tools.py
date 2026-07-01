from __future__ import annotations

import re
from typing import Any
from app.config import settings
from app.utils import read_jsonl

METRIC_ALIASES = {
    "map50": ["mAP50", "mAP@0.5", "AP50", "mAP_50"],
    "map50:95": ["mAP50:95", "mAP@0.5:0.95"],
    "params": ["Params", "参数量", "parameters"],
    "flops": ["FLOPs", "GFLOPs", "计算量"],
    "gflops": ["GFLOPs", "FLOPs", "计算量"],
    "fps": ["FPS", "帧率"],
    "latency": ["Latency", "延迟"],
}

def _metric_patterns(metric: str) -> list[str]:
    return [re.escape(alias) for alias in METRIC_ALIASES.get(metric.lower(), [metric])]

def scan_metric_occurrences(metric: str, paper_id: str | None = None, max_hits: int = 20) -> dict[str, Any]:
    records = read_jsonl(settings.processed_dir / "chunks.jsonl")
    patterns = _metric_patterns(metric)
    hits = []
    for record in records:
        metadata = record.get("metadata", {})
        if paper_id and metadata.get("paper_id") != paper_id:
            continue
        content = record.get("page_content", "")
        for pattern in patterns:
            for match in re.finditer(pattern, content, flags=re.IGNORECASE):
                start = max(0, match.start() - 80)
                end = min(len(content), match.end() + 80)
                hits.append({"metric": metric, "matched_text": match.group(0), "snippet": content[start:end].replace("\n", " "), "metadata": metadata})
                if len(hits) >= max_hits:
                    return {"metric": metric, "paper_id": paper_id, "hits": hits, "count": len(hits)}
    return {"metric": metric, "paper_id": paper_id, "hits": hits, "count": len(hits)}

def scan_common_research_metrics(paper_id: str | None = None) -> dict[str, Any]:
    return {m: scan_metric_occurrences(m, paper_id=paper_id, max_hits=10) for m in ["mAP50", "mAP50:95", "Params", "GFLOPs", "FPS", "Latency"]}

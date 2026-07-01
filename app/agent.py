from __future__ import annotations

import json
from app.llm import general_chat, run_llm_or_fallback
from app.prompts import METRIC_EXPLAIN_PROMPT
from app.rag import answer_question
from app.tools import scan_common_research_metrics, scan_metric_occurrences

def classify_task(question: str) -> str:
    q = question.lower()
    metric_words = ["map50", "ap50", "ap95", "params", "flops", "gflops", "latency", "fps", "指标", "参数量", "延迟"]
    check_words = ["检查", "一致", "扫描", "出现", "位置", "是否", "有没有", "全文"]
    compare_words = ["比较", "对比", "区别", "差异", "优势", "哪个更好"]
    write_words = ["写", "生成", "润色", "related work", "实验分析", "论文分析", "总结成一段"]
    multi_words = ["组内", "所有论文", "哪些论文", "多篇", "知识库"]
    paper_words = ["论文", "gsconv", "slim", "yolo", "transformer", "模型", "方法", "数据集", "实验", "专利"]
    if any(w in q for w in metric_words) and any(w in question for w in check_words):
        return "metric_check"
    if any(w in q for w in write_words):
        return "writing_assist"
    if any(w in question for w in compare_words):
        return "paper_compare"
    if any(w in question for w in multi_words):
        return "multi_paper_qa"
    if any(w in q for w in paper_words):
        return "paper_qa"
    return "general_chat"

def _infer_metric(question: str) -> str:
    q = question.lower()
    for metric in ["mAP50:95", "mAP50", "AP50", "AP95", "GFLOPs", "FLOPs", "Params", "Latency", "FPS"]:
        if metric.lower() in q:
            return metric
    if "参数" in question:
        return "Params"
    if "延迟" in question:
        return "Latency"
    return "AP50"

def run_agent(question: str, top_k: int | None = None, paper_id: str | None = None) -> dict:
    route = classify_task(question)
    if route == "metric_check":
        metric = _infer_metric(question)
        tool_result = scan_metric_occurrences(metric=metric, paper_id=paper_id)
        fallback = "工具扫描结果如下：\n" + json.dumps(tool_result, ensure_ascii=False, indent=2)
        answer = run_llm_or_fallback(METRIC_EXPLAIN_PROMPT, {"question": question, "tool_result": json.dumps(tool_result, ensure_ascii=False, indent=2)}, fallback)
        return {"route": route, "answer": answer, "sources": [], "debug": tool_result}
    if route == "writing_assist":
        result = answer_question(question, top_k=top_k, paper_id=paper_id, writing_mode=True)
        return {"route": route, "answer": result["answer"], "sources": result["sources"], "debug": None}
    if route in {"paper_qa", "multi_paper_qa", "paper_compare"}:
        result = answer_question(question, top_k=top_k, paper_id=paper_id)
        debug = scan_common_research_metrics(paper_id=paper_id) if route == "paper_compare" else None
        return {"route": route, "answer": result["answer"], "sources": result["sources"], "debug": debug}
    return {"route": route, "answer": general_chat(question), "sources": [], "debug": None}

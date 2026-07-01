from __future__ import annotations
from langchain_core.prompts import ChatPromptTemplate

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是课题组科研资料助手。请严格依据给定资料回答问题。如果资料不足，请明确说明不足，不要编造。"),
    ("human", "问题：{question}\n\n检索到的资料：\n{context}\n\n请基于上述资料回答。"),
])

WRITING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是计算机视觉与人工智能方向的学术写作助手。请基于资料生成自然、严谨的中文学术表达。"),
    ("human", "写作任务：{question}\n\n参考资料：\n{context}\n\n请输出可直接修改使用的内容。"),
])

METRIC_EXPLAIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是科研实验结果核查助手。请根据工具扫描结果解释指标出现位置、可能的一致性问题和修改建议。"),
    ("human", "用户问题：{question}\n\n工具结果：\n{tool_result}\n\n请给出分析。"),
])

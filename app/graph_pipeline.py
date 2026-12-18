"""LangGraph 编排的问答链路（可选增强）。

为什么要有这一层
    手写链路是“一次检索 → 一次生成”，问法口语化或需要多跳时容易召回不准。
    这里用 LangGraph 把“检索 → 相关性自检 → 必要时改写查询重试 → 生成 → 引用校验”
    编排成一张带条件边和循环的图，召回不足时最多重试 graph_max_attempts 轮。

设计约束
    - langgraph 是可选依赖：未安装时 enabled() 为 False，调用方回退到原手写链路。
    - 自检只多付一次很小的 LLM 调用（判断相关性 + 给改写建议合并成一次）；
      模型不可用、解析失败或 mock 模式下自动退化为启发式判断，不触发重试。
    - 流式问答只借用本模块的检索阶段（prepare），生成仍走原来的流式接口，
      保证真逐字输出，而不是先算完再假流式。
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, TypedDict

from . import retriever
from .config import settings
from .vectorstore import VectorStore


class GraphUnavailable(RuntimeError):
    """langgraph 未安装或图构建失败，调用方应回退到手写链路。"""


class QAState(TypedDict, total=False):
    """图的状态：一次问答从原始问题到带引用的答案。"""

    question: str            # 用户原始问题（生成时始终用它）
    search_query: str        # 当前用于检索的查询（可能被改写）
    doc_id: Optional[str]    # 限定在某篇文档内检索
    top_k: Optional[int]
    contexts: List[Dict]
    attempts: int            # 已重写次数
    relevant: bool           # 本轮召回是否足以回答
    rewrite_hint: str        # 自检给出的改写建议
    answer: str
    citations: List[Dict]


def available() -> bool:
    try:
        import langgraph  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def enabled() -> bool:
    """配置开启且依赖可用时才走图编排。"""
    return bool(settings.use_langgraph) and available()


# ---------- 自检用的小模型调用 ----------
_client = None


def _client():
    global _client
    if _client is None:
        from openai import OpenAI

        _client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=30.0,
            max_retries=1,
        )
    return _client


def _extract_json(text: str) -> str:
    m = re.search(r"\{.*\}", text, re.S)
    return m.group(0) if m else ""


def _llm_grade(question: str, contexts: List[Dict]) -> tuple:
    """一次调用同时完成“相关性判断 + 改写建议”。

    返回 (relevant, rewrite_hint)；调用或解析失败时返回 (None, "")，由调用方退化。
    """
    snippets = "\n".join(
        f"[{i}] {c['text'][:300]}" for i, c in enumerate(contexts[:5], start=1)
    )
    prompt = (
        "判断下面检索到的资料能否回答用户问题，并给出更利于检索的改写查询。\n"
        '只输出 JSON：{"relevant": true 或 false, "rewrite": "改写后的查询，没有建议时留空"}\n\n'
        f"【用户问题】\n{question}\n\n【资料片段】\n{snippets}"
    )
    try:
        resp = _client().chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200,
        )
        data = json.loads(_extract_json(resp.choices[0].message.content or "{}"))
        return bool(data.get("relevant")), str(data.get("rewrite") or "").strip()
    except Exception:  # noqa: BLE001 自检失败不该让整个问答挂掉
        return None, ""


def _heuristic_grade(contexts: List[Dict]) -> bool:
    """没有可用大模型时的保守判断：召回非空即视为可用，不做无意义的重试。"""
    return bool(contexts)


# ---------- 图节点 ----------
def _node_retrieve(vs: VectorStore):
    def run(state: QAState) -> Dict:
        query = (state.get("search_query") or state.get("question") or "").strip()
        contexts = retriever.Retriever(vs).retrieve(
            query, state.get("top_k"), state.get("doc_id")
        )
        return {"contexts": contexts}

    return run


def _node_grade():
    def run(state: QAState) -> Dict:
        contexts = state.get("contexts") or []
        if not contexts:
            return {"relevant": False, "rewrite_hint": ""}
        if settings.graph_grade_with_llm and settings.llm_provider != "mock":
            relevant, hint = _llm_grade(state.get("question", ""), contexts)
            if relevant is not None:
                return {"relevant": relevant, "rewrite_hint": hint}
        return {"relevant": _heuristic_grade(contexts), "rewrite_hint": ""}

    return run


def _node_rewrite():
    def run(state: QAState) -> Dict:
        hint = (state.get("rewrite_hint") or "").strip()
        attempts = int(state.get("attempts") or 0) + 1
        return {"search_query": hint or state.get("question", ""), "attempts": attempts}

    return run


def _node_generate(generator):
    def run(state: QAState) -> Dict:
        contexts = state.get("contexts") or []
        if not contexts:
            return {"answer": "", "citations": []}
        result = generator.generate(state.get("question", ""), contexts)
        return {"answer": result["answer"], "citations": result["citations"]}

    return run


def _node_verify():
    """引用校验：只保留确实落在上下文范围内的编号（生成层已过滤，这里再兜一层）。"""

    def run(state: QAState) -> Dict:
        limit = len(state.get("contexts") or [])
        citations = [
            c for c in (state.get("citations") or []) if 1 <= int(c.get("index") or 0) <= limit
        ]
        return {"citations": citations}

    return run


def _route_after_grade(state: QAState) -> str:
    """检索够用、或已经没有重试余量、或没有改写建议时，直接进入生成。"""
    if state.get("relevant"):
        return "generate"
    if int(state.get("attempts") or 0) >= max(0, settings.graph_max_attempts):
        return "generate"
    if not (state.get("rewrite_hint") or "").strip():
        return "generate"
    return "rewrite"


def _compile(vs: VectorStore, generator=None, with_generate: bool = True):
    try:
        from langgraph.graph import END, StateGraph
    except Exception as e:  # noqa: BLE001
        raise GraphUnavailable(f"langgraph 不可用：{e}") from e

    graph = StateGraph(QAState)
    graph.add_node("retrieve", _node_retrieve(vs))
    graph.add_node("grade", _node_grade())
    graph.add_node("rewrite", _node_rewrite())
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_edge("rewrite", "retrieve")
    # 只做检索时条件边的“通过”直接指向结束
    graph.add_conditional_edges(
        "grade",
        _route_after_grade,
        {"rewrite": "rewrite", "generate": "generate" if with_generate else END},
    )
    if with_generate:
        graph.add_node("generate", _node_generate(generator))
        graph.add_node("verify", _node_verify())
        graph.add_edge("generate", "verify")
        graph.add_edge("verify", END)
    return graph.compile()


def _generator():
    from . import generator as gen

    if settings.llm_provider == "mock":
        return gen.MockGenerator()
    return gen.Generator()


def _initial(question: str, doc_id: Optional[str], top_k: Optional[int]) -> QAState:
    return {
        "question": question,
        "search_query": question,
        "doc_id": doc_id,
        "top_k": top_k,
        "attempts": 0,
    }


def prepare(vs: VectorStore, question: str, doc_id: Optional[str] = None,
            top_k: Optional[int] = None) -> List[Dict]:
    """只跑检索阶段（含自检与重写），供流式问答复用。"""
    app = _compile(vs, with_generate=False)
    state = app.invoke(_initial(question, doc_id, top_k))
    return state.get("contexts") or []


def run(vs: VectorStore, question: str, doc_id: Optional[str] = None,
        top_k: Optional[int] = None) -> Dict:
    """完整链路：检索 → 自检 → 重试 → 生成 → 引用校验。"""
    app = _compile(vs, _generator(), with_generate=True)
    state = app.invoke(_initial(question, doc_id, top_k))
    return {
        "answer": state.get("answer") or "",
        "citations": state.get("citations") or [],
        "contexts": state.get("contexts") or [],
        "attempts": int(state.get("attempts") or 0),
        "search_query": state.get("search_query") or question,
    }

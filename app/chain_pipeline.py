"""LangChain（LCEL）编排的问答链路（可选增强）。

为什么不用官方现成的 retrieval chain
    `create_retrieval_chain` 是“一次检索、一次生成”，没有“召回不足就改写重试”；
    而 LCEL 本身不提供循环。所以这里的分工是：
      - LangChain 负责提示词模板、模型调用、JSON 输出解析（LCEL 的 `|` 组合）；
      - 一段有界的 Python 循环负责“评分不过 → 改写查询 → 再检索”。

约束
    - langchain-core / langchain-openai 是可选依赖：未安装时 enabled() 为 False，
      调用方自动回退到手写链路。
    - 评分与改写合并成一次小模型调用；mock 模式、调用失败或解析失败时退化为
      启发式判断（有召回即可用），不做无意义的重试。
    - 流式问答只借用本模块的检索阶段（prepare），生成仍走原来的 SSE 接口，
      保证真逐字输出。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from . import retriever
from .config import settings
from .vectorstore import VectorStore


class ChainUnavailable(RuntimeError):
    """LangChain 未安装或链路构建失败，调用方应回退到手写链路。"""


def available() -> bool:
    try:
        import langchain_core  # noqa: F401
        import langchain_openai  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def enabled() -> bool:
    """配置开启且依赖可用时才走 LangChain 链路。"""
    return bool(settings.use_langchain) and available()


_llm_instance = None
_grade_chain = None


def _llm():
    global _llm_instance
    if _llm_instance is None:
        from langchain_openai import ChatOpenAI

        _llm_instance = ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            temperature=0.0,
            timeout=30,
            max_retries=1,
            max_tokens=200,
        )
    return _llm_instance


def _build_grade_chain():
    """LCEL：提示词 | 模型 | JSON 解析。延迟构建，未装依赖时不会在导入期炸掉。"""
    global _grade_chain
    if _grade_chain is None:
        from langchain_core.output_parsers import JsonOutputParser
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是检索质量评估器。判断下面的资料能否回答用户问题，"
                    "并给出更利于检索的改写查询。\n"
                    '只输出 JSON：{{"relevant": true 或 false, '
                    '"rewrite": "改写后的查询，没有建议时留空"}}',
                ),
                ("human", "【用户问题】\n{question}\n\n【资料片段】\n{snippets}"),
            ]
        )
        _grade_chain = prompt | _llm() | JsonOutputParser()
    return _grade_chain


def _grade(question: str, contexts: List[Dict]) -> Optional[Tuple[bool, str]]:
    """返回 (是否相关, 改写建议)；调用或解析失败返回 None，由调用方按“可用”处理。"""
    snippets = "\n".join(
        f"[{i}] {c['text'][:300]}" for i, c in enumerate(contexts[:5], start=1)
    )
    try:
        data = _build_grade_chain().invoke({"question": question, "snippets": snippets})
    except Exception:  # noqa: BLE001 自检失败不该让问答挂掉
        return None
    if not isinstance(data, dict):
        return None
    return bool(data.get("relevant")), str(data.get("rewrite") or "").strip()


def _retrieve(vs: VectorStore, query: str, top_k, doc_id) -> List[Dict]:
    return retriever.Retriever(vs).retrieve(query, top_k, doc_id)


def _retrieve_with_retry(
    vs: VectorStore, question: str, doc_id=None, top_k=None
) -> Tuple[List[Dict], int, str]:
    """检索 + 自检 + 有界重试，返回 (上下文, 重写次数, 实际使用的查询)。"""
    query = question
    contexts = _retrieve(vs, query, top_k, doc_id)
    if not contexts:
        return [], 0, query

    # 没有可用大模型时不做自检：有召回就直接用，避免空转
    if not settings.chain_grade_with_llm or settings.llm_provider == "mock":
        return contexts, 0, query

    attempts = 0
    while True:
        verdict = _grade(question, contexts)
        if verdict is None:
            return contexts, attempts, query
        relevant, hint = verdict
        if relevant or not hint or attempts >= max(0, settings.chain_max_attempts):
            return contexts, attempts, query
        attempts += 1
        retried = _retrieve(vs, hint, top_k, doc_id)
        if not retried:
            return contexts, attempts, query  # 改写后反而没召回，保留上一轮结果
        query, contexts = hint, retried


def prepare(vs: VectorStore, question: str, doc_id: Optional[str] = None,
            top_k: Optional[int] = None) -> List[Dict]:
    """只跑检索阶段（含自检与重写），供流式问答复用。"""
    return _retrieve_with_retry(vs, question, doc_id, top_k)[0]


def _generator():
    from . import generator as gen

    if settings.llm_provider == "mock":
        return gen.MockGenerator()
    return gen.Generator()


def run(vs: VectorStore, question: str, doc_id: Optional[str] = None,
        top_k: Optional[int] = None) -> Dict:
    """完整链路：检索 → 自检 → 重试 → 生成 → 引用校验。"""
    contexts, attempts, search_query = _retrieve_with_retry(vs, question, doc_id, top_k)
    if not contexts:
        return {
            "answer": "",
            "citations": [],
            "contexts": [],
            "attempts": attempts,
            "search_query": search_query,
        }
    result = _generator().generate(question, contexts)
    limit = len(contexts)
    citations = [
        c for c in result["citations"] if 1 <= int(c.get("index") or 0) <= limit
    ]
    return {
        "answer": result["answer"],
        "citations": citations,
        "contexts": contexts,
        "attempts": attempts,
        "search_query": search_query,
    }

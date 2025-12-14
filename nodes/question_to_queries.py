from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState
from ..utils.logging import log_llm_call, log_info
from ..utils.text import clean_queries

# 查询拆分提示词：将问题拆成 2-3 条检索查询
QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "请将下面的问题拆分为 2-3 条简洁的网页检索查询，每条尽量聚焦不同方面。",
        ),
        ("user", "主题: {topic}\n问题: {question}"),
    ]
)


def question_to_queries_node(
    state: GraphState, llm: ChatOpenAI, max_search_queries: int = 3
) -> GraphState:
    """把当前问题拆成若干检索查询写入状态。"""
    log_info(
        f"[Node:question_to_queries] 调用，pending_question={state.get('pending_question')} max_search_queries={max_search_queries}"
    )
    if not state.get("pending_question"):  # 没有问题则直接返回
        return state

    msg = QUERY_PROMPT.format_messages(
        topic=state["topic"], question=state["pending_question"]
    )  # 构造提示
    resp = llm.invoke(msg)  # 调用 LLM 拆分查询
    raw = resp.content  # 原始输出
    log_llm_call(msg, raw)  # 记录日志
    state["queries"] = clean_queries(raw, max_queries=max_search_queries)  # 清洗并截断查询
    log_info(f"[Node:question_to_queries] 生成 queries={state['queries']}")
    return state  # 返回状态

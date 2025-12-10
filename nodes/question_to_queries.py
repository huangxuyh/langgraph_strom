from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState
from ..utils.logging import log_llm_call
from ..utils.text import clean_queries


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
    """把当前问题拆成多条检索 query。"""
    if not state.get("pending_question"):
        return state
    msg = QUERY_PROMPT.format_messages(
        topic=state["topic"], question=state["pending_question"]
    )
    resp = llm.invoke(msg)
    raw = resp.content
    log_llm_call(msg, raw)
    state["queries"] = clean_queries(raw, max_queries=max_search_queries)
    return state

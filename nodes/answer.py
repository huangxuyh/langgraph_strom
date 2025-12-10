from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState, ConversationTurn
from ..utils.logging import log_llm_call
from ..utils.text import normalize_citations, strip_after_hint, truncate_sentences


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一名信息综述专家，请基于提供的来源写出回答，每句话尽量带上引用，使用 [1][2] 格式，"
            "不要臆造信息，保持简洁（不超过 8 句话）。",
        ),
        (
            "user",
            "主题: {topic}\n问题: {question}\n参考资料:\n{sources}\n"
            "请给出含引用的回答，如信息不足请直接说明。",
        ),
    ]
)


def _format_sources(state: GraphState) -> str:
    """将检索结果格式化成带编号的文本，供回答提示使用。"""
    lines = []
    for idx, item in enumerate(state.get("retrieved", []), 1):
        title = item.get("title", "").strip() or "Untitled"
        snippet = item.get("snippet", "").strip()
        url = item.get("url", "")
        lines.append(f"[{idx}] {title}\n{snippet}\n{url}")
    return "\n".join(lines)


def answer_node(state: GraphState, llm: ChatOpenAI) -> GraphState:
    """专家基于检索结果生成带引用的回答。"""
    if not state.get("pending_question"):
        return state
    sources = _format_sources(state)
    if not sources:
        # mark lack of info; will still log a turn
        answer = "Sorry, no sources were retrieved to answer this question."
    else:
        msg = ANSWER_PROMPT.format_messages(
            topic=state["topic"],
            question=state["pending_question"],
            sources=sources,
        )
        resp = llm.invoke(msg)
        raw = resp.content
        log_llm_call(msg, raw)
        raw = strip_after_hint(raw, hint="Return exactly")
        raw = truncate_sentences(raw, max_sentences=8)
        answer = normalize_citations(raw)

    state["cited_info"] = state.get("retrieved", [])
    experts = state.get("experts") or []
    expert_name = ""
    if experts:
        idx = state.get("active_expert_index", 0) % len(experts)
        expert_name = f" ({experts[idx]['name']})"
    state["conversation_history"].append(
        ConversationTurn(
            role=f"Expert{expert_name}",
            utterance=answer,
            utterance_type="answer",
            cited_info=state.get("retrieved", []),
        )
    )
    # 标记需要润色
    state["control"]["need_polish"] = True
    return state

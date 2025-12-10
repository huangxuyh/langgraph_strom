from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState
from ..utils.logging import log_llm_call


POLISH_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "请对回答进行润色，保持引用不变，删去重复或冗余内容，使表达更清晰简洁。",
        ),
        ("user", "原始回答:\n{answer}"),
    ]
)


def polish_node(state: GraphState, llm: ChatOpenAI) -> GraphState:
    """对上一轮回答做轻量润色，保持引用。"""
    if not state.get("conversation_history"):
        return state
    if not state.get("control", {}).get("need_polish"):
        return state
    last = state["conversation_history"][-1]
    if last["utterance_type"] != "answer":
        return state
    msg = POLISH_PROMPT.format_messages(answer=last["utterance"])
    resp = llm.invoke(msg)
    polished = resp.content.strip()
    log_llm_call(msg, polished)
    last["utterance"] = polished
    return state

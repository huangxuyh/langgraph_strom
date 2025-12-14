from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState
from ..utils.logging import log_llm_call, log_info

# 润色提示词：保持引用不变，去除重复与啰嗦
POLISH_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "请对回答进行润色，保持引用不变，删除重复或啰嗦内容，让表述更清晰简洁。",
        ),
        ("user", "原始回答:\n{answer}"),
    ]
)


def polish_node(state: GraphState, llm: ChatOpenAI) -> GraphState:
    """对上一条回答做轻量润色，保留引用。"""
    log_info(
        f"[Node:polish] 调用，need_polish={state.get('control', {}).get('need_polish')} history_len={len(state.get('conversation_history', []))}"
    )
    if not state.get("conversation_history"):  # 无历史则返回
        return state
    if not state.get("control", {}).get("need_polish"):  # 无需润色则返回
        return state
    last = state["conversation_history"][-1]  # 取得最后一条
    if last["utterance_type"] != "answer":  # 若最后不是回答则返回
        return state

    msg = POLISH_PROMPT.format_messages(answer=last["utterance"])  # 构造提示
    resp = llm.invoke(msg)  # 调用润色 LLM
    polished = resp.content.strip()  # 获取润色结果
    log_llm_call(msg, polished)  # 记录日志
    last["utterance"] = polished  # 更新回答内容
    log_info("[Node:polish] 完成，已更新最近回答")
    return state  # 返回状态

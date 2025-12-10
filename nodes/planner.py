from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState, ConversationTurn, Expert
from ..utils.logging import log_llm_call, log_info


QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一个主持人，负责协调多智能体的研究对话。请生成下一条简洁的检索问题，"
            "覆盖尚未讨论的要点，避免重复。",
        ),
        (
            "user",
            "主题: {topic}\n"
            "已提过的问题:\n{previous_questions}\n"
            "需要补充/关注的缺口: {gaps}\n"
            "只输出一个问题。",
        ),
    ]
)


def planner_node(
    state: GraphState,
    llm: ChatOpenAI,
    max_turns: int,
    default_focus: str = "",
    moderator_override_threshold: int = 3,
) -> GraphState:
    """主持人节点：决定是否插话/提问，并轮换专家。"""
    control = state["control"]
    turn_idx = control.get("turn_idx", 0)
    if turn_idx >= max_turns:
        control["stop"] = True
        return state
    # 决定下一发言者
    consecutive_answers = control.get("consecutive_answers", 0)
    if control.get("rag_only_mode"):
        if not state.get("pending_question"):
            state["pending_question"] = f"Provide key facts and context about {state['topic']}"
            state["pending_agent"] = "Expert"
            _rotate_expert(state)
        return state

    # 是否需要主持人插话：没有问题，或连续回答超阈值
    need_moderator = (
        not state.get("pending_question")
        or consecutive_answers >= moderator_override_threshold
    )
    log_info(f"[Planner] turn={turn_idx} need_moderator={need_moderator} consecutive_answers={consecutive_answers}")
    if state.get("pending_question") and not need_moderator:
        # 已有问题，直接轮到专家
        state["pending_agent"] = "Expert"
        _rotate_expert(state)
        return state

    # 生成新的问题（Moderator）
    previous_questions: List[str] = [
        t["utterance"]
        for t in state["conversation_history"]
        if t["utterance_type"] == "question"
    ]
    gaps = default_focus or "Cover breadth and missing subtopics."
    msg = QUESTION_PROMPT.format_messages(
        topic=state["topic"],
        previous_questions="\n".join(previous_questions) or "None",
        gaps=gaps,
    )
    resp = llm.invoke(msg)
    question = resp.content.strip()
    log_llm_call(msg, question)

    state["pending_question"] = question
    state["pending_agent"] = "Expert"
    control["consecutive_answers"] = 0
    _rotate_expert(state)
    state["conversation_history"].append(
        ConversationTurn(
            role="Moderator",
            utterance=question,
            utterance_type="question",
            cited_info=None,
        )
    )
    return state


def should_stop(state: GraphState) -> bool:
    """判断是否达到终止条件。"""
    control = state["control"]
    return bool(control.get("stop")) or control.get("turn_idx", 0) >= control.get(
        "max_turns", 0
    )


def _rotate_expert(state: GraphState):
    """轮换当前专家索引。"""
    experts = state.get("experts") or []
    if not experts:
        return
    idx = state.get("active_expert_index", 0)
    idx = (idx + 1) % len(experts)
    state["active_expert_index"] = idx

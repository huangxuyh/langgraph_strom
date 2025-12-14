from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState, ConversationTurn, Expert
from ..utils.logging import log_llm_call, log_info

# 问题生成提示词：Moderator 负责提出新的检索问题
QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一位主持人，负责协调多智能体的研究对话。请生成下一条简洁的检索问题，"
            "覆盖尚未讨论的要点，避免重复。",
        ),
        (
            "user",
            "主题: {topic}\n"
            "已提过的问题:\n{previous_questions}\n"
            "需要补充关注的缺口: {gaps}\n"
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
    """
    Moderator/Planner 节点：
    1) 判断是否到达最大轮次；超出则标记 stop。
    2) 决定由主持人插入新问题还是继续让专家回答。
    3) 维护 pending_question / pending_agent / consecutive_answers。
    4) 轮换 active_expert_index，让不同专家发言。
    """
    control = state["control"]  # 控制字段
    turn_idx = control.get("turn_idx", 0)  # 当前轮次
    log_info(f"[Node:plan] 调用 Planner turn_idx={turn_idx} pending_question={state.get('pending_question')}")

    # 若已达到最大轮次，直接标记停止
    if turn_idx >= max_turns:
        control["stop"] = True
        return state

    # 当前连续由专家回答的次数（Moderator 未插话）
    consecutive_answers = control.get("consecutive_answers", 0)

    # RAG-only 模式：不让主持人生成问题，始终由专家直接回答
    if control.get("rag_only_mode"):
        if not state.get("pending_question"):  # 没有问题则生成一个泛化问题
            state["pending_question"] = f"Provide key facts and context about {state['topic']}"
            state["pending_agent"] = "Expert"
            _rotate_expert(state)
        return state

    # 判断是否需要主持人插话：
    # - 还没有 pending_question（无人提问）
    # - 或连续回答次数达到阈值（专家说太久）
    need_moderator = (
        not state.get("pending_question")
        or consecutive_answers >= moderator_override_threshold
    )
    log_info(f"[Planner] 轮次={turn_idx} need_moderator={need_moderator} consecutive_answers={consecutive_answers}")

    if state.get("pending_question") and not need_moderator:
        # 已有问题且无需插话，直接切换给下一位专家回答
        state["pending_agent"] = "Expert"
        _rotate_expert(state)
        return state

    # 主持人生成新的问题
    previous_questions: List[str] = [
        t["utterance"]
        for t in state["conversation_history"]
        if t["utterance_type"] == "question"
    ]  # 收集历史问题
    gaps = default_focus or "Cover breadth and missing subtopics."  # 补充聚焦点
    msg = QUESTION_PROMPT.format_messages(
        topic=state["topic"],
        previous_questions="\n".join(previous_questions) or "None",
        gaps=gaps,
    )  # 构造提示
    resp = llm.invoke(msg)  # 调用规划 LLM
    question = resp.content.strip()  # 取问题文本
    log_llm_call(msg, question)  # 记录日志

    state["pending_question"] = question  # 写入待回答问题
    state["pending_agent"] = "Expert"  # 下一步由专家回答
    control["consecutive_answers"] = 0  # 重置连续回答计数
    _rotate_expert(state)  # 轮换专家
    state["conversation_history"].append(
        ConversationTurn(
            role="Moderator",  # 角色：主持人
            utterance=question,  # 问题内容
            utterance_type="question",  # 标记为问题
            cited_info=None,  # 问题无引用
        )
    )  # 把问题写入对话历史
    return state  # 返回状态


def should_stop(state: GraphState) -> bool:
    """判断是否已满足停止条件。"""
    control = state["control"]  # 取得控制字段
    return bool(control.get("stop")) or control.get("turn_idx", 0) >= control.get(
        "max_turns", 0
    )  # stop 标志为真或回合数达到上限


def _rotate_expert(state: GraphState):
    """轮换当前专家索引，按顺序循环。"""
    experts = state.get("experts") or []  # 专家列表
    if not experts:  # 无专家则不处理
        return
    idx = state.get("active_expert_index", 0)  # 当前索引
    idx = (idx + 1) % len(experts)  # 下一个索引（循环）
    state["active_expert_index"] = idx  # 写回状态

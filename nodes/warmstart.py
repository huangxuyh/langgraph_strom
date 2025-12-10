from typing import List, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..nodes.answer import answer_node
from ..nodes.question_to_queries import question_to_queries_node
from ..state import Expert, GraphState, ConversationTurn
from ..utils.logging import log_llm_call, log_info
from ..tools.retriever import BaseRetriever


EXPERT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "为该主题生成若干专家角色，格式为“姓名: 简短描述”，覆盖不同视角，保持精简。",
        ),
        (
            "user",
            "主题: {topic}\n"
            "请返回 {num} 行，每行 '姓名: 描述'。",
        ),
    ]
)

EXPERT_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "请为该专家生成一个具体的检索/研究问题，用于收集证据。",
        ),
        (
            "user",
            "主题: {topic}\n专家: {expert}\n只返回一个问题。",
        ),
    ]
)


def generate_experts(llm: ChatOpenAI, topic: str, num: int) -> List[Expert]:
    """调用 LLM 生成多名专家角色。"""
    msg = EXPERT_PROMPT.format_messages(topic=topic, num=num)
    resp = llm.invoke(msg)
    raw = resp.content
    log_llm_call(msg, raw)
    experts: List[Expert] = []
    for line in raw.split("\n"):
        if ":" in line:
            name, desc = line.split(":", 1)
            experts.append({"name": name.strip(), "description": desc.strip()})
    return experts


def warm_start(
    state: GraphState,
    llm_planner: ChatOpenAI,
    llm_answer: ChatOpenAI,
    retriever: BaseRetriever,
    max_experts: int,
    max_turns_per_expert: int,
    retrieve_k: int,
    max_threads: int,
    max_search_queries: int,
) -> GraphState:
    """
    暖启动流程：
    - 生成专家列表
    - 对每个专家执行若干轮 QA，写入 KB
    - 初始化对话与控制字段
    """
    log_info(f"[Warmstart] begin topic={state['topic']} experts={max_experts} turns_per_expert={max_turns_per_expert}")
    # 生成专家列表
    experts = generate_experts(llm_planner, state["topic"], max_experts)
    state["experts"] = experts
    state["active_expert_index"] = 0

    # 对每个专家跑若干轮 QA
    for exp_idx, expert in enumerate(experts):
        log_info(f"[Warmstart] expert {exp_idx + 1}/{len(experts)}: {expert['name']}")
        for _ in range(max_turns_per_expert):
            q_msg = EXPERT_QUESTION_PROMPT.format_messages(
                topic=state["topic"],
                expert=f"{expert['name']}: {expert['description']}",
            )
            resp = llm_planner.invoke(q_msg)
            question = resp.content.strip()
            log_llm_call(q_msg, question)
            state["pending_question"] = question
            state["pending_agent"] = "Expert"
            state["active_expert_index"] = exp_idx
            state["conversation_history"].append(
                ConversationTurn(
                    role="Moderator",
                    utterance=question,
                    utterance_type="question",
                    cited_info=None,
                )
            )
            # question -> queries
            state = question_to_queries_node(
                state, llm=llm_planner, max_search_queries=max_search_queries
            )
            log_info(f"[Warmstart] queries={state['queries']}")
            # retrieve
            docs = retriever.retrieve(
                state["queries"], k=retrieve_k, max_threads=max_threads
            )
            state["retrieved"] = [d.to_dict() for d in docs]
            log_info(f"[Warmstart] retrieved {len(docs)} docs for expert {expert['name']}")
            # answer
            state = answer_node(state, llm=llm_answer)
    # 暖启动后重置 pending/turn/计数，让主流程继续
    state["pending_question"] = None
    state["pending_agent"] = None
    state["control"]["consecutive_answers"] = 0
    state["control"]["turn_idx"] = 0
    state["control"]["warmstart_done"] = True
    state["control"]["stop"] = False
    return state

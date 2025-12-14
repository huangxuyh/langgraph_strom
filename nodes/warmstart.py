from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..nodes.answer import answer_node
from ..nodes.question_to_queries import question_to_queries_node
from ..state import Expert, GraphState, ConversationTurn
from ..utils.logging import log_llm_call, log_info
from ..tools.retriever import BaseRetriever

# 定义用于生成专家列表的提示模板
EXPERT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "为该主题生成若干专家角色，格式为“姓名 简短描述”，覆盖不同视角，保持精简。",
        ),
        (
            "user",
            "主题: {topic}\n"
            "请返回{num} 行，每行 '姓名: 描述'。",
        ),
    ]
)

# 定义用于生成专家视角问题的提示模板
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
    """调用规划 LLM 生成专家列表。"""
    msg = EXPERT_PROMPT.format_messages(topic=topic, num=num)  # 准备提示词
    resp = llm.invoke(msg)  # 调用 LLM 生成专家行
    raw = resp.content  # 获取原始文本
    log_llm_call(msg, raw)  # 记录 LLM 调用日志
    experts: List[Expert] = []  # 初始化专家列表
    for line in raw.split("\n"):  # 按行解析
        if ":" in line:  # 只处理包含冒号的行
            name, desc = line.split(":", 1)  # 拆分姓名与描述
            experts.append({"name": name.strip(), "description": desc.strip()})  # 存入列表
    return experts  # 返回专家列表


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
    - 对每个专家执行若干轮“提问->拆分查询->检索->回答”
    - 写入对话历史后重置回合计数，交给主流程继续
    """
    log_info(f"[Warmstart] begin topic={state['topic']} experts={max_experts} turns_per_expert={max_turns_per_expert}")  # 打印开始日志
    experts = generate_experts(llm_planner, state["topic"], max_experts)  # 生成专家
    state["experts"] = experts  # 保存专家列表
    state["active_expert_index"] = 0  # 初始化当前专家索引

    for exp_idx, expert in enumerate(experts):  # 遍历每位专家
        log_info(f"[Warmstart] expert {exp_idx + 1}/{len(experts)}: {expert['name']}")  # 记录专家进度
        for _ in range(max_turns_per_expert):  # 为每个专家跑若干轮
            q_msg = EXPERT_QUESTION_PROMPT.format_messages(
                topic=state["topic"],
                expert=f"{expert['name']}: {expert['description']}",
            )  # 准备专家视角问题提示
            resp = llm_planner.invoke(q_msg)  # 调用规划 LLM 产出问题
            question = resp.content.strip()  # 提取问题文本
            log_llm_call(q_msg, question)  # 记录调用日志
            state["pending_question"] = question  # 写入当前问题
            state["pending_agent"] = "Expert"  # 记录下一发言角色
            state["active_expert_index"] = exp_idx  # 标记当前专家索引
            state["conversation_history"].append(
                ConversationTurn(
                    role="Moderator",
                    utterance=question,
                    utterance_type="question",
                    cited_info=None,
                )
            )  # 将问题写入对话历史

            state = question_to_queries_node(
                state, llm=llm_planner, max_search_queries=max_search_queries
            )  # 拆分查询
            log_info(f"[Warmstart] queries={state['queries']}")  # 记录查询

            docs = retriever.retrieve(
                state["queries"], k=retrieve_k, max_threads=max_threads
            )  # 调用检索
            state["retrieved"] = [d.to_dict() for d in docs]  # 保存检索结果
            log_info(f"[Warmstart] retrieved {len(docs)} docs for expert {expert['name']}")  # 记录检索数

            state = answer_node(state, llm=llm_answer)  # 生成专家回答并写入对话

    # 暖启动结束，重置临时状态，回到主流程从第 0 轮开始
    state["pending_question"] = None  # 清空待回答问题
    state["pending_agent"] = None  # 清空待发言角色
    state["control"]["consecutive_answers"] = 0  # 重置连续回答计数
    state["control"]["turn_idx"] = 0  # 重置回合索引
    state["control"]["warmstart_done"] = True  # 标记暖启动完成
    state["control"]["stop"] = False  # 确保继续主循环
    return state  # 返回更新后的状态

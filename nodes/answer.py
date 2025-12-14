from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState, ConversationTurn
from ..utils.logging import log_llm_call, log_info
from ..utils.text import normalize_citations, strip_after_hint, truncate_sentences

# 回答生成提示词：要求简洁、每句尽量带引用、不造信息
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一名信息综述专家，请基于提供的来源写出回答，每句话尽量带上引用，使用[1][2] 格式。"
            "不要臆造信息，保持简洁（不超过8句话）。",
        ),
        (
            "user",
            "主题: {topic}\n"
            "问题: {question}\n"
            "参考资料:\n{sources}\n"
            "请给出含引用的回答，如信息不足请直接说明。",
        ),
    ]
)


def _format_sources(state: GraphState) -> str:
    """把检索结果格式化为带编号的文本，供回答提示使用。"""
    lines = []  # 存放格式化后的每条来源
    for idx, item in enumerate(state.get("retrieved", []), 1):  # 枚举每个检索结果
        title = item.get("title", "").strip() or "Untitled"  # 取得标题
        snippet = item.get("snippet", "").strip()  # 取得摘要
        url = item.get("url", "")  # 取得链接
        lines.append(f"[{idx}] {title}\n{snippet}\n{url}")  # 拼接编号与内容
    return "\n".join(lines)  # 返回合并后的文本


def answer_node(state: GraphState, llm: ChatOpenAI) -> GraphState:
    """专家基于检索结果生成带引用的回答，并写入对话历史。"""
    log_info(
        f"[Node:answer] 调用，pending_question={state.get('pending_question')} retrieved={len(state.get('retrieved', []))}"
    )
    if not state.get("pending_question"):  # 若无待回答问题直接返回
        return state

    sources = _format_sources(state)  # 格式化检索来源
    if not sources:  # 无来源时返回提示
        answer = "Sorry, no sources were retrieved to answer this question."
    else:
        msg = ANSWER_PROMPT.format_messages(
            topic=state["topic"],
            question=state["pending_question"],
            sources=sources,
        )  # 构造提示
        resp = llm.invoke(msg)  # 调用回答 LLM
        raw = resp.content  # 取得原始回答
        log_llm_call(msg, raw)  # 记录日志
        raw = strip_after_hint(raw, hint="Return exactly")  # 去掉模型多余提示
        raw = truncate_sentences(raw, max_sentences=8)  # 截断句子数量
        answer = normalize_citations(raw)  # 规范化引用格式

    state["cited_info"] = state.get("retrieved", [])  # 保存引用用的检索结果
    experts = state.get("experts") or []  # 取得专家列表
    expert_name = ""  # 默认专家名为空
    if experts:  # 若有专家则附加姓名
        idx = state.get("active_expert_index", 0) % len(experts)
        expert_name = f" ({experts[idx]['name']})"

    state["conversation_history"].append(
        ConversationTurn(
            role=f"Expert{expert_name}",  # 角色名（含专家）
            utterance=answer,  # 回答文本
            utterance_type="answer",  # 标记类型为回答
            cited_info=state.get("retrieved", []),  # 存储引用来源
        )
    )
    state["control"]["need_polish"] = True  # 标记需要润色
    log_info(f"[Node:answer] 完成，need_polish=True expert={expert_name}")
    return state  # 返回更新后的状态

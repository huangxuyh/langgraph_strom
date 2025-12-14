from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState
from ..utils.logging import log_llm_call, log_info

# 大纲生成提示词：基于已提出的问题标题，生成 3-6 条简洁大纲
OUTLINE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "请基于已收集的问题/知识点标题，生成 3-6 条简洁的大纲，每条作为一个小节标题。"
            "注意聚合相关子主题，避免使用来源文件名或格式后缀。",
        ),
        (
            "user",
            "主题: {topic}\n知识点标题:\n{titles}\n请以无序列表形式返回，每行一条小节标题。",
        ),
    ]
)


def outline_node(state: GraphState, llm: ChatOpenAI) -> GraphState:
    """基于已提问题生成 3-6 条大纲写入状态。"""
    log_info(
        f"[Node:outline] 调用，question_count={len([t for t in state.get('conversation_history', []) if t.get('utterance_type') == 'question'])}"
    )
    titles = [
        t["utterance"]
        for t in state.get("conversation_history", [])
        if t.get("utterance_type") == "question"
    ]  # 收集所有已提的问题作为标题
    if not titles:  # 无问题则不生成
        return state

    msg = OUTLINE_PROMPT.format_messages(
        topic=state["topic"], titles="\n".join(titles[:20])
    )  # 构造提示（最多取前 20 条）
    resp = llm.invoke(msg)  # 调用大纲 LLM
    outline_raw = resp.content  # 取得原始输出
    log_llm_call(msg, outline_raw)  # 记录日志
    outline = [line.strip(" -\t") for line in outline_raw.split("\n") if line.strip()]  # 清洗行
    state["outline"] = outline  # 写入大纲
    log_info(f"[Node:outline] 完成，outline_len={len(outline)}")
    return state  # 返回状态

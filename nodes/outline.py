from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..state import GraphState
from ..utils.logging import log_llm_call


OUTLINE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "请基于已收集到的知识库标题，生成 3-6 条简洁的大纲，每条为一个小节标题，"
            "注意分组相关子主题，避免使用来源文件名或格式后缀。",
        ),
        (
            "user",
            "主题: {topic}\n知识库标题:\n{titles}\n请以无序列表形式返回，每行一个小节标题。",
        ),
    ]
)


def outline_node(state: GraphState, llm: ChatOpenAI) -> GraphState:
    """基于已提出的问题生成 3-6 条大纲条目。"""
    titles = [
        t["utterance"]
        for t in state.get("conversation_history", [])
        if t.get("utterance_type") == "question"
    ]
    if not titles:
        return state
    msg = OUTLINE_PROMPT.format_messages(
        topic=state["topic"], titles="\n".join(titles[:20])
    )
    resp = llm.invoke(msg)
    outline_raw = resp.content
    log_llm_call(msg, outline_raw)
    outline = [line.strip(" -\t") for line in outline_raw.split("\n") if line.strip()]
    state["outline"] = outline
    return state

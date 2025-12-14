from ..state import GraphState
from ..tools.retriever import BaseRetriever
from ..utils.logging import log_info


def retrieve_node(
    state: GraphState,
    retriever: BaseRetriever,
    k: int = 5,
    max_threads: int = 3,
    retry: int = 1,
) -> GraphState:
    """执行检索，支持并发与重试，结果写入状态。"""
    if not state.get("queries"):  # 无查询则直接返回
        return state
    log_info(
        f"[Node:retrieve] 调用，queries={state['queries']} k={k} threads={max_threads} retry={retry}"
    )
    docs = retriever.retrieve(
        state["queries"], k=k, max_threads=max_threads, retry=retry
    )  # 调用检索器
    state["retrieved"] = [d.to_dict() for d in docs]  # 保存检索结果
    titles = [d.title for d in docs]  # 收集标题用于日志
    log_info(f"[Node:retrieve] 完成，docs={len(docs)} titles={titles}")
    return state  # 返回状态

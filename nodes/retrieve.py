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
    """执行检索，支持并行与重试。"""
    if not state.get("queries"):
        return state
    log_info(f"Retrieving for queries={state['queries']} k={k} threads={max_threads} retry={retry}")
    docs = retriever.retrieve(
        state["queries"], k=k, max_threads=max_threads, retry=retry
    )
    state["retrieved"] = [d.to_dict() for d in docs]
    titles = [d.title for d in docs]
    log_info(f"Retrieved {len(docs)} docs. Titles: {titles}")
    return state

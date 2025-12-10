from ..state import GraphState


def update_kb_node(state: GraphState) -> GraphState:
    """
    精简版本：不再将检索片段写入知识库，仅推进轮次并清理本轮状态。
    """
    control = state["control"]
    control["turn_idx"] = control.get("turn_idx", 0) + 1
    if control["turn_idx"] >= control.get("max_turns", 0):
        control["stop"] = True
    control["consecutive_answers"] = control.get("consecutive_answers", 0) + 1
    state["pending_question"] = None
    state["queries"] = []
    state["retrieved"] = []
    state["cited_info"] = []
    state["control"]["need_polish"] = False
    return state

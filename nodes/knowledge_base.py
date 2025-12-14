from ..state import GraphState
from ..utils.logging import log_info


def update_kb_node(state: GraphState) -> GraphState:
    """推进回合计数，判停，并清理本轮缓存。"""
    log_info(
        f"[Node:knowledge_base] 调用，turn_idx={state.get('control', {}).get('turn_idx')} consecutive_answers={state.get('control', {}).get('consecutive_answers')}"
    )
    control = state["control"]  # 取得控制字段
    control["turn_idx"] = control.get("turn_idx", 0) + 1  # 回合数加一
    if control["turn_idx"] >= control.get("max_turns", 0):  # 达到最大轮次则停
        control["stop"] = True
    control["consecutive_answers"] = control.get("consecutive_answers", 0) + 1  # 连续回答计数+1

    state["pending_question"] = None  # 清空待回答问题
    state["queries"] = []  # 清空查询
    state["retrieved"] = []  # 清空检索结果
    state["cited_info"] = []  # 清空引用缓存
    state["control"]["need_polish"] = False  # 重置润色标记
    log_info(
        f"[Node:knowledge_base] 完成，turn_idx={control['turn_idx']} stop={control.get('stop')} need_polish={state['control']['need_polish']}"
    )
    return state  # 返回状态

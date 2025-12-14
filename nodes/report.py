from typing import Dict, List, Tuple

from ..state import GraphState
from ..utils.logging import log_info
from ..utils.text import normalize_citations


def _collect_references(conv_history) -> Tuple[List[Dict], Dict[str, int]]:
    """遍历对话中的引用信息，生成去重后的参考列表，并建立 url/text 到编号的映射。"""
    refs: List[Dict] = []  # 去重后的引用列表
    ref_map: Dict[str, int] = {}  # url/text -> 序号
    for turn in conv_history:  # 遍历每条对话
        if turn.get("cited_info"):  # 只处理带引用的回答
            for snip in turn["cited_info"]:
                key = snip.get("url") or snip.get("text", "")[:80]  # 用 url 或文本前缀作为键
                if key in ref_map:  # 已记录则跳过
                    continue
                ref_map[key] = len(refs) + 1  # 分配编号
                refs.append(snip)  # 加入引用列表
    return refs, ref_map  # 返回引用列表和映射


def generate_report_node(state: GraphState) -> GraphState:
    """
    使用大纲驱动报告节点，内容来源于对话历史（专家回答及其引用）。
    不再依赖知识库存储。
    """
    log_info(
        f"[Node:generate_report] 调用，outline_len={len(state.get('outline') or [])} conversation_len={len(state.get('conversation_history', []))}"
    )
    conv_history = state.get("conversation_history", [])  # 获取对话历史
    refs, ref_map = _collect_references(conv_history)  # 汇总引用
    lines = [f"# {state['topic']}", ""]  # 报告标题

    outline = state.get("outline") or [
        t["utterance"]
        for t in conv_history
        if t.get("utterance_type") == "question"
    ]  # 若无大纲则用问题列表代替

    if outline:
        lines.append("## 大纲")
        for item in outline:  # 输出大纲列表
            lines.append(f"- {item}")
        lines.append("")

    answers = [
        t for t in conv_history if t.get("utterance_type") == "answer"
    ]  # 收集所有回答
    for idx, section in enumerate(outline):  # 按大纲顺序填充回答
        lines.append(f"## {section}")
        if idx < len(answers):  # 若有对应回答
            ans = answers[idx]
            lines.append(ans.get("utterance", ""))
            lines.append("")
        else:  # 无回答则填占位
            lines.append("- 暂无内容。")
            lines.append("")

    if refs:  # 输出参考资料
        lines.append("## 参考资料")
        for idx, snip in enumerate(refs, 1):
            lines.append(
                f"[{idx}] {snip.get('title','')} ({snip.get('url','')}) - {snip.get('text','')}"
            )

    report = normalize_citations("\n".join(lines).strip())  # 规范化引用编号
    state["control"]["stop"] = True  # 标记流程结束
    state["report"] = report  # 写入报告
    log_info("[Node:generate_report] 完成，已生成报告并设置 stop=True")
    return state  # 返回状态

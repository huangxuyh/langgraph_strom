from typing import Dict, List, Tuple

from ..state import GraphState
from ..utils.text import normalize_citations


def _collect_references(conv_history) -> Tuple[List[Dict], Dict[str, int]]:
    """遍历对话中的引用信息，生成去重后的参考列表，并建立 url/text->编号 的映射。"""
    refs: List[Dict] = []
    ref_map: Dict[str, int] = {}
    for turn in conv_history:
        if turn.get("cited_info"):
            for snip in turn["cited_info"]:
                key = snip.get("url") or snip.get("text", "")[:80]
                if key in ref_map:
                    continue
                ref_map[key] = len(refs) + 1
                refs.append(snip)
    return refs, ref_map


def generate_report_node(state: GraphState) -> GraphState:
    """
    使用大纲驱动章节，内容来源于对话历史（专家回答及其引用）。
    不再依赖知识库存储。
    """
    conv_history = state.get("conversation_history", [])
    refs, ref_map = _collect_references(conv_history)
    lines = [f"# {state['topic']}", ""]
    outline = state.get("outline") or [
        t["utterance"]
        for t in conv_history
        if t.get("utterance_type") == "question"
    ]

    if outline:
        lines.append("## 大纲")
        for item in outline:
            lines.append(f"- {item}")
        lines.append("")

    # 将回答按顺序分配到大纲下（简单策略：顺序对应）
    answers = [
        t for t in conv_history if t.get("utterance_type") == "answer"
    ]
    for idx, section in enumerate(outline):
        lines.append(f"## {section}")
        if idx < len(answers):
            ans = answers[idx]
            lines.append(ans.get("utterance", ""))
            lines.append("")
        else:
            lines.append("- 暂无内容。")
            lines.append("")

    if refs:
        lines.append("## 参考资料")
        for idx, snip in enumerate(refs, 1):
            lines.append(
                f"[{idx}] {snip.get('title','')} ({snip.get('url','')}) - {snip.get('text','')}"
            )
    report = normalize_citations("\n".join(lines).strip())
    state["control"]["stop"] = True
    state["report"] = report
    return state

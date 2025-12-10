from typing import Any, Dict, List, Optional, TypedDict


class KBNode(TypedDict):
    """简易的思维导图节点结构，存储标题/片段/嵌入。"""

    title: str
    snippets: List[Dict[str, Any]]
    embedding: List[float]


class Expert(TypedDict):
    """专家角色信息：名字+角色描述。"""

    name: str
    description: str


class ConversationTurn(TypedDict):
    role: str  # 说话人："Moderator" | "Expert" | "User"
    utterance: str
    utterance_type: str  # 发言类型："question" | "answer" | "user"
    cited_info: Optional[List[Dict[str, Any]]]


class ControlState(TypedDict, total=False):
    # 当前轮次计数
    turn_idx: int
    # 最大轮次
    max_turns: int
    # 是否需要重组 KB（未用，可扩展）
    need_reorg: bool
    # 当前回答是否需要润色
    need_polish: bool
    # 是否终止流程
    stop: bool
    # 连续回答计数（用于触发主持人插话）
    consecutive_answers: int
    # 主持人插话阈值
    moderator_override_threshold: int
    # 纯 RAG 模式标记
    rag_only_mode: bool
    # 模拟用户标记（预留）
    simulate_user: bool
    # 暖启动是否完成
    warmstart_done: bool


class GraphState(TypedDict):
    # 研究主题
    topic: str
    # 当前待回答的问题（由 Moderator 生成）
    pending_question: Optional[str]
    # 下一个应发言的角色
    pending_agent: Optional[str]  # "Moderator" | "Expert" | "User" | "PureRAG"
    # 当前轮换到的专家索引
    active_expert_index: int
    # 专家列表
    experts: List[Expert]
    # 拆分后的检索查询
    queries: List[str]
    # 检索结果列表
    retrieved: List[Dict[str, Any]]
    # 本轮回答使用的引文信息
    cited_info: List[Dict[str, Any]]
    # 思维导图知识库
    knowledge_base: List[KBNode]
    # 对话历史
    conversation_history: List[ConversationTurn]
    # 流程控制字段
    control: ControlState
    # 生成的报告内容
    report: Optional[str]
    # 生成的大纲列表
    outline: List[str]
    # 日志记录（预留）
    logs: List[Dict[str, Any]]

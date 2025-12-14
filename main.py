import json
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Optional

# 允许在包目录运行 main.py 时补充 sys.path，确保内部模块可被正常导入
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from langgraph_storm.nodes.answer import answer_node
from langgraph_storm.nodes.knowledge_base import update_kb_node
from langgraph_storm.nodes.outline import outline_node
from langgraph_storm.nodes.planner import planner_node, should_stop
from langgraph_storm.nodes.polish import polish_node
from langgraph_storm.nodes.question_to_queries import question_to_queries_node
from langgraph_storm.nodes.report import generate_report_node
from langgraph_storm.nodes.retrieve import retrieve_node
from langgraph_storm.nodes.warmstart import warm_start
from langgraph_storm.state import GraphState
from langgraph_storm.tools.retriever import TavilyRetriever
from langgraph_storm.utils.logging import log_info

# 预加载 .env（如果存在），便于读取密钥与端点
load_dotenv()

# 默认的内联运行配置，直接作为示例参数使用
INLINE_RUN_CONFIG = {
    "topic": "怎么变有钱",  # 研究主题
    "max_turns": 3,  # 主循环最大轮数
    # Use broadly available model; change here if you have access to newer ones.
    "model_planner": "qwen-plus",  # 规划节点模型
    "model_answer": "qwen-plus",  # 回答节点模型
    "model_polish": "qwen-plus",  # 润色节点模型
    "model_outline": "qwen-plus",  # 大纲节点模型
    "output": "report.md",  # 报告输出路径
    "save_log": "log.json",  # 日志输出路径
    "retriever_name": "tavily",  # 检索器名称
    "retrieve_k": 6,  # 每个查询返回的文档数量
    "max_search_queries": 3,  # 每个问题拆出的最大查询数
    "max_threads": 3,  # 检索并发线程数
    "retry": 1,  # 检索重试次数
    "moderator_override_threshold": 3,  # 连续回答阈值，超出则 Moderator 插话
    "warmstart_experts": 3,  # 暖启动专家数量
    "warmstart_turns": 2,  # 暖启动每位专家轮数
    "rag_only_mode": False,  # 是否跳过暖启动直接 RAG
}


def build_graph(
    llm_planner: ChatOpenAI,
    llm_answer: ChatOpenAI,
    llm_polish: ChatOpenAI,
    llm_outline: ChatOpenAI,
    retriever,
    max_turns: int,
    moderator_override_threshold: int,
    max_search_queries: int,
    retrieve_k: int,
    max_threads: int,
    retry: int,
):
    # 构建 LangGraph 工作流，注册各节点与有向边
    """
    构建 LangGraph 工作流，并明确各 agent 的注册与调用顺序：
    - 初始化：每个 `add_node` 完成一个 agent 的注册。
    - 运行链路：plan -> question_to_queries -> retrieve -> answer -> polish -> knowledge_base -> plan（循环），然后 outline -> generate_report -> END。
    """
    # 初始化图构建器，指定状态类型
    builder = StateGraph(GraphState)
    # 记录 planner 节点的注册
    log_info("[Graph] 初始化 agent plan (Planner/Moderator)")
    builder.add_node(
        "plan",
        partial(
            planner_node,
            llm=llm_planner,
            max_turns=max_turns,
            moderator_override_threshold=moderator_override_threshold,
        ),
    )
    # 记录 question_to_queries 节点的注册
    log_info("[Graph] 初始化 agent question_to_queries (Query Splitter)")
    builder.add_node(
        "question_to_queries",
        partial(
            question_to_queries_node, llm=llm_planner, max_search_queries=max_search_queries
        ),
    )
    # 记录 retrieve 节点的注册
    log_info("[Graph] 初始化 agent retrieve (Retriever)")
    builder.add_node(
        "retrieve",
        partial(
            retrieve_node,
            retriever=retriever,
            k=retrieve_k,
            max_threads=max_threads,
            retry=retry,
        ),
    )
    # 记录 answer 节点的注册
    log_info("[Graph] 初始化 agent answer (Expert Answer)")
    builder.add_node("answer", partial(answer_node, llm=llm_answer))
    # 记录 polish 节点的注册
    log_info("[Graph] 初始化 agent polish (Polisher)")
    builder.add_node("polish", partial(polish_node, llm=llm_polish))
    # 记录 knowledge_base 节点的注册
    log_info("[Graph] 初始化 agent knowledge_base (State Progressor)")
    builder.add_node("knowledge_base", partial(update_kb_node))
    # 记录 outline 节点的注册
    log_info("[Graph] 初始化 agent outline (Outline)")
    builder.add_node("outline", partial(outline_node, llm=llm_outline))
    # 记录 generate_report 节点的注册
    log_info("[Graph] 初始化 agent generate_report (Report Generator)")
    builder.add_node("generate_report", generate_report_node)

    # 图入口：从 START 进入 planner
    builder.add_edge(START, "plan")
    # planner 决策：继续 QA 主链还是进入 outline 收尾
    builder.add_conditional_edges(
        "plan",
        lambda s: "stop" if should_stop(s) else "qa",
        {"qa": "question_to_queries", "stop": "outline"},
    )
    # QA 主链：拆分查询 -> 检索 -> 回答 -> 润色 -> 状态推进
    builder.add_edge("question_to_queries", "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", "polish")
    builder.add_edge("polish", "knowledge_base")
    # 推进状态后回到 planner 开启下一轮
    builder.add_edge("knowledge_base", "plan")
    # 收尾路径：大纲 -> 报告 -> 结束
    builder.add_edge("outline", "generate_report")
    builder.add_edge("generate_report", END)
    # 编译图并启用内存检查点
    return builder.compile(checkpointer=MemorySaver())


def build_llm(model: str, temperature: float = 0.2) -> ChatOpenAI:
    # 构建 openai/azure/dashscope 三种模式的 LLM 客户端
    """
    支持 openai/azure/dashscope 三种模式，依据环境变量自动选择。
    """
    # 读取 API 类型，默认为 openai
    api_type = os.getenv("OPENAI_API_TYPE", "").strip().lower() or "openai"
    # 检查 dashscope key
    dashscope_key = os.getenv("DASHSCOPE_API_KEY")


    base_url = os.getenv(
        "DASHSCOPE_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    api_key = dashscope_key or os.getenv("OPENAI_API_KEY")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )


def build_llm_configurable(model: str, temperature: float = 0.2) -> ChatOpenAI:
    # 构建可配置的 LLM，支持自建 vLLM/OpenAI 兼容接口
    """
    可配置的 LLM 构造函数，支持自建 vLLM/OpenAI 兼容接口：
    - 设置 OPENAI_API_TYPE=custom（或 openai），OPENAI_BASE_URL，OPENAI_API_KEY/CUSTOM_OPENAI_API_KEY
    - 仍保留 azure/dashscope 模式
    """
    # 读取 API 类型
    api_type = os.getenv("OPENAI_API_TYPE", "").strip().lower() or "openai"
    # 检查 dashscope key
    dashscope_key = os.getenv("DASHSCOPE_API_KEY")

    # dashscope 兼容模式
    if api_type == "dashscope" or dashscope_key:
        base_url = os.getenv(
            "DASHSCOPE_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        api_key = dashscope_key or os.getenv("OPENAI_API_KEY")
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
        )
    # 其余模式统一回退到默认构造
    return ChatOpenAI(model=model, temperature=temperature)


def run(
    topic: str,
    max_turns: int = 3,
    model_planner: str = "qwen-plus",
    model_answer: str = "qwen-plus",
    model_polish: str = "qwen-plus",
    model_outline: str = "qwen-plus",
    output: Optional[str] = None,
    save_log: Optional[str] = None,
    retriever_name: str = "tavily",
    retrieve_k: int = 6,
    max_search_queries: int = 3,
    max_threads: int = 3,
    retry: int = 1,
    moderator_override_threshold: int = 3,
    warmstart_experts: int = 3,
    warmstart_turns: int = 2,
    rag_only_mode: bool = False,
):
    # 主运行入口：组装依赖、构图、执行并输出
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")  # 自动加载根目录 .env
    log_info(f"[Run] topic={topic} max_turns={max_turns} retriever={retriever_name} warmstart={not rag_only_mode}")  # 打印运行参数

    llm_planner = build_llm_configurable(model=model_planner, temperature=0.2)  # 构建规划 LLM
    llm_answer = build_llm_configurable(model=model_answer, temperature=0.2)  # 构建回答 LLM
    llm_polish = build_llm_configurable(model=model_polish, temperature=0.1)  # 构建润色 LLM
    llm_outline = build_llm_configurable(model=model_outline, temperature=0.2)  # 构建大纲 LLM

    # 初始化检索器
    if retriever_name == "tavily":
        retriever = TavilyRetriever()
    elif retriever_name == "custom":
        from tools.retriever import HttpRetriever

        retriever = HttpRetriever()
    else:
        raise ValueError("Unsupported retriever. Use tavily or custom.")

    # 构建主 LangGraph 图
    graph = build_graph(
        llm_planner=llm_planner,
        llm_answer=llm_answer,
        llm_polish=llm_polish,
        llm_outline=llm_outline,
        retriever=retriever,
        max_turns=max_turns,
        moderator_override_threshold=moderator_override_threshold,
        max_search_queries=max_search_queries,
        retrieve_k=retrieve_k,
        max_threads=max_threads,
        retry=retry,
    )

    mermaid_path = Path("langgraph_mermaid.md")  # 主流程 Mermaid 输出路径
    mermaid_code = graph.get_graph().draw_mermaid()  # 生成 Mermaid 代码
    with open(mermaid_path, "w", encoding="utf-8") as f:
        f.write(mermaid_code)  # 写入主流程 Mermaid 文件

    # 初始化图状态
    state: GraphState = {
        "topic": topic,
        "pending_question": None,
        "pending_agent": None,
        "active_expert_index": 0,
        "experts": [],
        "queries": [],
        "retrieved": [],
        "cited_info": [],
        "knowledge_base": [],
        "conversation_history": [],
        "control": {
            "turn_idx": 0,
            "max_turns": max_turns,
            "stop": False,
            "consecutive_answers": 0,
            "moderator_override_threshold": moderator_override_threshold,
            "rag_only_mode": rag_only_mode,
            "warmstart_done": False,
        },
        "report": None,
        "outline": [],
        "logs": [],
    }

    # 暖启动（多专家并串行 QA 预热）
    if not rag_only_mode:
        state = warm_start(
            state,
            llm_planner=llm_planner,
            llm_answer=llm_answer,
            retriever=retriever,
            max_experts=warmstart_experts,
            max_turns_per_expert=warmstart_turns,
            retrieve_k=retrieve_k,
            max_threads=max_threads,
            max_search_queries=max_search_queries,
        )
        log_info("[Run] warmstart finished")  # 记录暖启动完成

    last_seen = 0  # 已打印的对话条数
    final_state: GraphState = state  # 跟踪最终状态
    thread_id = f"run-{datetime.utcnow().isoformat()}"  # 生成 thread_id
    config = {"configurable": {"thread_id": thread_id}}  # LangGraph 配置
    # 流式执行图，实时打印新对话
    for step_state in graph.stream(state, config=config, stream_mode="values"):
        final_state = step_state
        history = step_state.get("conversation_history", [])
        if len(history) > last_seen:
            new_turn = history[-1]
            role = new_turn["role"]
            print(f"\n[{role}] {new_turn['utterance']}\n")
            last_seen = len(history)

    report = final_state.get("report", "")  # 最终报告文本
    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nSaved report to {output}")  # 写入报告文件
    else:
        print("\n=== Generated Report ===\n")
        print(report)

    if save_log:
        dump = {
            "conversation_history": final_state.get("conversation_history", []),
            "knowledge_base": final_state.get("knowledge_base", []),
            "outline": final_state.get("outline", []),
            "report": final_state.get("report", ""),
        }
        with open(save_log, "w", encoding="utf-8") as f:
            json.dump(dump, f, ensure_ascii=False, indent=2)
        print(f"Saved log to {save_log}")  # 写入日志文件


def main():
    # 主入口，直接使用内联配置运行
    """
    Default to inline config.
    """
    run(**INLINE_RUN_CONFIG)


if __name__ == "__main__":  # 直接执行脚本时运行 main
    main()

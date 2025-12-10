import argparse
import json
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Optional

# Allow running `python main.py` from the package directory by adding the parent
# folder (the project root) to sys.path so that `langgraph_storm.*` imports work.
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

load_dotenv()

# Inline configuration so you can run `python main.py` directly without CLI args.
INLINE_RUN_CONFIG = {
    "topic": "How to get fit and lose weight",
    "max_turns": 3,
    # Use broadly available model; change here if you have access to newer ones.
    "model_planner": "qwen-plus",
    "model_answer": "qwen-plus",
    "model_polish": "qwen-plus",
    "model_outline": "qwen-plus",
    "output": "report.md",
    "save_log": "log.json",
    "retriever_name": "tavily",
    "retrieve_k": 6,
    "max_search_queries": 3,
    "max_threads": 3,
    "retry": 1,
    "moderator_override_threshold": 3,
    "warmstart_experts": 3,
    "warmstart_turns": 2,
    "rag_only_mode": False,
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
    """
    构建 LangGraph 工作流：
    - plan -> question_to_queries -> retrieve -> answer -> polish -> knowledge_base(仅推进状态) -> plan 循环
    - 最终通过 outline -> report 生成输出
    """
    builder = StateGraph(GraphState)
    builder.add_node(
        "plan",
        partial(
            planner_node,
            llm=llm_planner,
            max_turns=max_turns,
            moderator_override_threshold=moderator_override_threshold,
        ),
    )
    builder.add_node(
        "question_to_queries",
        partial(
            question_to_queries_node, llm=llm_planner, max_search_queries=max_search_queries
        ),
    )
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
    builder.add_node("answer", partial(answer_node, llm=llm_answer))
    builder.add_node("polish", partial(polish_node, llm=llm_polish))
    builder.add_node("knowledge_base", partial(update_kb_node))
    builder.add_node("outline", partial(outline_node, llm=llm_outline))
    builder.add_node("generate_report", generate_report_node)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges(
        "plan",
        lambda s: "stop" if should_stop(s) else "qa",
        {"qa": "question_to_queries", "stop": "outline"},
    )
    builder.add_edge("question_to_queries", "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", "polish")
    builder.add_edge("polish", "knowledge_base")
    builder.add_edge("knowledge_base", "plan")
    builder.add_edge("outline", "generate_report")
    builder.add_edge("generate_report", END)
    return builder.compile(checkpointer=MemorySaver())


def build_llm(model: str, temperature: float = 0.2) -> ChatOpenAI:
    """
    支持 openai/azure/dashscope 三种模式，根据环境变量自动选择。
    """
    api_type = os.getenv("OPENAI_API_TYPE", "").strip().lower() or "openai"
    dashscope_key = os.getenv("DASHSCOPE_API_KEY")

    # DashScope 兼容模式（Qwen 等）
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

    if api_type == "azure":
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("AZURE_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_API_BASE")
            or os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_API_VERSION") or "2024-02-15-preview",
            temperature=temperature,
        )
    return ChatOpenAI(model=model, temperature=temperature)


def build_llm_configurable(model: str, temperature: float = 0.2) -> ChatOpenAI:
    """
    可配置的 LLM 构造函数，支持自建 vLLM/OpenAI 兼容接口：
    - 设置 OPENAI_API_TYPE=custom（或 openai），OPENAI_BASE_URL，OPENAI_API_KEY/CUSTOM_OPENAI_API_KEY
    - 仍保留 azure/dashscope 模式
    """
    api_type = os.getenv("OPENAI_API_TYPE", "").strip().lower() or "openai"
    dashscope_key = os.getenv("DASHSCOPE_API_KEY")
    custom_base = os.getenv("OPENAI_BASE_URL") or os.getenv("CUSTOM_OPENAI_BASE_URL")
    custom_key = os.getenv("CUSTOM_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")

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

    if custom_base or api_type == "custom" or api_type == "openai":
        return ChatOpenAI(
            model=model,
            api_key=custom_key,
            base_url=custom_base,
            temperature=temperature,
        )

    if api_type == "azure":
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("AZURE_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_API_BASE")
            or os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_API_VERSION") or "2024-02-15-preview",
            temperature=temperature,
        )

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
    # 自动加载根目录的 .env（若存在）
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    log_info(f"[Run] topic={topic} max_turns={max_turns} retriever={retriever_name} warmstart={not rag_only_mode}")

    llm_planner = build_llm_configurable(model=model_planner, temperature=0.2)
    llm_answer = build_llm_configurable(model=model_answer, temperature=0.2)
    llm_polish = build_llm_configurable(model=model_polish, temperature=0.1)
    llm_outline = build_llm_configurable(model=model_outline, temperature=0.2)

    if retriever_name == "tavily":
        retriever = TavilyRetriever()
    elif retriever_name == "custom":
        from tools.retriever import HttpRetriever

        retriever = HttpRetriever()
    else:
        raise ValueError("Unsupported retriever. Use tavily or custom.")

    # 嵌入器选择：simple（默认）或 remote（调用自建 OpenAI 兼容 embedding 接口）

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

    # 暖启动（多专家并行 QA 初始化）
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
        log_info("[Run] warmstart finished")

    last_seen = 0
    final_state: GraphState = state
    thread_id = f"run-{datetime.utcnow().isoformat()}"
    config = {"configurable": {"thread_id": thread_id}}
    for step_state in graph.stream(state, config=config, stream_mode="values"):
        final_state = step_state
        history = step_state.get("conversation_history", [])
        if len(history) > last_seen:
            new_turn = history[-1]
            role = new_turn["role"]
            print(f"\n[{role}] {new_turn['utterance']}\n")
            last_seen = len(history)

    report = final_state.get("report", "")
    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nSaved report to {output}")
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
        print(f"Saved log to {save_log}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="LangGraph multi-agent retriever demo (enhanced)."
    )
    parser.add_argument("--topic", type=str, required=True, help="Topic to research.")
    parser.add_argument("--max-turns", type=int, default=3, help="Moderator+expert cycles.")
    parser.add_argument("--model-planner", type=str, default="gpt-4o-mini")
    parser.add_argument("--model-answer", type=str, default="gpt-4o-mini")
    parser.add_argument("--model-polish", type=str, default="gpt-4o-mini")
    parser.add_argument("--model-outline", type=str, default="gpt-4o-mini")
    parser.add_argument("--output", type=str, default=None, help="Path to save Markdown report.")
    parser.add_argument("--save-log", type=str, default=None, help="Path to save log JSON.")
    parser.add_argument("--retriever", type=str, default="tavily", choices=["tavily", "custom"])
    parser.add_argument("--retrieve-k", type=int, default=6, help="Top K per query.")
    parser.add_argument("--max-search-queries", type=int, default=3)
    parser.add_argument("--max-threads", type=int, default=3)
    parser.add_argument("--retry", type=int, default=1, help="Retriever retry times.")
    parser.add_argument("--moderator-override-threshold", type=int, default=3)
    parser.add_argument("--warmstart-experts", type=int, default=3)
    parser.add_argument("--warmstart-turns", type=int, default=2)
    parser.add_argument("--rag-only", action="store_true", help="Pure RAG baseline without warm start.")
    return parser.parse_args()


def main():
    """
    Default to inline config; set USE_CLI_RUN=1 if you still want to pass CLI args.
    """
    if os.getenv("USE_CLI_RUN"):
        args = parse_args()
        run(
            topic=args.topic,
            max_turns=args.max_turns,
            model_planner=args.model_planner,
            model_answer=args.model_answer,
            model_polish=args.model_polish,
            model_outline=args.model_outline,
            output=args.output,
            save_log=args.save_log,
            retriever_name=args.retriever,
            retrieve_k=args.retrieve_k,
            max_search_queries=args.max_search_queries,
            max_threads=args.max_threads,
            retry=args.retry,
            moderator_override_threshold=args.moderator_override_threshold,
            warmstart_experts=args.warmstart_experts,
            warmstart_turns=args.warmstart_turns,
            rag_only_mode=args.rag_only,
        )
    else:
        run(**INLINE_RUN_CONFIG)


if __name__ == "__main__":
    main()

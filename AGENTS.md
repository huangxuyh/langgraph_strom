# LangGraph STORM Agent 系统说明

面向本仓库的多 Agent + 检索（RAG）流程的详细说明，涵盖入口、节点职责、状态字段、运行时配置与扩展要点。

## 1. 入口与运行方式
- 主入口：`main.py` 中的 `main()`。默认读取 `INLINE_RUN_CONFIG`，若设置环境变量 `USE_CLI_RUN=1` 则使用 CLI 参数。
- 运行示例：
  ```bash
  python main.py \
    --topic "How to get fit and lose weight" \
    --max-turns 3 \
    --output report.md \
    --save-log log.json \
    --retriever tavily \
    --retrieve-k 6 \
    --max-search-queries 3 \
    --max-threads 3 \
    --warmstart-experts 3 \
    --warmstart-turns 2
  ```
- LangGraph 图由 `build_graph()` 生成并通过 `graph.stream(...)` 流式执行，节点定义位于 `nodes/`。

## 2. Agent 角色与节点映射
| 节点 | 角色 / 功能 | 主要文件 |
| --- | --- | --- |
| plan | Moderator：判断是否需要插话提问、生成新问题、轮换专家、判断终止 | `nodes/planner.py` |
| question_to_queries | 将问题拆分为 2-3 条检索查询 | `nodes/question_to_queries.py` |
| retrieve | 并行 + 重试检索（Tavily 或自建 HTTP） | `nodes/retrieve.py`, `tools/retriever.py` |
| answer | Expert：基于检索结果生成带 [1][2] 引用的回答 | `nodes/answer.py` |
| polish | 可选润色：去重/压缩，保留引用 | `nodes/polish.py` |
| knowledge_base | 推进回合计数、清理当轮中间状态（不再写入持久 KB） | `nodes/knowledge_base.py` |
| outline | 基于已提问题生成 3-6 条大纲 | `nodes/outline.py` |
| generate_report | 按大纲回填回答、汇总引用，产出 Markdown 报告 | `nodes/report.py` |

## 3. 主流程（非 RAG-only）
1) **Moderator 提问（plan）**  
   - 触发条件：无 `pending_question` 或 `control.consecutive_answers` ≥ `moderator_override_threshold`。  
   - 行为：用提示词生成一个“新的、覆盖未讨论要点”的检索问题；写入 `conversation_history`（role=Moderator，utterance_type=question）；轮换 `active_expert_index`。  
   - RAG-only 模式：若没有 pending_question，会直接生成泛化问题（如 “Provide key facts about <topic>”）。  
2) **拆 Query（question_to_queries）**  
   - 用提示词将问题拆成 2-3 条查询；`utils/text.clean_queries` 去掉序号/符号并裁剪到 `max_search_queries`。  
   - 结果写入 `state["queries"]`。  
3) **检索（retrieve）**  
   - 并行线程池（`max_threads`）+ 重试（`retry`/`backoff`），调用 `BaseRetriever` 子类。  
   - 返回 `RetrievedDoc` 列表写入 `retrieved`（包含 title/url/snippet）。  
4) **Expert 回答（answer）**  
   - 将 `retrieved` 格式化为带编号的引用清单（[1] title + snippet + url）。  
   - 提示词要求“每句尽量带引用，简洁 ≤8 句，不造信息”。  
   - 写入 `conversation_history`（role=Expert(<name>)，utterance_type=answer），同时记录 `cited_info`，将 `control.need_polish=True`。  
5) **润色（polish，可选）**  
   - 若 `need_polish=True` 且上一条是 answer，则用提示词清理重复/啰嗦，保留引用格式。  
   - 更新上一条对话内容，不改变引用编号。  
6) **推进回合（knowledge_base）**  
   - 递增 `control.turn_idx`，累积 `consecutive_answers`，并在达上限时标记 `control.stop=True`。  
   - 清理当前轮中间产物：`pending_question`、`queries`、`retrieved`、`cited_info`，并重置 `need_polish=False`。  
7) **循环**  
   - 回到 `plan`，继续问-拆-搜-答，直到 `stop` 或 `turn_idx >= max_turns`。  
8) **收尾（outline → generate_report）**  
   - `outline`：基于已提问题生成 3-6 条大纲；若无问题则跳过。  
   - `generate_report`：按大纲顺序回填回答；如果回答不足，填占位“暂无内容”；收集所有 `cited_info` 去重后在末尾输出引用列表；设置 `control.stop=True` 并产出最终 Markdown 报告。

## 4. 暖启动（可选，默认开启）
- 逻辑入口：`nodes/warmstart.py:warm_start`，在 `run()` 中若 `rag_only_mode=False` 时调用。
- 专家生成：`generate_experts` 用提示词产出 `max_experts` 条“姓名: 简介”，写入 `state.experts`，并初始化 `active_expert_index=0`。
- 逐专家预跑：
  - 对每位专家执行 `max_turns_per_expert` 轮：`EXPERT_QUESTION_PROMPT` 生成该专家视角下的具体检索问题，写入 `conversation_history`（role=Moderator，utterance_type=question，cited_info=None），同时设置 `pending_question` 与 `pending_agent=Expert`。
  - 调用 `question_to_queries_node` 拆 query；`retriever.retrieve` 直接检索（复用主流程的检索器配置）；`answer_node` 生成带引用的回答并写入对话史。
  - 这些轮次不会进入主循环的 `plan → ... → knowledge_base` 节点，而是内联顺序执行，目的在于先丰富对话与引用，给后续主循环提供上下文。
- 结束收尾：清空当前 pending/question/queries/retrieved/cited_info，重置 `control.consecutive_answers=0`、`control.turn_idx=0`、`control.stop=False`，并标记 `control.warmstart_done=True`，以便主循环从零回合开始。
- 跳过方式：设置 CLI `--rag-only` 或 `run(..., rag_only_mode=True)` 将直接跳过暖启动，进入主循环，由 Moderator 首次生成泛化问题。

## 5. GraphState 关键字段（见 `state.py`）
- `topic`：研究主题。
- `pending_question`：Moderator 当前要回答的问题。
- `pending_agent`：下一发言角色（主要用于 Expert）。
- `active_expert_index` / `experts`：专家列表与当前索引。
- `queries` / `retrieved` / `cited_info`：当前轮的查询、检索结果与用于回答的引用。
- `conversation_history`：按顺序保存问题/回答（含引用）。
- `control`：回合计数、终止标记、连续回答计数、Moderator 插话阈值、是否 rag_only、是否需润色、是否暖启动完成等。
- `outline` / `report`：最终大纲与报告内容。

## 6. 检索与引用
- 检索器接口：`tools/retriever.py:BaseRetriever`。内置：
  - `TavilyRetriever`：调用 Tavily REST API，需要 `TAVILY_API_KEY`。
  - `HttpRetriever`：自建 REST 检索，需 `RETRIEVER_ENDPOINT`（可选 `RETRIEVER_API_KEY`），请求体 `{"queries":[...],"k":int}`，响应 `{"results":[{title,url,snippet}]}`。
- 引用格式：回答中使用 `[1][2]` 样式；`generate_report_node` 会去重引用并列出 `[n] title (url) - text`。

## 7. LLM 配置
- 构造函数：`main.py:build_llm_configurable`。支持：
  - OpenAI 兼容 / 自建 vLLM：`OPENAI_API_TYPE=custom|openai`，`OPENAI_BASE_URL`（或 `CUSTOM_OPENAI_BASE_URL`），`OPENAI_API_KEY`（或 `CUSTOM_OPENAI_API_KEY`）。
  - Azure：`OPENAI_API_TYPE=azure`，`AZURE_API_BASE`/`AZURE_OPENAI_ENDPOINT`，`AZURE_API_KEY`，`AZURE_API_VERSION`。
  - DashScope/Qwen：`OPENAI_API_TYPE=dashscope` 或设置 `DASHSCOPE_API_KEY`，可配 `DASHSCOPE_API_BASE`。
- 四类节点可独立设定模型：`model_planner`、`model_answer`、`model_polish`、`model_outline`（CLI 参数或 `INLINE_RUN_CONFIG`）。

## 8. 输出与日志
- 报告：`--output` 指定 Markdown 路径；否则打印到控制台。
- 日志：`--save-log` 会写出包含对话史、知识（当前为空列表）、大纲、报告的 JSON。
- 运行时日志：`utils/logging.py` 简易时间戳日志，`log_llm_call` 打印提示词与模型响应，便于调试。

## 9. 扩展建议
- **新检索源**：在 `tools/retriever.py` 实现新的 `BaseRetriever` 子类，并在 `run()` 里注册。
- **并行专家**：当前轮换专家是串行的，可在 LangGraph 层增设并行分支以并发回答。
- **引用策略**：可在 `answer_node`/`generate_report_node` 增强引用排序、去重或证据评分。
- **Embedding**：默认不使用持久 KB；若需相似度合并，可用 `utils/embedding.py` 的 `RemoteEmbedder`（OpenAI 兼容）或重写存储逻辑。

## 10. 关键文件速览
- `main.py`：入口、图构建、LLM/检索器选择、运行与输出。
- `state.py`：统一的图状态定义。
- `nodes/`：各 Agent 节点逻辑（plan/question_to_queries/retrieve/answer/polish/outline/report/warmstart/knowledge_base）。
- `tools/retriever.py`：Tavily、自建 HTTP 检索器与通用并行重试。
- `utils/`：日志、文本清洗、引用规范化、简易/远程 embedding。

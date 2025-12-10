## LangGraph Multi-Agent Retriever Demo (Isolated from STORM)

这是一个全新的、与现有 `knowledge_storm` 代码完全解耦的 LangGraph 示例工程，用于演示“多 Agent + 检索”的文档生成流程。当前版本增加了多专家轮换、暖启动、可选润色、分层大纲与报告生成等功能，且默认不再存储知识库片段（直接基于对话与检索生成报告）。

### 特性
- LangGraph 驱动的节点式流程，包含 Moderator（提问/规划）与 Expert（检索式回答）两个角色。
- 可插拔检索器（默认 Tavily REST API，仅需 `TAVILY_API_KEY`）。
- 轻量知识库（mindmap-like）结构，边生成边插入，并可输出 Markdown 报告。
- 使用 `langchain-openai` 的 `ChatOpenAI` 作为 LLM（可自行替换）。

### 目录
```
langgraph_storm/
  README.md
  requirements.txt
  main.py                # CLI 入口
  state.py               # 全局状态定义
  utils/
    text.py              # 文本与引用清洗工具
    embedding.py         # 轻量哈希向量嵌入
  tools/
    retriever.py         # Tavily REST 检索器（并行+重试）
  nodes/
    planner.py           # Moderator 规划（选择/生成问题）
    question_to_queries.py
    retrieve.py
    answer.py
    polish.py            # 回答润色
    outline.py           # 生成大纲
    knowledge_base.py
    warmstart.py         # 多专家暖启动
    report.py
```

### 安装
建议使用 Python 3.10+。
```bash
cd langgraph_storm
python -m venv .venv
. .venv/Scripts/activate  # Windows; Linux/macOS 使用 source .venv/bin/activate
pip install -r requirements.txt
```

### 环境变量
```
OPENAI_API_KEY=<your-openai-key>   # LangGraph LLM 节点使用（OpenAI 模式）
TAVILY_API_KEY=<your-tavily-key>   # 检索使用

# 若使用 DashScope/Qwen 兼容模式：
OPENAI_API_TYPE=dashscope
DASHSCOPE_API_KEY=<your-dashscope-key>
# 可选，默认就是这个：
DASHSCOPE_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1

# 若使用自建 vLLM/OpenAI 兼容接口：
OPENAI_API_TYPE=custom
OPENAI_BASE_URL=https://your-vllm-endpoint/v1
OPENAI_API_KEY=<your-key>

# 若使用自建检索服务：
RETRIEVER_ENDPOINT=https://your-retriever-endpoint
RETRIEVER_API_KEY=<optional-key>
```

### 运行示例
```bash
# 在仓库根目录执行
python -m langgraph_storm.main \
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

更多 CLI 选项：
- `--model-planner/--model-answer/--model-polish/--model-outline`：不同节点可用不同模型（默认同一模型）。
- `--moderator-override-threshold`：连续回答多少次后强制 Moderator 插话。
- `--rag-only`：纯 RAG 基线，跳过暖启动。
- `--retry/--max-threads`：检索重试与并发。
- `--retriever tavily|custom`：custom 将调用 `RETRIEVER_ENDPOINT`。

输出：
- 控制台会打印每一轮 Moderator 的问题与 Expert 的带引用回答。
- `--output` 指定路径会保存最终的 Markdown 报告。

### 更换模型或检索
- 模型：在 `main.py` 替换 `ChatOpenAI` 配置即可（如 `gpt-4o-mini`）。
- 检索：实现 `tools/retriever.py` 中的 `BaseRetriever` 子类并注入 `build_graph` 即可。

### 与原项目的区别
- 完全独立的文件夹与依赖，未导入 `knowledge_storm` 任意模块。
- 用 LangGraph 管理节点与有向边，包含 Moderator 插话、多专家轮换、暖启动初始 mindmap。
- 轻量嵌入（哈希向量）完成 KB 合并/重组，引用编号写入报告，并附参考列表。
- 代码更轻量，便于二次开发或迁移到不同的 LLM/检索服务。

### 已知限制
- 嵌入为简化版哈希向量，仅用于示范；可替换为真实向量服务（OpenAI/阿里等）。
- 检索器目前只接 Tavily，如需 Bing/Brave/Serper 可在 `tools/retriever.py` 增加。
- 多专家仍串行执行，可在 LangGraph 中使用并行分支扩展。

## Agent 交互流程（详述）

1) 暖启动（可跳过）：`warmstart.py` 生成多名专家（角色+简介），对每位专家跑若干轮“提出问题→拆分查询→检索→回答”，直接写入对话历史（不存储知识库）。
2) 主循环（每轮）：
   - `planner.py`：Moderator 判断是否需要插话/提问（连续回答阈值），生成新问题并轮换专家。
   - `question_to_queries.py`：将问题拆成 2-3 个检索查询。
   - `retrieve.py`：并发+重试检索（Tavily 或自建 HTTP 检索）。
   - `answer.py`：专家基于检索结果生成带引用回答。
   - `polish.py`：可选润色，保留引用。
   - `knowledge_base.py`：仅推进轮次、清理本轮缓存（不再写入知识库）。
3) 报告生成：
   - `outline.py`：基于已提出的问题生成大纲。
   - `report.py`：以大纲条目为章节标题，将对话中的回答填入章节，并写出参考资料。
4) 日志与导出：`--output` 保存 Markdown 报告，`--save-log` 导出对话、知识库、大纲和报告 JSON。


已适配自建 vLLM/OpenAI 兼容接口与自建检索服务，并支持远程 embedding：

main.py：新增 build_llm_configurable 支持 OPENAI_BASE_URL/CUSTOM_OPENAI_BASE_URL + 自建 key，默认用它构建各节点 LLM；--retriever 支持 custom（HTTP 自建检索）；--embedder-type 支持 remote（自建 embedding）；run 逻辑按 CLI/ENV 选择。
utils/embedding.py：新增 RemoteEmbedder（调用 OpenAI 兼容 embedding 接口，使用 EMBEDDER_BASE_URL/EMBEDDER_API_KEY/EMBEDDER_MODEL），保留简单哈希嵌入。
tools/retriever.py：新增 HttpRetriever，从 RETRIEVER_ENDPOINT（可带 RETRIEVER_API_KEY）拉取结果，兼容自建检索服务。
README.md：补充自建 vLLM/embedding/检索的环境变量和 CLI 说明。
使用要点：

自建 LLM（vLLM）：OPENAI_API_TYPE=custom，OPENAI_BASE_URL=https://your-endpoint/v1，OPENAI_API_KEY=<key>。
自建 embedding（可选）：EMBEDDER_TYPE=remote，EMBEDDER_BASE_URL，EMBEDDER_API_KEY，EMBEDDER_MODEL。
自建检索：--retriever custom，设置 RETRIEVER_ENDPOINT（返回 {"results":[{"title","url","snippet"}]}），可选 RETRIEVER_API_KEY。

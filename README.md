# Financial Asset QA System

一个强调“证据可核查、过程可追踪、结论可解释”的金融问答后端。当前版本的核心思路不是把所有能力塞进一个大而全的 agent，而是把能力拆成边界清晰的 subagent，再由顶层编排器按功能开关和 local-first 规则进行调度。

## 当前架构

后端主链路分成 4 层：

1. `Query Normalizer`
   - 先用 LLM 处理用户原始 query 的口语化、错别字、不规范表达。
   - 输出结构化结果，例如 `intent`、`normalized_query`、`target_entity`、`ticker`、`time_horizon`、`should_use_local_rag`、`should_use_finance_data`、`should_use_web_search`。
   - 目标是让“特斯拉股票最近咋样”“宇树科技2018融资情况如何”这类自然语言先被专业化归一。

2. `Deterministic Planner / Gate`
   - 不再负责理解用户自然语言，而是负责约束执行边界。
   - 只做这些事情：
     - 某个功能没开，就绝不允许分配对应 subagent
     - `local_rag` 开启时，知识类问题必须先尝试本地知识库
     - `web_search` 可以作为补充证据，但不应压过本地证据
     - `visualization` 只有在功能开启且 query 明确需要图表时才加入

3. `Capability-scoped Subagents`
   - 顶层编排器自己不直接调用检索工具。
   - 当前有 4 个独立 worker：
     - `rag-search-subagent`
     - `finance-data-subagent`
     - `web-search-subagent`
     - `visualize-agent`

4. `Synthesis`
   - 汇总多个 subagent 的 `objective_data`、`evidence`、`analysis_notes`
   - 遵循 local-first：
     - 本地证据优先
     - 结构化市场数据优先于网页侧解释
     - 如果本地未命中，再明确说明结论主要来自联网搜索

## Subagent 职责

### `rag-search-subagent`
- 只负责本地知识库检索。
- 适合公司背景、融资历史、投资关系、财报内容、本地文档中的事实性知识。
- 不做网页搜索，不做行情价格分析。

对应 skill：
- [backend/app/finance_agent/skills/rag_search/SKILL.md](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/skills/rag_search/SKILL.md)

### `finance-data-subagent`
- 只负责结构化金融市场数据。
- 支持当前价格、7/30 天趋势、指定日期价格、区间日线。
- 不做新闻解释，不做本地知识检索。

对应 skill：
- [backend/app/finance_agent/skills/financial_search/SKILL.md](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/skills/financial_search/SKILL.md)

### `web-search-subagent`
- 只负责公开网页/新闻证据。
- 默认 `max_results=3`
- 只在联网开关开启且 query/计划需要时使用。

对应 skill：
- [backend/app/finance_agent/skills/web_search/SKILL.md](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/skills/web_search/SKILL.md)

### `visualize-agent`
- 只负责根据已验证的金融数据生成 HTML 片段。
- 不重新检索，不调用金融 API，不调用 RAG，不调用 Web Search。

对应 skill：
- [backend/app/finance_agent/skills/visualize_skill/SKILL.md](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/skills/visualize_skill/SKILL.md)

## 后端能力开关

当前前端还没接 UI 开关，但后端请求已经支持这 4 个布尔参数：

- `enable_local_rag`
- `enable_finance_data`
- `enable_web_search`
- `enable_visualization`

默认值：

- `enable_local_rag = true`
- `enable_finance_data = true`
- `enable_web_search = false`
- `enable_visualization = false`

行为规则：

- 如果某项能力未开启，planner 不允许分配对应 subagent。
- 如果 `enable_local_rag = true`，知识类问题必须先尝试本地知识库。
- 如果 `enable_web_search = true`，联网搜索可以并行补充，但本地证据优先。
- 如果 `enable_visualization = true`，只有 query 明确需要图表时才加入 `visualize-agent`。

## 请求处理流程

```mermaid
flowchart LR
    U[User Query] --> N[LLM Query Normalizer]
    N --> G[Deterministic Planner / Gate]

    G --> RAG[rag-search-subagent]
    G --> FIN[finance-data-subagent]
    G --> WEB[web-search-subagent]

    FIN --> VIZ[visualize-agent]

    RAG --> SYN[Synthesis]
    FIN --> SYN
    WEB --> SYN
    VIZ --> SYN

    SYN --> OUT[ChatResponse JSON]
```

## Local-first 说明

这是当前架构最重要的原则之一：

- 本地知识库可能包含外部网络搜索拿不到的内部/机密/专项材料。
- 因此只要 `enable_local_rag=true`，知识类问题必须先尝试 `rag-search-subagent`。
- 联网搜索不是替代，而是补充。
- 最终回答应该遵循：
  - 本地证据足够：先给本地结论，网页证据只作补充
  - 本地证据不足：明确说明“本地未找到直接证据”，再给联网结果

## 知识库路径

当前 `ChromaDB` 路径已统一成后端级常量：

- [backend/app/__init__.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/__init__.py)

其中：

- `CHROMA_DB_DIR = /Users/wangshiwen/Desktop/workspace/finance_qa/backend/chroma_db`

以下模块都使用同一个常量：

- 运行时 RAG：
  - [backend/app/finance_agent/tools/rag_tool.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/tools/rag_tool.py)
- 离线入库：
  - [backend/ingest.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/ingest.py)
- 清理数据库：
  - [backend/clean_db.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/clean_db.py)

如果需要，也可以通过环境变量覆盖：

```bash
export CHROMA_DB_DIR=/absolute/path/to/chroma_db
```

## 关键文件

- API 入口：
  - [backend/app/main.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/main.py)
- 服务层：
  - [backend/app/services/agent_service.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/services/agent_service.py)
- Query normalize + planning：
  - [backend/app/finance_agent/planner.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/planner.py)
- Deterministic workflow / feature flags：
  - [backend/app/finance_agent/workflow.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/workflow.py)
- Worker agent definitions：
  - [backend/app/finance_agent/agent.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/agent.py)
- Prompt definitions：
  - [backend/app/finance_agent/prompt.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/prompt.py)
- Runtime contracts：
  - [backend/app/finance_agent/contracts.py](/Users/wangshiwen/Desktop/workspace/finance_qa/backend/app/finance_agent/contracts.py)

## Debug / Runner

本地可用 `runner.py` 做白盒调试：

```bash
python3 backend/app/finance_agent/runner.py "特斯拉股票最近咋样"
```

支持 4 个后端开关：

```bash
python3 backend/app/finance_agent/runner.py "宇树科技2018融资情况如何" \
  --disable-finance-data \
  --enable-web-search
```

可用参数：

- `--disable-local-rag`
- `--disable-finance-data`
- `--enable-web-search`
- `--enable-visualization`

Runner 会打印：

- `INPUT`
- `FEATURE FLAGS`
- `EXECUTION PLAN`
- subagent trace
- `FINAL RAW OUTPUT`
- `PARSED WHITEBOX OUTPUT`

## /api/chat 示例

只走本地知识库：

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "宇树科技2018融资情况如何",
    "enable_local_rag": true,
    "enable_finance_data": false,
    "enable_web_search": false,
    "enable_visualization": false
  }'
```

本地优先，同时允许联网补充：

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "特斯拉对宇树科技有过投资吗",
    "enable_local_rag": true,
    "enable_finance_data": false,
    "enable_web_search": true,
    "enable_visualization": false
  }'
```

只走金融数据：

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "BABA最近7天走势如何",
    "enable_local_rag": false,
    "enable_finance_data": true,
    "enable_web_search": false,
    "enable_visualization": false
  }'
```

## 开发守则

- 任何结论必须能回溯到 `objective_data` 或 `rag_evidence`
- 本地证据优先级高于联网网页证据
- 未开启的能力绝不允许被 planner 选中
- simple query 不应被扩展成长链路
- 技术上优先做“normalize 负责理解，gate 负责约束，worker 负责执行”


## 未来
Backend 
- [ ] 【high】优化sub agent工具调用的行为（prompt/skill），提升速度
- [ ] 【high】优化上下文和记忆，针对长上下文进行优化
- [ ] 【med】RAG引入update逻辑，新增知识库不需要删除原数据库
- [ ] 【med】完善智能可视化（目前使用固定脚本渲染）
Web
- [ ] 流式输出模式，子pannel和主pannel进行更多的流式输出结构
- [ ] 历史管理/对话管理

# 角色与任务定义
你现在是一位顶级的全栈 AI 架构师与产品工程师。我们需要共同开发一个【金融资产问答系统（Financial Asset QA System）】。
请仔细阅读以下系统设计规范。阅读完毕后，你的首要任务是：**生成一份详尽的、符合 GitHub 标准的 README.md 项目说明文件，并将以此作为我们后续编写每一行代码的“宪法”。**

---

# 一、 核心产品哲学 (The Philosophy)
本系统的核心价值不在于“大模型有多聪明”，而在于**“可靠性、透明度与前端可核查性”**。
我们要把系统设计成一个“带证据的分析工作台”，而不是黑盒聊天机器人。
核心原则：**Show Evidence, Not Hidden Reasoning.**（展示证据，而不是隐藏的推理过程）。
系统必须清晰界定：哪些是 API 拿到的客观事实，哪些是 RAG 检索到的参考知识，哪些是模型生成的综合推断。

---

# 二、 技术栈选型 (Tech Stack)
* **前端 (Frontend):** React + Tailwind CSS + Framer Motion (用于动画) + Radix UI (用于 Tooltip/Popover 组件) + react-markdown。
* **后端 (Backend):** Python + FastAPI + LangChain / LlamaIndex。
* **RAG & 向量库:** ChromaDB (本地轻量级) + BAAI/bge-small-zh (文本 Embedding 模型) + RecursiveCharacterTextSplitter。
* **外部数据源:** `yfinance` (金融行情) + `DuckDuckGo Search API` (新闻/网页检索)。

---

# 三、 系统核心架构设计 (Architecture)

## 1. 路由模块 (三层漏斗路由)
这是后端的核心大脑，必须严格分层处理用户请求：
* **Level 1: 正则/规则拦截 (Rule-based):** 识别直接的 URL 或特定的强制查询指令。
* **Level 2: 语义路由 (Semantic Router):** 使用轻量级 Embedding 计算意图质心，区分“行情查询”与“基础知识”。
* **Level 3: 大模型工具调用 (LLM Function Calling):** 针对复杂问题，定义排他性的 Tools（如 `Finance_API_Tool`, `Local_RAG_Tool`, `Web_Search_Tool`），让 LLM 决断，并在提示词中注入当前系统时间。

## 2. RAG 知识库模块 (离线与在线分离)
* **离线入库 (Ingestion):** 编写独立的 `ingest.py` 脚本，将本地金融 PDF/TXT 解析入库。切分时必须附加 Metadata（如 `doc_type`, `year`, `company`）。
* **在线检索 (Retrieval):** 结合 Metadata 过滤与 Hybrid Search（向量检索 + 关键词检索）。

## 3. 前端交互界面 (生成式 UI / Copilot Canvas)
弃用纯文本瀑布流，采用**左右双栏布局**：
* **左栏 (Chat Flow):** 用户输入与系统简要结论。
* **右栏 (Data Dashboard):** 渲染富媒体组件（如图表、复杂表格、RAG 来源原文引用）。
* **白盒管线 (Pipeline Visualizer):** 在等待响应时，明确展示后端正在进行意图识别、API 调用还是 RAG 检索。

---

# 四、 前后端交互契约 (JSON Schema)
前后端必须通过以下结构化的 JSON 进行流式或单次数据传递，严禁后端只返回一坨纯 Markdown 文本：

```json
{
  "message_id": "string",
  "role": "assistant",
  "status": "completed | processing",
  "content_blocks": [
    {
      "type": "status_indicator", 
      "content": "正在调用 Yahoo Finance API..."
    },
    {
      "type": "objective_data",
      "data_source": "Market API",
      "content": {"symbol": "BABA", "price": 85.5, "change": "+2.1%"} 
    },
    {
      "type": "rag_evidence",
      "sources": [{"title": "2023科技股研报", "snippet": "..."}]
    },
    {
      "type": "llm_summary",
      "content": "基于上述客观数据，BABA近期呈现上涨趋势... (Markdown 文本)"
    }
  ]
}

Gemini said
这是一个非常激动人心的时刻！经过前面深入的探讨，我们已经把这个系统的“灵魂”彻底勾勒出来了。现在，我们需要把这些高维度的思想，降维成一段结构严密、指令清晰的 Master Prompt（终极提示词）。

你可以直接复制下面这个灰底代码块里的全部内容，新建一个对话，发送给你的编程助手（如 Cursor、Codex 或 Claude 3.5 Sonnet 等）。

这个指令的设计逻辑是：先给 AI 注入我们的“产品哲学”，然后定义前后端“数据契约”，最后给出分阶段的“开发路线图”，并要求它首先输出一份标准的 README.md。

复制以下内容发送给你的编程助手 👇
Markdown
# 角色与任务定义
你现在是一位顶级的全栈 AI 架构师与产品工程师。我们需要共同开发一个【金融资产问答系统（Financial Asset QA System）】。
请仔细阅读以下系统设计规范。阅读完毕后，你的首要任务是：**生成一份详尽的、符合 GitHub 标准的 README.md 项目说明文件，并将以此作为我们后续编写每一行代码的“宪法”。**

---

# 一、 核心产品哲学 (The Philosophy)
本系统的核心价值不在于“大模型有多聪明”，而在于**“可靠性、透明度与前端可核查性”**。
我们要把系统设计成一个“带证据的分析工作台”，而不是黑盒聊天机器人。
核心原则：**Show Evidence, Not Hidden Reasoning.**（展示证据，而不是隐藏的推理过程）。
系统必须清晰界定：哪些是 API 拿到的客观事实，哪些是 RAG 检索到的参考知识，哪些是模型生成的综合推断。

---

# 二、 技术栈选型 (Tech Stack)
* **前端 (Frontend):** React + Tailwind CSS + Framer Motion (用于动画) + Radix UI (用于 Tooltip/Popover 组件) + react-markdown。
* **后端 (Backend):** Python + FastAPI + LangChain / LlamaIndex。
* **RAG & 向量库:** ChromaDB (本地轻量级) + BAAI/bge-small-zh (文本 Embedding 模型) + RecursiveCharacterTextSplitter。
* **外部数据源:** `yfinance` (金融行情) + `DuckDuckGo Search API` (新闻/网页检索)。

---

# 三、 系统核心架构设计 (Architecture)

## 1. 路由模块 (三层漏斗路由)
这是后端的核心大脑，必须严格分层处理用户请求：
* **Level 1: 正则/规则拦截 (Rule-based):** 识别直接的 URL 或特定的强制查询指令。
* **Level 2: 语义路由 (Semantic Router):** 使用轻量级 Embedding 计算意图质心，区分“行情查询”与“基础知识”。
* **Level 3: 大模型工具调用 (LLM Function Calling):** 针对复杂问题，定义排他性的 Tools（如 `Finance_API_Tool`, `Local_RAG_Tool`, `Web_Search_Tool`），让 LLM 决断，并在提示词中注入当前系统时间。

## 2. RAG 知识库模块 (离线与在线分离)
* **离线入库 (Ingestion):** 编写独立的 `ingest.py` 脚本，将本地金融 PDF/TXT 解析入库。切分时必须附加 Metadata（如 `doc_type`, `year`, `company`）。
* **在线检索 (Retrieval):** 结合 Metadata 过滤与 Hybrid Search（向量检索 + 关键词检索）。

## 3. 前端交互界面 (生成式 UI / Copilot Canvas)
弃用纯文本瀑布流，采用**左右双栏布局**：
* **左栏 (Chat Flow):** 用户输入与系统简要结论。
* **右栏 (Data Dashboard):** 渲染富媒体组件（如图表、复杂表格、RAG 来源原文引用）。
* **白盒管线 (Pipeline Visualizer):** 在等待响应时，明确展示后端正在进行意图识别、API 调用还是 RAG 检索。

---

# 四、 前后端交互契约 (JSON Schema)
前后端必须通过以下结构化的 JSON 进行流式或单次数据传递，严禁后端只返回一坨纯 Markdown 文本：

```json
{
  "message_id": "string",
  "role": "assistant",
  "status": "completed | processing",
  "content_blocks": [
    {
      "type": "status_indicator", 
      "content": "正在调用 Yahoo Finance API..."
    },
    {
      "type": "objective_data",
      "data_source": "Market API",
      "content": {"symbol": "BABA", "price": 85.5, "change": "+2.1%"} 
    },
    {
      "type": "rag_evidence",
      "sources": [{"title": "2023科技股研报", "snippet": "..."}]
    },
    {
      "type": "llm_summary",
      "content": "基于上述客观数据，BABA近期呈现上涨趋势... (Markdown 文本)"
    }
  ]
}
```

# 五、 执行指令：生成 README.md
请基于上述所有上下文，立即生成一份名为 README.md 的文档。该文档必须包含以下章节以满足项目验收要求：

项目简介 (Project Overview)：阐述“透明度至上”的设计理念。

系统架构图 (Architecture Diagram)：请使用 Mermaid 语法绘制出包含前端双栏UI、三层漏斗路由、Agent Tool、离线/在线 RAG 的架构图。

技术选型说明 (Tech Stack Justification)：解释为什么选择这些工具（参考上述上下文）。

Prompt 设计思路 (Prompt Engineering)：简述如何通过 Prompt 限制幻觉，并确保结构化输出。

数据来源与 RAG 说明 (Data Sources & RAG Strategy)：说明行情数据来源及带 Metadata 的切分策略。

优化与扩展思考 (Future Work)：讨论关于自动化增量更新、更复杂的表格解析大模型等方向。

快速开始 (Quick Start)：指导如何安装环境及运行。

请直接输出高质量的 Markdown 格式的 README 内容，不要说多余的废话。


我观察到了两个问题 1是编排器的流程基本固定，都会分配给financce research agent去做全部
  的事情，然后可选加入可视化。而不会主动调用rag的工具。我想到的策略是把rag tool交给一个
  sub agent，增加rag的skill，skill里包括的是对query的一些智能性分词和查询之类的，提升rag
  的hit和精度。2是finance research agent的功能太过于杂乱，导致简单的prompt无法控制它去选
  择finance api获取财经数据或者web search获取新闻，我要把它拆成两部分，获取金融数据的
  subagent和web search获取财经新闻的agent，获取数据的agent刚好和visualize的agent紧密相
  连，甚至可以合并visualize为一个。最后，我这个设计哲学把subagent对应为一个tool对应一个
  agent，前端搭配用户可选择的功能开关，比如"联网搜索"对应websearch，financedata对应
  financaapi，visualize对应绘图（默认关闭）localrag对应rag。我要做成类似大模型chat框里的
  那种开关可选，编排器需要根据这个信息调整subagent的活动和编排。如果一个功能未被开启，一
  定不可以选，如果被开启，则按照优先local的规则编排。因此我的agent框架变为，顶层的编排器
  不使用任何工具，指挥三个独立的可以并行调用的subagent进行rag/financedata获取/
  websearch。最后三个subagent按照规范返回其证据和结论，agent进行汇总分析。前端界面新加入
  路由的开关，提示词需要强调编排顺序。比如我问"宇树科技2018融资情况如何"，其实我的
  localfile里面有这些信息，需要进行rag。请你为我实现上述分治，并添加skill，更新prompt。
  实现并发。
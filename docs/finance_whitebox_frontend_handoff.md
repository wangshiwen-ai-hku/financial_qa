# Finance Whitebox Frontend Handoff

## Goal

前端需要把金融问答过程做成可追溯白盒界面，而不是只渲染最终答案。

后端已经提供两类接口：

- `POST /api/chat`
  - 非流式：返回完整 `ChatResponse`
  - 流式：SSE，持续返回 plan / step / completed 事件
- `POST /api/chat/plan`
  - 只返回 planner 结果，不执行 subagent

## Request

```json
{
  "query": "阿里巴巴1月15日为何股价大涨",
  "stream": true,
  "thinking_mode": true,
  "enable_local_rag": true,
  "enable_finance_data": true,
  "enable_web_search": true,
  "enable_visualization": false
}
```

### Request notes

- `stream=true` 时使用 SSE。
- `thinking_mode=true` 时后端会返回 `whitebox`，并在 SSE 中发送中间过程事件。
- `thinking_mode=false` 时前端只需要关注最终答案即可。

## Non-stream Response

主结构：

```json
{
  "message_id": "uuid",
  "role": "assistant",
  "status": "completed",
  "answer_markdown": "最终回答",
  "content_blocks": [],
  "whitebox": {
    "execution_plan": {},
    "execution_trace": [],
    "reasoning": [],
    "evidence_cards": [],
    "visualization": null,
    "layout_hints": {}
  }
}
```

## SSE Event Contract

SSE 使用标准格式：

```text
event: <event_name>
data: {...json...}
```

### Event Types

#### `status`

首个事件。表示会话开始，前端可以初始化消息卡片。

```json
{
  "message_id": "uuid",
  "role": "assistant",
  "status": "processing",
  "answer_markdown": "",
  "content_blocks": [
    {
      "type": "status_indicator",
      "content": "正在规划与执行..."
    }
  ],
  "whitebox": {
    "layout_hints": {
      "preferred_layout": "two_column",
      "answer_panel_order": ["answer", "visualization", "evidence", "trace", "debug"],
      "evidence_tabs": [],
      "default_expanded_trace_steps": []
    }
  }
}
```

#### `plan_ready`

planner 已经完成，可以渲染执行计划。

```json
{
  "execution_plan": {
    "intent": "asset_causal",
    "reasoning": "normalizer=... | planner=...",
    "requires_visualization": false,
    "synthesis_requirements": [],
    "steps": []
  }
}
```

#### `step_started`

单个步骤开始执行。

```json
{
  "step_id": "step_1",
  "executor_name": "finance-data-subagent",
  "executor_type": "subagent",
  "goal": "retrieve market data...",
  "parallel_group": "group_1"
}
```

#### `step_completed`

单个步骤执行完成。前端应增量更新 trace、reasoning、evidence。

```json
{
  "step_id": "step_1",
  "executor_name": "finance-data-subagent",
  "status": "success",
  "summary": "仅基于金融数据的总结",
  "whitebox_trace": [
    "step 1: call Finance_Get_Daily_Bars",
    "step 2: stop after objective data is sufficient"
  ],
  "evidence": [],
  "objective_data": {}
}
```

可视化步骤完成时会附带：

```json
{
  "visualization": {
    "chart_type": "line",
    "title": "BABA price around 2026-01-15",
    "html_content": "<section>...</section>",
    "description": "..."
  }
}
```

#### `completed`

最终完整响应。其结构与非流式 `POST /api/chat` 完全一致。

#### `error`

后端执行异常。

```json
{
  "message_id": "uuid",
  "error": "..."
}
```

## Whitebox Field Guide

### `whitebox.execution_plan`

前端渲染为“计划面板”。

- `intent`
- `reasoning`
- `requires_visualization`
- `steps[]`

### `whitebox.execution_trace`

前端渲染为“时间线 / 执行链路”。

每个节点建议展示：

- `sequence`
- `executor_name`
- `status`
- `title`
- `summary`
- `depends_on`
- `whitebox_trace`
- `raw_output`

`raw_output` 默认折叠显示，作为 debug drawer。

### `whitebox.reasoning`

前端渲染为“Thinking / Logs”。

推荐按 `kind` 分组：

- `planner_reasoning`
- `analysis_notes`
- `whitebox_trace`
- `synthesis`

### `whitebox.evidence_cards`

前端渲染为“证据卡片区”。

#### `finance_data`

- 标题：`title`
- 摘要：`summary`
- 数据 JSON：`metadata`
- 跳转链接：`locator.url`

#### `local_rag`

- 标题：`title`
- 原文片段：`snippet`
- 高亮文本：`highlight_text`
- 文件名：`locator.file_name`
- 页码：`locator.page_number`
- 文件路径：`locator.file_path`

后续若做 PDF 高亮：

- 用 `locator.file_path` 打开文档
- 优先根据 `highlight_text` 做页内文本定位

#### `web_search`

- 标题：`title`
- 摘要：`snippet`
- URL：`locator.url`
- 域名：`metadata.domain`
- 查询词：`metadata.query`

### `whitebox.visualization`

若不为空，直接把 `html_content` 挂入容器渲染。

## Recommended Page Layout

推荐双栏布局：

### Left Column

- Answer
- Visualization
- Evidence Tabs

### Right Column

- Execution Plan
- Execution Trace
- Thinking / Logs
- Raw JSON

移动端改为纵向堆叠，顺序使用：

- `layout_hints.answer_panel_order`

## State Management Recommendation

建议前端维护一个 `ChatWhiteboxState`：

```ts
type ChatWhiteboxState = {
  messageId: string | null
  status: "idle" | "processing" | "completed" | "error"
  answerMarkdown: string
  executionPlan: any | null
  executionTrace: any[]
  reasoning: any[]
  evidenceCards: any[]
  visualization: any | null
  rawEvents: Array<{ event: string; payload: any }>
}
```

### SSE merge strategy

- `status`: 初始化 state
- `plan_ready`: 更新 `executionPlan`
- `step_started`: 给 trace 节点置为 running
- `step_completed`:
  - 更新 trace 节点状态
  - 将 `whitebox_trace` 追加到 `reasoning`
  - 将 `evidence` 转成卡片追加到证据区
- `completed`: 用最终完整 payload 覆盖一次，确保与后端最终状态一致

## Suggested Frontend Files

可交给前端助手直接创建：

- `src/types/financeWhitebox.ts`
- `src/api/financeChat.ts`
- `src/hooks/useFinanceChatStream.ts`
- `src/components/chat/AnswerPanel.tsx`
- `src/components/chat/EvidenceTabs.tsx`
- `src/components/chat/EvidenceCard.tsx`
- `src/components/chat/ExecutionPlanPanel.tsx`
- `src/components/chat/ExecutionTracePanel.tsx`
- `src/components/chat/ThinkingPanel.tsx`
- `src/components/chat/RawDebugDrawer.tsx`
- `src/utils/mergeSseWhiteboxEvent.ts`

## Important UI Rules

- 不要把 `raw_output` 默认展开。
- 不要把 `reasoning` 和 `evidence` 混在一个列表里。
- 本地 RAG、金融数据、网页证据必须分 tab。
- `completed` 事件到达后必须用最终 payload 覆盖一次本地增量状态，避免前后不一致。
- 对 `thinking_mode=false` 做兼容：此时白盒面板可以整体隐藏。

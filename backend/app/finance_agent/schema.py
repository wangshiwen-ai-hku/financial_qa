"""HTTP contracts for finance agent whitebox chat responses."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """聊天请求体（支持多模态）。"""

    request_id: Optional[str] = Field(None, description="前端生成的请求 ID，用于流式事件和最终响应对齐。")
    query: str = Field(..., min_length=1, description="用户输入的问题")
    stream: bool = Field(False, description="是否使用 SSE 流式返回")
    thinking_mode: bool = Field(True, description="是否返回结构化 whitebox reasoning / trace。默认开启。")
    image_base64: Optional[str] = Field(None, description="Base64 编码的图片数据。支持 PNG/JPEG/WEBP。")
    image_url: Optional[str] = Field(None, description="图片的 URL 地址。与 image_base64 二选一即可。")
    enable_local_rag: bool = Field(True, description="是否允许本地知识库检索。默认开启。")
    enable_finance_data: bool = Field(True, description="是否允许金融行情/历史价格检索。默认开启。")
    enable_web_search: bool = Field(False, description="是否允许联网搜索公开网页/新闻。默认关闭。")
    enable_visualization: bool = Field(False, description="是否允许生成可视化结果。默认关闭。")
    conversation_history: List["ConversationMemoryEntry"] = Field(default_factory=list, description="前端传入的多轮对话主消息历史。")


class StatusIndicatorBlock(BaseModel):
    type: Literal["status_indicator"]
    content: str


class ObjectiveDataBlock(BaseModel):
    type: Literal["objective_data"]
    data_source: str
    content: Dict[str, Any]
    source_label: Optional[str] = None
    source_url: Optional[str] = None


class RAGEvidenceSource(BaseModel):
    title: str
    snippet: str
    url: Optional[str] = None
    source: Optional[str] = None
    published_at: Optional[str] = None
    source_type: Optional[str] = None
    file_path: Optional[str] = None
    file_name: Optional[str] = None
    page_number: Optional[int] = None
    chunk_type: Optional[str] = None
    highlight_text: Optional[str] = None
    relevance: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RAGEvidenceBlock(BaseModel):
    type: Literal["rag_evidence"]
    sources: List[RAGEvidenceSource]


class LLMSummaryBlock(BaseModel):
    type: Literal["llm_summary"]
    content: str


class ImageAnalysisBlock(BaseModel):
    type: Literal["image_analysis"]
    analysis: str
    image_url: Optional[str] = None


class ToolExecutionBlock(BaseModel):
    type: Literal["tool_execution"]
    tool_name: str
    status: Literal["running", "success", "failed", "skipped"]
    summary: Optional[str] = None


class HTMLRenderBlock(BaseModel):
    type: Literal["html_render"]
    html_content: str
    description: Optional[str] = None
    chart_type: Optional[str] = None
    title: Optional[str] = None


ContentBlock = Union[
    StatusIndicatorBlock,
    ObjectiveDataBlock,
    RAGEvidenceBlock,
    LLMSummaryBlock,
    ImageAnalysisBlock,
    ToolExecutionBlock,
    HTMLRenderBlock,
]


class PlanStepView(BaseModel):
    id: str
    executor_type: str
    executor_name: str
    goal: str
    action_input: str
    depends_on: List[str] = Field(default_factory=list)
    parallel_group: Optional[str] = None


class ExecutionPlanView(BaseModel):
    intent: str
    reasoning: str
    requires_visualization: bool = False
    synthesis_requirements: List[str] = Field(default_factory=list)
    steps: List[PlanStepView] = Field(default_factory=list)


class EvidenceLocator(BaseModel):
    locator_type: Literal["local_file", "web_page", "finance_site", "image", "tool_output"]
    label: Optional[str] = None
    url: Optional[str] = None
    file_path: Optional[str] = None
    file_name: Optional[str] = None
    page_number: Optional[int] = None
    chunk_type: Optional[str] = None


class EvidenceCard(BaseModel):
    id: str
    cite_key: Optional[str] = None
    reference_index: Optional[int] = None
    evidence_type: Literal["local_rag", "web_search", "finance_data", "image_analysis", "subagent"]
    title: str
    summary: Optional[str] = None
    snippet: str
    source_label: Optional[str] = None
    published_at: Optional[str] = None
    relevance: Optional[str] = None
    highlight_text: Optional[str] = None
    locator: EvidenceLocator
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RuntimeArtifact(BaseModel):
    artifact_id: str
    cite_key: Optional[str] = None
    artifact_type: Literal["evidence", "metric", "chart", "table", "image_analysis", "text", "other"]
    subtype: Optional[str] = None
    title: str
    summary: Optional[str] = None
    content: Dict[str, Any] = Field(default_factory=dict)
    source: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    produced_by: Optional[str] = None
    step_id: Optional[str] = None
    reference_index: Optional[int] = None


class EvidenceReference(BaseModel):
    artifact_id: str
    cite_key: Optional[str] = None
    reference_index: Optional[int] = None
    title: str
    summary: Optional[str] = None
    evidence_type: Optional[str] = None


class ConversationMemoryEntry(BaseModel):
    message_id: Optional[str] = None
    role: Literal["user", "assistant"]
    run_id: Optional[str] = None
    content: str
    summary: Optional[str] = None
    referenced_artifact_ids: List[str] = Field(default_factory=list)
    evidence_references: List[EvidenceReference] = Field(default_factory=list)


class SubagentMessageView(BaseModel):
    id: str
    session_id: str
    step_id: str
    actor: str
    sequence: int
    kind: Literal["assistant", "status", "todo"]
    visibility: Literal["internal", "shared"] = "internal"
    content: str
    activity_id: Optional[str] = None
    subgraph_label: Optional[str] = None


class SubagentSessionView(BaseModel):
    session_id: str
    step_id: str
    executor_name: str
    status: Literal["pending", "running", "success", "failed", "skipped"]
    message_ids: List[str] = Field(default_factory=list)
    artifact_ids: List[str] = Field(default_factory=list)
    messages: List[SubagentMessageView] = Field(default_factory=list)


class ReasoningEntry(BaseModel):
    id: str
    stage: str
    kind: Literal["planner_reasoning", "analysis_notes", "whitebox_trace", "synthesis", "log"]
    content: str


class ExecutionTraceStep(BaseModel):
    step_id: str
    sequence: int
    stage: Literal["planner", "subagent", "visualization", "synthesis"]
    executor_type: str
    executor_name: str
    status: Literal["running", "success", "failed", "skipped"]
    title: str
    summary: Optional[str] = None
    depends_on: List[str] = Field(default_factory=list)
    parallel_group: Optional[str] = None
    whitebox_trace: List[str] = Field(default_factory=list)
    raw_output: Optional[Dict[str, Any]] = None


class RuntimeStep(BaseModel):
    step_id: str
    executor_name: str
    executor_type: str
    status: Literal["pending", "running", "success", "failed", "skipped"]
    title: str
    summary: Optional[str] = None
    depends_on: List[str] = Field(default_factory=list)
    parallel_group: Optional[str] = None
    trace: List[str] = Field(default_factory=list)
    objective_data: Optional[Dict[str, Any]] = None
    artifacts: List[RuntimeArtifact] = Field(default_factory=list)
    raw_output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class RuntimeEvent(BaseModel):
    event: Literal[
        "status",
        "plan_ready",
        "step_started",
        "step_progress",
        "step_completed",
        "artifact_emitted",
        "reasoning",
        "completed",
        "error",
    ]
    run_id: Optional[str] = None
    step_id: Optional[str] = None
    sequence: int
    payload: Dict[str, Any] = Field(default_factory=dict)


class RuntimePayload(BaseModel):
    run_id: Optional[str] = None
    status: Literal["processing", "completed", "failed"] = "processing"
    execution_plan: Optional[ExecutionPlanView] = None
    steps: List[RuntimeStep] = Field(default_factory=list)
    events: List[RuntimeEvent] = Field(default_factory=list)
    reasoning: List[ReasoningEntry] = Field(default_factory=list)
    artifacts: List[RuntimeArtifact] = Field(default_factory=list)
    subagent_sessions: List[SubagentSessionView] = Field(default_factory=list)
    raw_runtime_events: List[Dict[str, Any]] = Field(default_factory=list)
    layout_hints: Optional["FrontendLayoutHints"] = None


class FrontendLayoutHints(BaseModel):
    answer_panel_order: List[str] = Field(default_factory=list)
    evidence_tabs: List[str] = Field(default_factory=list)
    default_expanded_trace_steps: List[str] = Field(default_factory=list)
    preferred_layout: Literal["two_column", "single_column"] = "two_column"


class WhiteboxPayload(BaseModel):
    runtime: Optional[RuntimePayload] = None
    artifacts: List[RuntimeArtifact] = Field(default_factory=list)
    execution_plan: Optional[ExecutionPlanView] = None
    execution_trace: List[ExecutionTraceStep] = Field(default_factory=list)
    reasoning: List[ReasoningEntry] = Field(default_factory=list)
    evidence_cards: List[EvidenceCard] = Field(default_factory=list)
    visualization: Optional[HTMLRenderBlock] = None
    layout_hints: Optional[FrontendLayoutHints] = None


class ChatResponse(BaseModel):
    request_id: Optional[str] = None
    message_id: str
    role: Literal["assistant"]
    status: Literal["completed", "processing"]
    answer_markdown: str = ""
    content_blocks: List[ContentBlock] = Field(default_factory=list)
    message_memory: Optional[ConversationMemoryEntry] = None
    whitebox: Optional[WhiteboxPayload] = None


def dump_model(model: BaseModel) -> Dict[str, Any]:
    """兼容 Pydantic v1/v2 的字典导出。"""

    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json", warnings=False)
    return model.dict()

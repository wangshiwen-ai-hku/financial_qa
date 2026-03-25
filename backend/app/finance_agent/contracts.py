"""Internal contracts for finance agent orchestration.

These models are intentionally separate from ``schema.py``.
``schema.py`` defines the HTTP request/response contract.
This module defines runtime envelopes exchanged inside the agent workflow.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


class EvidenceItem(BaseModel):
    title: str
    snippet: str
    url: Optional[str] = None
    source: Literal["finance_api", "web_search", "local_rag", "image_analysis", "subagent"] | str
    published_at: Optional[str] = None
    relevance: Optional[str] = None


class PlanStep(BaseModel):
    id: str
    executor_type: Literal["subagent", "direct_tool", "synthesis", "visualization"]
    executor_name: str
    goal: str
    action_input: str
    depends_on: List[str] = Field(default_factory=list)
    parallel_group: Optional[str] = None


class ExecutionPlanPayload(BaseModel):
    """Structured plan produced before execution."""

    intent: Literal["asset_snapshot", "asset_trend", "asset_causal", "knowledge", "image", "mixed"]
    reasoning: str
    requires_visualization: bool = False
    steps: List[PlanStep] = Field(default_factory=list)
    synthesis_requirements: List[str] = Field(default_factory=list)


class NormalizedQueryPayload(BaseModel):
    """Structured query normalization result produced before planning."""

    original_query: str
    normalized_query: str
    intent: Literal["asset_snapshot", "asset_trend", "asset_causal", "knowledge", "image", "mixed"]
    target_entity: Optional[str] = None
    ticker: Optional[str] = None
    time_horizon: Optional[str] = None
    wants_causal_analysis: bool = False
    wants_visualization: bool = False
    should_use_local_rag: bool = False
    should_use_finance_data: bool = False
    should_use_web_search: bool = False
    reasoning: str = ""


class FinanceSearchPayload(BaseModel):
    """Structured payload returned by ``finance-search-subagent``."""

    query_type: Literal["asset_snapshot", "asset_trend", "asset_causal"]
    objective_data: Optional[Dict[str, Any]] = None
    evidence: List[EvidenceItem] = Field(default_factory=list)
    analysis_notes: str = ""
    uncertainty: Optional[str] = None
    whitebox_trace: List[str] = Field(default_factory=list)


class VisualizationPayload(BaseModel):
    """Structured payload returned by ``visualize-agent``."""

    chart_type: Literal["line", "bar", "table", "none"]
    title: str
    html_content: str
    description: Optional[str] = None
    data_dependencies: List[str] = Field(default_factory=list)
    whitebox_trace: List[str] = Field(default_factory=list)


class OrchestratorPayload(BaseModel):
    """Structured payload returned by the top-level orchestrator."""

    route: Literal[
        "finance_search_subagent",
        "local_rag_tool",
        "image_analysis_tool",
        "visualize_subagent",
        "mixed",
    ]
    reason: str
    tool_trace: List[str] = Field(default_factory=list)
    objective_data: Optional[Dict[str, Any]] = None
    evidence: List[EvidenceItem] = Field(default_factory=list)
    image_analysis: Optional[str] = None
    visualization: Optional[Dict[str, Any]] = None
    final_answer_markdown: str


def extract_json_object(text: str | list[dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from raw model text."""

    if not text:
        return None

    # Handle list of content parts (e.g. Google Gemini multimodal format)
    if isinstance(text, list):
        parts = []
        for part in text:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        text = "".join(parts)

    if not isinstance(text, str):
        return None

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

    match = JSON_BLOCK_RE.search(text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    return None


def parse_finance_search_payload(raw: str | Dict[str, Any]) -> FinanceSearchPayload:
    """Parse a structured payload from subagent output."""

    if isinstance(raw, dict):
        data = raw
    else:
        data = extract_json_object(raw)
        if data is None:
            data = {
                "query_type": "asset_snapshot",
                "objective_data": None,
                "evidence": [],
                "analysis_notes": raw.strip(),
                "uncertainty": "subagent_output_not_json",
                "whitebox_trace": ["subagent returned unstructured text"],
            }
    return FinanceSearchPayload.model_validate(data)


def parse_execution_plan_payload(raw: str | Dict[str, Any]) -> ExecutionPlanPayload:
    """Parse an execution plan from planner output."""

    if isinstance(raw, dict):
        data = raw
    else:
        data = extract_json_object(raw)
        if data is None:
            data = {
                "intent": "mixed",
                "reasoning": "planner_output_not_json",
                "requires_visualization": False,
                "steps": [],
                "synthesis_requirements": [],
            }
    return ExecutionPlanPayload.model_validate(data)


def parse_normalized_query_payload(raw: str | Dict[str, Any], original_query: str = "") -> NormalizedQueryPayload:
    """Parse a normalized-query payload from model output."""

    if isinstance(raw, dict):
        data = raw
    else:
        data = extract_json_object(raw)
        if data is None:
            data = {
                "original_query": original_query,
                "normalized_query": original_query,
                "intent": "mixed",
                "target_entity": None,
                "ticker": None,
                "time_horizon": None,
                "wants_causal_analysis": False,
                "wants_visualization": False,
                "should_use_local_rag": False,
                "should_use_finance_data": False,
                "should_use_web_search": False,
                "reasoning": "normalizer_output_not_json",
            }
    if "original_query" not in data:
        data["original_query"] = original_query
    if "normalized_query" not in data:
        data["normalized_query"] = original_query
    return NormalizedQueryPayload.model_validate(data)


def parse_visualization_payload(raw: str | Dict[str, Any]) -> VisualizationPayload:
    """Parse a visualization payload from subagent output."""

    if isinstance(raw, dict):
        data = raw
    else:
        data = extract_json_object(raw)
        if data is None:
            data = {
                "chart_type": "none",
                "title": "Visualization unavailable",
                "html_content": "",
                "description": raw.strip(),
                "data_dependencies": [],
                "whitebox_trace": ["visualize subagent returned unstructured text"],
            }
    return VisualizationPayload.model_validate(data)


def parse_orchestrator_payload(raw: str | Dict[str, Any]) -> OrchestratorPayload:
    """Parse the top-level orchestrator payload."""

    if isinstance(raw, dict):
        data = raw
    else:
        data = extract_json_object(raw)
        if data is None:
            data = {
                "route": "mixed",
                "reason": "orchestrator_output_not_json",
                "tool_trace": [],
                "objective_data": None,
                "evidence": [],
                "image_analysis": None,
                "visualization": None,
                "final_answer_markdown": raw.strip(),
            }
    return OrchestratorPayload.model_validate(data)

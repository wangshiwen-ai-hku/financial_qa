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
    cite_key: Optional[str] = None
    url: Optional[str] = None
    source: Literal["finance_api", "web_search", "local_rag", "image_analysis", "subagent"] | str
    published_at: Optional[str] = None
    relevance: Optional[str] = None


class ArtifactItem(BaseModel):
    cite_key: Optional[str] = None
    artifact_type: Literal["evidence", "metric", "chart", "table", "image_analysis", "text", "other"] | str
    subtype: Optional[str] = None
    title: str
    summary: Optional[str] = None
    content: Dict[str, Any] = Field(default_factory=dict)
    source: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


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


class SubagentPayload(BaseModel):
    """Structured payload returned by capability-scoped subagents."""

    agent_type: Optional[str] = None
    query_type: Optional[Literal["asset_snapshot", "asset_trend", "asset_causal"]] = None
    objective_data: Optional[Dict[str, Any]] = None
    summary: str = ""
    artifacts: List[ArtifactItem] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    analysis_notes: str = ""
    uncertainty: Optional[str] = None
    trace: List[str] = Field(default_factory=list)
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
        "finance_data_subagent",
        "local_rag_tool",
        "rag_search_subagent",
        "web_search_subagent",
        "image_analysis_tool",
        "visualize_subagent",
        "mixed",
    ]
    reason: str
    tool_trace: List[str] = Field(default_factory=list)
    referenced_artifact_ids: List[str] = Field(default_factory=list)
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


def _normalize_route(route: Any) -> str:
    raw = str(route or "").strip()
    if not raw:
        return "mixed"

    normalized = raw.lower().replace("-", "_")
    route_aliases = {
        "finance_data_subagent": "finance_data_subagent",
        "finance_data_agent": "finance_data_subagent",
        "local_rag_tool": "local_rag_tool",
        "rag_search_subagent": "rag_search_subagent",
        "rag_search_agent": "rag_search_subagent",
        "web_search_subagent": "web_search_subagent",
        "web_search_agent": "web_search_subagent",
        "image_analysis_tool": "image_analysis_tool",
        "visualize_subagent": "visualize_subagent",
        "visualize_agent": "visualize_subagent",
        "mixed": "mixed",
    }
    return route_aliases.get(normalized, "mixed")


def _infer_evidence_source(item: Dict[str, Any]) -> str:
    source = item.get("source") or item.get("source_label")
    if isinstance(source, str) and source.strip():
        lowered = source.strip().lower()
        if "web" in lowered or "duckduckgo" in lowered or "news" in lowered:
            return "web_search"
        if "finance" in lowered or "yahoo" in lowered or "market" in lowered:
            return "finance_api"
        if "rag" in lowered or "local" in lowered:
            return "local_rag"
        if "image" in lowered:
            return "image_analysis"
        if "subagent" in lowered:
            return "subagent"

    locator = item.get("locator") or {}
    if isinstance(locator, dict):
        locator_type = str(locator.get("locator_type") or "").lower()
        if locator_type == "web_page":
            return "web_search"
        if locator_type == "local_file":
            return "local_rag"
        if locator_type == "finance_site":
            return "finance_api"
        if locator_type == "image":
            return "image_analysis"

    if item.get("file_path") or item.get("file_name"):
        return "local_rag"
    if item.get("url"):
        return "web_search"
    return "subagent"


def _normalize_evidence_item(item: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(item, dict):
        return None

    locator = item.get("locator") or {}
    metadata = dict(item.get("metadata") or {})

    title = item.get("title") or metadata.get("title") or "Untitled evidence"
    snippet = (
        item.get("snippet")
        or item.get("content")
        or item.get("highlight_text")
        or item.get("summary")
        or metadata.get("snippet")
        or ""
    )
    url = item.get("url")
    if not url and isinstance(locator, dict):
        url = locator.get("url")

    published_at = item.get("published_at") or metadata.get("published_at")
    relevance = item.get("relevance") or metadata.get("relevance")
    source = _infer_evidence_source(item)

    normalized = {
        "title": str(title),
        "snippet": str(snippet),
        "cite_key": str(item.get("cite_key")) if isinstance(item.get("cite_key"), str) and item.get("cite_key") else None,
        "url": str(url) if isinstance(url, str) and url else None,
        "source": source,
        "published_at": str(published_at) if isinstance(published_at, str) and published_at else None,
        "relevance": str(relevance) if isinstance(relevance, str) and relevance else None,
    }
    return normalized


def _normalize_evidence_list(items: Any) -> List[Dict[str, Any]]:
    if not isinstance(items, list):
        return []
    normalized_items: List[Dict[str, Any]] = []
    for item in items:
        normalized = _normalize_evidence_item(item)
        if normalized:
            normalized_items.append(normalized)
    return normalized_items


def _normalize_artifact_item(item: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    artifact_type = str(item.get("artifact_type") or "other").strip() or "other"
    title = str(item.get("title") or "Untitled artifact")
    summary = item.get("summary")
    content = item.get("content") if isinstance(item.get("content"), dict) else {}
    source = item.get("source") if isinstance(item.get("source"), dict) else {}
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    subtype = item.get("subtype")
    return {
        "cite_key": str(item.get("cite_key")) if isinstance(item.get("cite_key"), str) and item.get("cite_key") else None,
        "artifact_type": artifact_type,
        "subtype": str(subtype) if isinstance(subtype, str) and subtype else None,
        "title": title,
        "summary": str(summary) if isinstance(summary, str) and summary else None,
        "content": content,
        "source": source,
        "metadata": metadata,
    }


def _normalize_artifact_list(items: Any) -> List[Dict[str, Any]]:
    if not isinstance(items, list):
        return []
    normalized_items: List[Dict[str, Any]] = []
    for item in items:
        normalized = _normalize_artifact_item(item)
        if normalized:
            normalized_items.append(normalized)
    return normalized_items


def parse_subagent_payload(raw: str | Dict[str, Any]) -> SubagentPayload:
    """Parse a structured payload from a capability-scoped subagent."""

    if isinstance(raw, dict):
        data = raw
    else:
        data = extract_json_object(raw)
        if data is None:
            data = {
                "agent_type": None,
                "query_type": "asset_snapshot",
                "objective_data": None,
                "evidence": [],
                "analysis_notes": raw.strip(),
                "uncertainty": "subagent_output_not_json",
                "whitebox_trace": ["subagent returned unstructured text"],
            }
    if not data.get("query_type"):
        agent_type = str(data.get("agent_type") or "").strip().lower()
        objective_data = data.get("objective_data") if isinstance(data.get("objective_data"), dict) else {}
        if agent_type == "finance_data":
            data["query_type"] = "asset_trend" if objective_data.get("period") or objective_data.get("trend") else "asset_snapshot"
        else:
            data["query_type"] = "asset_snapshot"
    data["evidence"] = _normalize_evidence_list(data.get("evidence"))
    data["artifacts"] = _normalize_artifact_list(data.get("artifacts"))
    if not data.get("trace") and isinstance(data.get("whitebox_trace"), list):
        data["trace"] = data.get("whitebox_trace")
    return SubagentPayload.model_validate(data)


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
                "referenced_artifact_ids": [],
                "image_analysis": None,
                "visualization": None,
                "final_answer_markdown": raw.strip(),
            }
    data["route"] = _normalize_route(data.get("route"))
    return OrchestratorPayload.model_validate(data)

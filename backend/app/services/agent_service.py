"""Backend service using the same orchestrator graph as runner.py."""

from __future__ import annotations

import asyncio
import ast
import json
import re
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional
from urllib.parse import urlparse
from uuid import uuid4

from app.finance_agent.agent import create_finance_agent, plan_query
from app.finance_agent.contracts import (
    extract_json_object,
    parse_orchestrator_payload,
    parse_subagent_payload,
    parse_visualization_payload,
)
from app.finance_agent.schema import (
    ChatResponse,
    ConversationMemoryEntry,
    ContentBlock,
    EvidenceCard,
    EvidenceLocator,
    EvidenceReference,
    ExecutionPlanView,
    ExecutionTraceStep,
    FrontendLayoutHints,
    HTMLRenderBlock,
    LLMSummaryBlock,
    ObjectiveDataBlock,
    PlanStepView,
    RAGEvidenceBlock,
    RAGEvidenceSource,
    ReasoningEntry,
    RuntimeArtifact,
    RuntimeEvent,
    RuntimePayload,
    RuntimeStep,
    StatusIndicatorBlock,
    SubagentMessageView,
    SubagentSessionView,
    ToolExecutionBlock,
    WhiteboxPayload,
    dump_model,
)
from app.finance_agent.workflow import FeatureFlags
from app.utils.colored_logger import init_default_logger, log_agent, log_error, log_state, log_tool

try:
    import httpx
except Exception:  # pragma: no cover
    httpx = None


init_default_logger(__name__)


def _log(msg: str, *, level: str = "info") -> None:
    log_agent("AgentService", msg, level=level)


def _log_header(title: str) -> None:
    log_state(title, level="info")


def _log_error(msg: str) -> None:
    log_error(f"[AgentService] {msg}")


def _json_preview(value: Any, limit: int = 1200) -> str:
    try:
        rendered = json.dumps(value, ensure_ascii=False, indent=2)
    except Exception:
        rendered = str(value)
    if len(rendered) <= limit:
        return rendered
    return rendered[:limit] + "...<truncated>"


def _is_transient_stream_error(exc: Exception) -> bool:
    message = str(exc or "").lower()
    transient_markers = [
        "server disconnected without sending a response",
        "remoteprotocolerror",
        "connection reset",
        "connection aborted",
        "timed out",
        "timeout",
        "temporarily unavailable",
    ]
    if any(marker in message for marker in transient_markers):
        return True
    if httpx is not None and isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    return isinstance(exc, (ConnectionError, TimeoutError, OSError))


def _safe_content_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content)


def _slugify_cite_key(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    return normalized[:48] or "evidence"


INLINE_CITATION_RE = re.compile(r"\[\d+\]")
ARTIFACT_CITATION_RE = re.compile(r"\[@([A-Za-z0-9._:-]+)\]")
STEP_CITATION_RE = re.compile(r"\[@(step_\d+)(?:[#:]([0-9]+))?\]")
TODO_LINE_RE = re.compile(r"^\s*(?:- \[.\]|-|\*|\d+\.)\s+(.+)$", re.MULTILINE)
SIGNED_NUMBER_RE = re.compile(r'([:\[,]\s*)\+(\d+(?:\.\d+)?)')


class FinanceAgent:
    _GENERIC_GRAPH_NODES = {
        "__start__",
        "__end__",
        "branch:to:tools",
        "call_model",
        "model",
        "tools",
    }

    def _build_feature_flags(
        self,
        enable_local_rag: bool = True,
        enable_finance_data: bool = True,
        enable_web_search: bool = False,
        enable_visualization: bool = False,
    ) -> FeatureFlags:
        return FeatureFlags(
            local_rag=enable_local_rag,
            finance_data=enable_finance_data,
            web_search=enable_web_search,
            visualization=enable_visualization,
        )

    def _conversation_history_block(self, conversation_history: List[Dict[str, Any]]) -> str:
        if not conversation_history:
            return ""
        lines: List[str] = []
        for index, item in enumerate(conversation_history[-8:], start=1):
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "unknown")
            content = str(item.get("content") or "").strip()
            summary = str(item.get("summary") or "").strip()
            referenced_artifact_ids = [
                str(artifact_id)
                for artifact_id in (item.get("referenced_artifact_ids") or [])
                if artifact_id
            ]
            evidence_refs = item.get("evidence_references") or []
            cite_keys = [
                str(ref.get("cite_key"))
                for ref in evidence_refs[:8]
                if isinstance(ref, dict) and ref.get("cite_key")
            ]
            ref_summary = ", ".join(
                f"{ref.get('cite_key') or ref.get('artifact_id')}=>[{ref.get('reference_index')}] {ref.get('title')}"
                for ref in evidence_refs[:4]
                if isinstance(ref, dict) and ref.get("title") and (ref.get("cite_key") or ref.get("artifact_id"))
            )
            if not content and not summary:
                continue
            memory_line = summary or content
            if cite_keys:
                memory_line = f"{memory_line}\n已使用证据键: {', '.join(cite_keys)}"
            elif referenced_artifact_ids:
                memory_line = f"{memory_line}\n已使用证据ID: {', '.join(referenced_artifact_ids[:8])}"
            if ref_summary:
                memory_line = f"{memory_line}\n证据映射: {ref_summary}"
            lines.append(f"{index}. {role}: {memory_line}")
        if not lines:
            return ""
        return (
            "Conversation history:\n"
            + "\n\n".join(lines)
            + "\n\n"
            + "Reuse prior artifacts whenever they already answer the current question. "
            + "Only call a subagent when the current question needs missing evidence, a broader time range, or a different capability.\n\n"
        )

    def _execution_message(self, query: str, execution_plan: Dict[str, Any], conversation_history: Optional[List[Dict[str, Any]]] = None) -> str:
        execution_plan_json = json.dumps(execution_plan, ensure_ascii=False)
        return (
            self._conversation_history_block(conversation_history or []) +
            "User query:\n"
            f"{query}\n\n"
            "Validated execution plan:\n"
            f"{execution_plan_json}\n\n"
            "Follow this plan unless a step is impossible, and record any deviation in tool_trace."
        )

    def _finance_source_url(self, objective_data: Dict[str, Any]) -> Optional[str]:
        symbol = objective_data.get("symbol")
        if not symbol:
            return None
        return f"https://finance.yahoo.com/quote/{symbol}"

    def _match_plan_step(self, execution_plan: Dict[str, Any], node_name: str) -> Optional[Dict[str, Any]]:
        for step in execution_plan.get("steps", []):
            executor_name = step.get("executor_name")
            if executor_name == node_name:
                return step
        for step in execution_plan.get("steps", []):
            executor_name = step.get("executor_name", "")
            if executor_name and executor_name in node_name:
                return step
        return None

    def _match_plan_step_from_update(self, execution_plan: Dict[str, Any], update_meta: Any, node_name: str) -> Optional[Dict[str, Any]]:
        namespace_parts = self._extract_namespace_parts(update_meta, node_name)
        meta_text = " ".join(namespace_parts) if namespace_parts else str(update_meta)
        for step in execution_plan.get("steps", []):
            executor_name = step.get("executor_name", "")
            if executor_name and executor_name in namespace_parts:
                return step
        for step in execution_plan.get("steps", []):
            executor_name = step.get("executor_name", "")
            if executor_name and executor_name in meta_text:
                return step
        return self._match_plan_step(execution_plan, node_name)

    def _normalize_namespace_token(self, value: Any) -> Optional[str]:
        token = str(value or "").strip()
        if not token:
            return None
        return token or None

    def _extract_namespace_parts(self, update_meta: Any, node_name: Optional[str] = None) -> List[str]:
        parts: List[str] = []
        if isinstance(update_meta, (list, tuple)):
            for item in update_meta:
                normalized = self._normalize_namespace_token(item)
                if normalized:
                    parts.append(normalized)
        else:
            normalized = self._normalize_namespace_token(update_meta)
            if normalized:
                parts.append(normalized)
        if node_name:
            normalized = self._normalize_namespace_token(node_name)
            if normalized:
                parts.append(normalized)
        deduped: List[str] = []
        for part in parts:
            if not deduped or deduped[-1] != part:
                deduped.append(part)
        return deduped

    def _derive_subgraph_key(self, update_meta: Any, node_name: str, executor_name: str) -> str:
        namespace_parts = self._extract_namespace_parts(update_meta, node_name)
        relevant_parts: List[str] = []
        seen_executor = False
        for part in namespace_parts:
            if part == executor_name:
                seen_executor = True
                continue
            if part in self._GENERIC_GRAPH_NODES:
                continue
            if seen_executor:
                relevant_parts.append(part)
        if not relevant_parts:
            return "main"
        return "/".join(relevant_parts[:4])

    def _namespace_map_key(self, update_meta: Any, node_name: str) -> str:
        namespace_parts = self._extract_namespace_parts(update_meta, node_name)
        if namespace_parts:
            return " | ".join(namespace_parts)
        return f"{update_meta!s} | {node_name}"

    def _merge_todo_snapshots(self, existing: Any, incoming: Any) -> List[Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        for item in list(existing or []) + list(incoming or []):
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            merged[content] = {
                "content": content,
                "status": str(item.get("status") or merged.get(content, {}).get("status") or "pending"),
            }
        return list(merged.values())[:8]

    def _parse_todos_payload(self, payload: Any) -> List[Dict[str, Any]]:
        if not isinstance(payload, list):
            return []
        todos = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()
            status = str(item.get("status") or "pending").strip() or "pending"
            if not content:
                continue
            todos.append({"content": content, "status": status})
        return todos[:8]

    def _extract_updated_todos_from_text(self, text: str) -> List[Dict[str, Any]]:
        if not text or "Updated todo list to" not in text:
            return []
        _, _, tail = text.partition("Updated todo list to")
        candidate = tail.strip()
        if not candidate:
            return []
        try:
            parsed = ast.literal_eval(candidate)
        except Exception:
            return []
        return self._parse_todos_payload(parsed)

    def _build_activity_from_tool_call(self, call: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        args = call.get("args", {}) or {}
        todos = self._parse_todos_payload(args.get("todos"))
        if todos:
            return {
                "kind": "task_list",
                "label": "更新任务清单",
                "status": "running",
                "todos": todos,
            }
        return {
            "kind": "progress",
            "label": "执行中间步骤",
            "status": "running",
            "detail": None,
        }

    def _parse_tool_result_content(self, content: str) -> Dict[str, Any]:
        if not content:
            return {}
        parsed = extract_json_object(content)
        if isinstance(parsed, dict):
            return parsed
        try:
            literal = ast.literal_eval(content)
            if isinstance(literal, dict):
                return literal
        except Exception:
            pass
        return {"raw_text": content.strip()}

    def _extract_lenient_payload(self, content: str) -> Dict[str, Any]:
        parsed = extract_json_object(content)
        if isinstance(parsed, dict):
            return parsed

        candidate = str(content or "").strip()
        if not candidate:
            return {}

        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
            candidate = re.sub(r"\s*```$", "", candidate)

        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]

        # Gemini/other models sometimes emit unary plus for numeric literals, which is valid-looking
        # to humans but invalid JSON.
        candidate = SIGNED_NUMBER_RE.sub(r"\1\2", candidate)

        try:
            repaired = json.loads(candidate)
            if isinstance(repaired, dict):
                _log("[step_parse] recovered payload via lenient JSON repair")
                return repaired
        except Exception:
            pass

        return {}

    def _parse_step_output(self, executor_name: str, content: str) -> Dict[str, Any]:
        if not content:
            return {
                "summary": None,
                "whitebox_trace": [],
                "trace": [],
                "objective_data": None,
                "evidence": [],
                "artifacts": [],
                "visualization": None,
                "raw_content": "",
            }

        payload = self._extract_lenient_payload(content)
        parse_mode = "raw"

        if executor_name == "visualize-agent":
            normalized = parse_visualization_payload(payload or content).model_dump()
            parse_mode = "visualization"
        elif executor_name in {"finance-data-subagent", "rag-search-subagent", "web-search-subagent"}:
            normalized = parse_subagent_payload(payload or content).model_dump()
            parse_mode = "subagent"
        else:
            normalized = payload or {}

        artifacts = normalized.get("artifacts", []) if isinstance(normalized.get("artifacts"), list) else []
        whitebox_trace = normalized.get("trace", []) if isinstance(normalized.get("trace"), list) else []
        if not whitebox_trace and isinstance(normalized.get("whitebox_trace"), list):
            whitebox_trace = normalized.get("whitebox_trace", [])
        summary = (
            normalized.get("summary")
            or normalized.get("analysis_notes")
            or normalized.get("description")
            or normalized.get("reason")
            or content.strip()
        )
        visualization = None
        if executor_name == "visualize-agent":
            visualization = self._visualization_from_artifacts(artifacts) or (
                normalized.get("visualization") if isinstance(normalized.get("visualization"), dict) else None
            )
        _log_header("STEP PARSE RESULT")
        _log(
            _json_preview(
                {
                    "executor_name": executor_name,
                    "parse_mode": parse_mode,
                    "objective_data_present": isinstance(normalized.get("objective_data"), dict) and bool(normalized.get("objective_data")),
                    "artifact_count": len(artifacts),
                    "evidence_count": len(normalized.get("evidence", []) or []),
                    "trace_count": len(whitebox_trace),
                    "summary_preview": str(summary)[:240],
                    "normalized_payload": normalized,
                }
            )
        )
        return {
            "summary": summary,
            "whitebox_trace": whitebox_trace,
            "trace": whitebox_trace,
            "objective_data": normalized.get("objective_data") if isinstance(normalized.get("objective_data"), dict) else None,
            "evidence": normalized.get("evidence", []) if isinstance(normalized.get("evidence"), list) else [],
            "artifacts": artifacts,
            "visualization": visualization,
            "raw_content": content,
        }

    def _extract_todo_items(self, content: str) -> List[str]:
        if not content:
            return []
        return [match.group(1).strip() for match in TODO_LINE_RE.finditer(content) if match.group(1).strip()]

    def _signature_from_evidence_card(self, card_like: Any) -> str:
        if isinstance(card_like, EvidenceCard):
            locator = card_like.locator
            title = card_like.title
            snippet = card_like.snippet
        else:
            locator_data = card_like.get("locator") or {}
            title = card_like.get("title") or ""
            snippet = card_like.get("snippet") or ""
            locator = locator_data
        if isinstance(locator, EvidenceLocator):
            url = locator.url or ""
            file_name = locator.file_name or ""
            page_number = locator.page_number or ""
        else:
            url = locator.get("url") or ""
            file_name = locator.get("file_name") or ""
            page_number = locator.get("page_number") or ""
        return "||".join([str(title), str(snippet), str(url), str(file_name), str(page_number)])

    def _infer_evidence_type(self, source_name: str, executor_name: Optional[str] = None) -> str:
        lowered = (source_name or "").lower()
        if "web" in lowered:
            return "web_search"
        if "finance" in lowered or executor_name == "finance-data-subagent":
            return "finance_data"
        return "local_rag"

    def _artifact_signature(self, artifact_like: Any) -> str:
        if isinstance(artifact_like, RuntimeArtifact):
            content = artifact_like.content
            source = artifact_like.source
            title = artifact_like.title
        else:
            content = artifact_like.get("content") or {}
            source = artifact_like.get("source") or {}
            title = artifact_like.get("title") or ""
        snippet = content.get("snippet") or content.get("html_content") or ""
        return "||".join(
            [
                str(title),
                str(snippet),
                str(source.get("url") or ""),
                str(source.get("file_name") or ""),
                str(source.get("page_number") or ""),
            ]
        )

    def _default_cite_key(self, step_id: str, title: str, index: int) -> str:
        return f"{step_id}_{_slugify_cite_key(title)}_{index}"

    def _artifact_to_runtime(self, artifact: Dict[str, Any], step_id: str, executor_name: str, index: int) -> RuntimeArtifact:
        artifact_type = str(artifact.get("artifact_type") or "other")
        subtype = artifact.get("subtype")
        title = str(artifact.get("title") or "Untitled artifact")
        raw_content = artifact.get("content") if isinstance(artifact.get("content"), dict) else {}
        content = (
            self._normalize_finance_artifact_content(raw_content)
            if artifact_type == "metric" or subtype == "finance_data"
            else raw_content
        )
        return RuntimeArtifact(
            artifact_id=str(artifact.get("artifact_id") or f"{step_id}-artifact-{index}"),
            cite_key=str(artifact.get("cite_key") or self._default_cite_key(step_id, title, index)),
            artifact_type=artifact_type,
            subtype=subtype,
            title=title,
            summary=artifact.get("summary"),
            content=content,
            source=artifact.get("source") if isinstance(artifact.get("source"), dict) else {},
            metadata=artifact.get("metadata") if isinstance(artifact.get("metadata"), dict) else {},
            produced_by=executor_name,
            step_id=step_id,
        )

    def _normalize_finance_artifact_content(self, content: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(content or {})
        raw_series = normalized.get("series")
        if not isinstance(raw_series, list):
            raw_series = (
                normalized.get("daily_details")
                if isinstance(normalized.get("daily_details"), list)
                else normalized.get("daily_bars")
                if isinstance(normalized.get("daily_bars"), list)
                else normalized.get("historical_prices")
                if isinstance(normalized.get("historical_prices"), list)
                else []
            )

        series = []
        for item in raw_series:
            if not isinstance(item, dict):
                continue
            date_value = item.get("date")
            close_value = item.get("close")
            if not date_value or close_value is None:
                continue
            series.append(
                {
                    "date": date_value,
                    "close": close_value,
                    "open": item.get("open"),
                    "high": item.get("high"),
                    "low": item.get("low"),
                    "volume": item.get("volume"),
                    "change_amount": item.get("change_amount"),
                    "change_percent": item.get("change_percent"),
                }
            )

        normalized["series"] = series
        normalized.pop("daily_details", None)
        normalized.pop("daily_bars", None)
        normalized.pop("historical_prices", None)
        return normalized

    def _artifact_from_objective_data(self, objective_data: Dict[str, Any], step_id: str, executor_name: str) -> RuntimeArtifact:
        series = []
        raw_series = objective_data.get("daily_bars") or objective_data.get("historical_prices") or []
        if isinstance(raw_series, list):
            for item in raw_series:
                if not isinstance(item, dict):
                    continue
                date_value = item.get("date")
                close_value = item.get("close")
                if not date_value or close_value is None:
                    continue
                series.append(
                    {
                        "date": date_value,
                        "close": close_value,
                        "open": item.get("open"),
                        "high": item.get("high"),
                        "low": item.get("low"),
                        "volume": item.get("volume"),
                        "change_amount": item.get("change_amount"),
                        "change_percent": item.get("change_percent"),
                    }
                )
        return RuntimeArtifact(
            artifact_id=f"{step_id}-objective",
            cite_key=f"{step_id}_{_slugify_cite_key(objective_data.get('symbol') or executor_name)}_objective",
            artifact_type="metric",
            subtype="finance_data",
            title=f"{objective_data.get('symbol') or executor_name} data",
            summary="结构化金融数据",
            content=self._normalize_finance_artifact_content({
                "snippet": json.dumps(objective_data, ensure_ascii=False),
                "series": series,
                **objective_data,
            }),
            source={
                "label": "Yahoo Finance via yfinance",
                "url": self._finance_source_url(objective_data),
            },
            metadata={"step_id": step_id, **objective_data},
            produced_by=executor_name,
            step_id=step_id,
        )

    def _artifacts_from_finance_tool_result(self, tool_name: str, result: Dict[str, Any], step_id: str, executor_name: str, index: int) -> List[RuntimeArtifact]:
        symbol = result.get("symbol")
        source = {
            "label": "Yahoo Finance",
            "url": f"https://finance.yahoo.com/quote/{symbol}" if symbol else None,
            "published_at": result.get("as_of"),
        }
        content = dict(result)
        raw_series = result.get("daily_bars") or result.get("historical_prices") or []
        if isinstance(raw_series, list):
            content["series"] = [
                {
                    "date": item.get("date"),
                    "close": item.get("close"),
                    "open": item.get("open"),
                    "high": item.get("high"),
                    "low": item.get("low"),
                    "volume": item.get("volume"),
                    "change_amount": item.get("change_amount"),
                    "change_percent": item.get("change_percent"),
                }
                for item in raw_series
                if isinstance(item, dict) and item.get("date") and item.get("close") is not None
            ]
        title_map = {
            "Finance_Get_Quote": f"{symbol or executor_name} 今日行情",
            "Finance_Get_Period_Change": f"{symbol or executor_name} 周期涨跌",
            "Finance_Get_Daily_Price": f"{symbol or executor_name} 指定日期价格",
            "Finance_Get_Daily_Bars": f"{symbol or executor_name} 区间走势",
            "Finance_API_Tool": f"{symbol or executor_name} 市场数据",
        }
        summary = None
        if result.get("percent_change") is not None:
            summary = f"涨跌幅 {result.get('percent_change')}%"
        elif result.get("price") is not None:
            summary = f"现价 {result.get('price')}"
        artifact = RuntimeArtifact(
            artifact_id=f"{step_id}-tool-{index}",
            cite_key=self._default_cite_key(step_id, title_map.get(tool_name, f"{symbol or executor_name} finance data"), index),
            artifact_type="metric",
            subtype="finance_data",
            title=title_map.get(tool_name, f"{symbol or executor_name} finance data"),
            summary=summary,
            content=self._normalize_finance_artifact_content(content),
            source=source,
            metadata={"tool_name": tool_name, "step_id": step_id},
            produced_by=executor_name,
            step_id=step_id,
        )
        artifacts = [artifact]
        period_changes = result.get("period_changes")
        if isinstance(period_changes, list):
            for offset, change in enumerate(period_changes, start=1):
                if not isinstance(change, dict):
                    continue
                artifacts.append(
                    RuntimeArtifact(
                        artifact_id=f"{step_id}-tool-{index}-period-{offset}",
                        cite_key=f"{step_id}_{_slugify_cite_key(symbol or executor_name)}_period_{offset}",
                        artifact_type="metric",
                        subtype="finance_data",
                        title=f"{symbol or executor_name} {change.get('window_days') or 'period'}日变化",
                        summary=f"涨跌幅 {change.get('percent_change')}%" if change.get("percent_change") is not None else None,
                        content=dict(change),
                        source=source,
                        metadata={"tool_name": tool_name, "step_id": step_id},
                        produced_by=executor_name,
                        step_id=step_id,
                    )
                )
        return artifacts

    def _compact_finance_tool_artifacts(self, artifacts: List[RuntimeArtifact]) -> List[RuntimeArtifact]:
        if not artifacts:
            return []

        def score(item: RuntimeArtifact) -> tuple[int, int]:
            content = item.content or {}
            series = content.get("series") if isinstance(content.get("series"), list) else []
            tool_name = str((item.metadata or {}).get("tool_name") or "")
            rank = 0
            if tool_name == "Finance_Get_Daily_Bars":
                rank += 300
            elif tool_name == "Finance_Get_Period_Change":
                rank += 220
            elif tool_name == "Finance_Get_Quote":
                rank += 120
            elif tool_name == "Finance_Get_Daily_Price":
                rank += 80
            rank += min(len(series), 120)
            if content.get("period") or content.get("start_date"):
                rank += 25
            if content.get("price") is not None or content.get("end_close") is not None:
                rank += 10
            return rank, len(series)

        unique: List[RuntimeArtifact] = []
        seen_signatures: set[str] = set()
        for artifact in artifacts:
            signature = self._artifact_signature(artifact)
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            unique.append(artifact)

        primary = max(unique, key=score)
        return [primary]

    def _artifacts_from_source_list(
        self,
        source_type: str,
        tool_name: str,
        result: Dict[str, Any],
        step_id: str,
        executor_name: str,
        index_seed: int,
    ) -> List[RuntimeArtifact]:
        artifacts: List[RuntimeArtifact] = []
        sources = result.get("sources")
        if not isinstance(sources, list):
            return artifacts
        for offset, item in enumerate(sources, start=1):
            if not isinstance(item, dict):
                continue
            if source_type == "web_search":
                normalized = self._normalize_web_source(item)
                source = {
                    "label": normalized["source"],
                    "url": normalized["url"],
                    "published_at": normalized["published_at"],
                }
            else:
                normalized = self._normalize_rag_source(item)
                source = {
                    "label": normalized["source"],
                    "file_path": normalized["file_path"],
                    "file_name": normalized["file_name"],
                    "page_number": normalized["page_number"],
                    "chunk_type": normalized["chunk_type"],
                    "published_at": normalized["published_at"],
                }
            artifacts.append(
                RuntimeArtifact(
                    artifact_id=f"{step_id}-tool-{index_seed}-source-{offset}",
                    cite_key=f"{step_id}_{source_type}_{offset}",
                    artifact_type="evidence",
                    subtype=source_type,
                    title=normalized["title"],
                    summary=normalized["relevance"],
                    content={
                        "snippet": normalized["snippet"],
                        "highlight_text": normalized["highlight_text"],
                    },
                    source=source,
                    metadata={"tool_name": tool_name, "step_id": step_id, **normalized["metadata"]},
                    produced_by=executor_name,
                    step_id=step_id,
                )
            )
        return artifacts

    def _artifact_from_legacy_evidence(self, item: Dict[str, Any], step_id: str, executor_name: str, index: int) -> RuntimeArtifact:
        source_name = str(item.get("source") or item.get("source_label") or "")
        evidence_type = self._infer_evidence_type(source_name, executor_name=executor_name)
        if evidence_type == "web_search":
            normalized = self._normalize_web_source(item)
            source = {
                "label": normalized["source"],
                "url": normalized["url"],
                "published_at": normalized["published_at"],
            }
        elif evidence_type == "finance_data":
            normalized = self._normalize_web_source(item)
            source = {
                "label": normalized["source"],
                "url": normalized["url"],
                "published_at": normalized["published_at"],
            }
        else:
            normalized = self._normalize_rag_source(item)
            source = {
                "label": normalized["source"],
                "file_path": normalized["file_path"],
                "file_name": normalized["file_name"],
                "page_number": normalized["page_number"],
                "chunk_type": normalized["chunk_type"],
                "published_at": normalized["published_at"],
            }
        return RuntimeArtifact(
            artifact_id=f"{step_id}-legacy-evidence-{index}",
            cite_key=self._default_cite_key(step_id, normalized["title"], index),
            artifact_type="evidence",
            subtype=evidence_type,
            title=normalized["title"],
            summary=normalized["relevance"],
            content={
                "snippet": normalized["snippet"],
                "highlight_text": normalized["highlight_text"],
            },
            source=source,
            metadata={"step_id": step_id, **normalized["metadata"]},
            produced_by=executor_name,
            step_id=step_id,
        )

    def _normalize_step_artifacts(self, executor_name: str, step_output: Dict[str, Any], step_id: str) -> List[RuntimeArtifact]:
        artifacts: List[RuntimeArtifact] = []
        explicit_artifacts = [
            self._artifact_to_runtime(item, step_id, executor_name, index)
            for index, item in enumerate(step_output.get("artifacts", []) or [], start=1)
            if isinstance(item, dict)
        ]
        if explicit_artifacts:
            return explicit_artifacts

        tool_results = step_output.get("tool_results", []) or []
        if executor_name == "finance-data-subagent":
            tool_artifacts: List[RuntimeArtifact] = []
            for index, item in enumerate(tool_results, start=1):
                if not isinstance(item, dict):
                    continue
                result = item.get("result")
                if isinstance(result, dict):
                    tool_artifacts.extend(
                        self._artifacts_from_finance_tool_result(
                            item.get("tool_name") or "unknown_tool",
                            result,
                            step_id,
                            executor_name,
                            index,
                        )
                    )
            artifacts.extend(self._compact_finance_tool_artifacts(tool_artifacts))
        elif executor_name == "web-search-subagent":
            for index, item in enumerate(tool_results, start=1):
                if not isinstance(item, dict):
                    continue
                result = item.get("result")
                if isinstance(result, dict):
                    artifacts.extend(
                        self._artifacts_from_source_list(
                            "web_search",
                            item.get("tool_name") or "unknown_tool",
                            result,
                            step_id,
                            executor_name,
                            index,
                        )
                    )
        elif executor_name == "rag-search-subagent":
            for index, item in enumerate(tool_results, start=1):
                if not isinstance(item, dict):
                    continue
                result = item.get("result")
                if isinstance(result, dict):
                    artifacts.extend(
                        self._artifacts_from_source_list(
                            "local_rag",
                            item.get("tool_name") or "unknown_tool",
                            result,
                            step_id,
                            executor_name,
                            index,
                        )
                    )

        if not artifacts:
            objective_data = step_output.get("objective_data")
            if isinstance(objective_data, dict) and objective_data:
                artifacts.append(self._artifact_from_objective_data(objective_data, step_id, executor_name))
            for index, item in enumerate(step_output.get("evidence", []) or [], start=1):
                if isinstance(item, dict):
                    artifacts.append(self._artifact_from_legacy_evidence(item, step_id, executor_name, index))
            visualization = step_output.get("visualization")
            if isinstance(visualization, dict) and visualization.get("html_content"):
                artifacts.append(
                    RuntimeArtifact(
                        artifact_id=f"{step_id}-chart",
                        cite_key=f"{step_id}_chart",
                        artifact_type="chart",
                        subtype="visualization",
                        title=str(visualization.get("title") or "Visualization"),
                        summary=visualization.get("description"),
                        content={
                            "html_content": visualization.get("html_content"),
                            "chart_type": visualization.get("chart_type"),
                            "data_dependencies": visualization.get("data_dependencies") or [],
                        },
                        source={},
                        metadata={"step_id": step_id},
                        produced_by=executor_name,
                        step_id=step_id,
                    )
                )
        deduped: List[RuntimeArtifact] = []
        seen: set[str] = set()
        for artifact in artifacts:
            signature = self._artifact_signature(artifact)
            if signature in seen:
                continue
            seen.add(signature)
            deduped.append(artifact)
        return deduped

    def _visualization_from_artifacts(self, artifacts: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        for artifact in artifacts:
            if not isinstance(artifact, dict):
                continue
            if artifact.get("artifact_type") != "chart":
                continue
            content = artifact.get("content") if isinstance(artifact.get("content"), dict) else {}
            return {
                "chart_type": content.get("chart_type") or "none",
                "title": artifact.get("title") or "Visualization",
                "html_content": content.get("html_content") or "",
                "description": artifact.get("summary"),
                "data_dependencies": content.get("data_dependencies") or [],
                "whitebox_trace": [],
            }
        return None

    def _runtime_artifact_to_evidence_card(self, artifact: RuntimeArtifact | Dict[str, Any], fallback_index: int = 1) -> Optional[EvidenceCard]:
        art = artifact if isinstance(artifact, RuntimeArtifact) else RuntimeArtifact(**artifact)
        if art.artifact_type == "chart":
            return None
        content = art.content or {}
        source = art.source or {}
        subtype = art.subtype or "other"
        evidence_type = subtype
        if subtype in {"finance_api", "finance_data"} or art.artifact_type == "metric":
            evidence_type = "finance_data"
        elif subtype == "web_search":
            evidence_type = "web_search"
        elif subtype == "local_rag":
            evidence_type = "local_rag"
        elif subtype == "image_analysis":
            evidence_type = "image_analysis"
        elif subtype == "subagent":
            evidence_type = "subagent"
        else:
            evidence_type = "local_rag" if source.get("file_path") else "web_search" if source.get("url") else "subagent"
        locator = (
            EvidenceLocator(
                locator_type="finance_site",
                label=source.get("label"),
                url=source.get("url"),
            )
            if evidence_type == "finance_data"
            else EvidenceLocator(
                locator_type="web_page",
                label=source.get("label"),
                url=source.get("url"),
            )
            if evidence_type == "web_search"
            else EvidenceLocator(
                locator_type="local_file",
                label=source.get("file_name") or art.title,
                file_path=source.get("file_path"),
                file_name=source.get("file_name"),
                page_number=source.get("page_number"),
                chunk_type=source.get("chunk_type"),
            )
        )
        return EvidenceCard(
            id=art.artifact_id or f"ev-{fallback_index}",
            cite_key=art.cite_key,
            reference_index=art.reference_index,
            evidence_type=evidence_type,
            title=art.title,
            summary=art.summary,
            snippet=str(content.get("snippet") or content.get("html_content") or ""),
            source_label=source.get("label"),
            published_at=source.get("published_at"),
            relevance=art.summary,
            highlight_text=content.get("highlight_text") or content.get("snippet"),
            locator=locator,
            metadata={**art.metadata, **content},
        )

    def _build_step_evidence_cards(self, executor_name: str, step_output: Dict[str, Any], step_id: str) -> List[Dict[str, Any]]:
        cards: List[Dict[str, Any]] = []
        artifacts = self._normalize_step_artifacts(executor_name, step_output, step_id)
        for index, artifact in enumerate(artifacts, start=1):
            card = self._runtime_artifact_to_evidence_card(artifact, fallback_index=index)
            if card is not None:
                cards.append(dump_model(card))
        _log(
            f"[evidence_cards] step_id={step_id} executor={executor_name} "
            f"artifacts={len(artifacts)} cards={len(cards)}"
        )
        return cards

    def _max_reference_index_from_history(self, conversation_history: Optional[List[Dict[str, Any]]]) -> int:
        max_index = 0
        for entry in conversation_history or []:
            references = entry.get("evidence_references", []) if isinstance(entry, dict) else []
            for ref in references:
                if not isinstance(ref, dict):
                    continue
                ref_index = ref.get("reference_index")
                if isinstance(ref_index, int) and ref_index > max_index:
                    max_index = ref_index
        return max_index

    def _assign_reference_indices(self, evidence_cards: List[EvidenceCard], start_index: int = 0) -> Dict[str, int]:
        signature_map: Dict[str, int] = {}
        for index, card in enumerate(evidence_cards, start=start_index + 1):
            card.reference_index = index
            signature_map[self._signature_from_evidence_card(card)] = index
        return signature_map

    def _history_artifact_reference_map(self, conversation_history: Optional[List[Dict[str, Any]]]) -> Dict[str, int]:
        artifact_to_reference: Dict[str, int] = {}
        for entry in conversation_history or []:
            if not isinstance(entry, dict):
                continue
            for ref in entry.get("evidence_references", []) or []:
                if not isinstance(ref, dict):
                    continue
                artifact_id = ref.get("artifact_id")
                reference_index = ref.get("reference_index")
                if artifact_id and isinstance(reference_index, int):
                    artifact_to_reference[str(artifact_id)] = reference_index
        return artifact_to_reference

    def _history_cite_key_reference_map(self, conversation_history: Optional[List[Dict[str, Any]]]) -> Dict[str, int]:
        cite_key_to_reference: Dict[str, int] = {}
        for entry in conversation_history or []:
            if not isinstance(entry, dict):
                continue
            for ref in entry.get("evidence_references", []) or []:
                if not isinstance(ref, dict):
                    continue
                cite_key = ref.get("cite_key")
                reference_index = ref.get("reference_index")
                if cite_key and isinstance(reference_index, int):
                    cite_key_to_reference[str(cite_key)] = reference_index
        return cite_key_to_reference

    def preview_plan(
        self,
        query: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
        enable_local_rag: bool = True,
        enable_finance_data: bool = True,
        enable_web_search: bool = False,
        enable_visualization: bool = False,
    ) -> Dict[str, Any]:
        flags = self._build_feature_flags(
            enable_local_rag=enable_local_rag,
            enable_finance_data=enable_finance_data,
            enable_web_search=enable_web_search,
            enable_visualization=enable_visualization,
        )
        plan = plan_query(
            query=query,
            image_base64=image_base64,
            image_url=image_url,
            feature_flags=flags,
        )
        return plan.model_dump()

    def execute(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
        enable_local_rag: bool = True,
        enable_finance_data: bool = True,
        enable_web_search: bool = False,
        enable_visualization: bool = False,
        progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        _log_header("INPUT")
        _log(query)
        _log_header("FEATURE FLAGS")
        _log(
            json.dumps(
                {
                    "enable_local_rag": enable_local_rag,
                    "enable_finance_data": enable_finance_data,
                    "enable_web_search": enable_web_search,
                    "enable_visualization": enable_visualization,
                },
                ensure_ascii=False,
            )
        )
        execution_plan = self.preview_plan(
            query=query,
            image_base64=image_base64,
            image_url=image_url,
            enable_local_rag=enable_local_rag,
            enable_finance_data=enable_finance_data,
            enable_web_search=enable_web_search,
            enable_visualization=enable_visualization,
        )
        _log_header("EXECUTION PLAN")
        _log(json.dumps(execution_plan, ensure_ascii=False, indent=2))
        if progress_callback:
            progress_callback("plan_ready", {"execution_plan": execution_plan})

        execution_message = self._execution_message(query, execution_plan, conversation_history=conversation_history)
        allowed_subagents = [
            step["executor_name"]
            for step in execution_plan.get("steps", [])
            if step.get("executor_type") in {"subagent", "visualization"} and step.get("executor_name") != "orchestrator"
        ]
        _log_header("ALLOWED SUBAGENTS")
        _log(json.dumps(allowed_subagents, ensure_ascii=False))
        agent = create_finance_agent(allowed_subagents=allowed_subagents)
        final_text: Optional[str] = None
        stream_events: List[Dict[str, Any]] = []
        step_status: Dict[str, Dict[str, Any]] = {}
        step_outputs: Dict[str, Dict[str, Any]] = {}
        started_steps: set[str] = set()
        pending_tool_calls: Dict[str, List[Dict[str, Any]]] = {}
        namespace_step_bindings: Dict[str, str] = {}
        awaiting_namespace_step_ids: List[str] = []
        raw_runtime_events: List[Dict[str, Any]] = []
        step_sequence = 0

        for step in execution_plan.get("steps", []):
            step_status[step["id"]] = {
                "status": "pending",
                "summary": None,
            }
            step_outputs[step["id"]] = {
                "summary": None,
                "whitebox_trace": [],
                "trace": [],
                "objective_data": None,
                "evidence": [],
                "artifacts": [],
                "tool_results": [],
                "visualization": None,
                "activities": [],
                "subagent_messages": [],
                "chunks": [],
                "subagent_session": {
                    "session_id": f"session-{step['id']}",
                    "step_id": step["id"],
                    "executor_name": step["executor_name"],
                    "status": "pending",
                    "message_ids": [],
                    "artifact_ids": [],
                },
                "raw_content": "",
                "_subgraph_order": {},
            }
            pending_tool_calls[step["id"]] = []

        def emit_step_started(step: Dict[str, Any]) -> None:
            if step["id"] in started_steps:
                return
            started_steps.add(step["id"])
            step_status[step["id"]] = {
                "status": "running",
                "summary": step.get("goal"),
            }
            session = step_outputs.get(step["id"], {}).get("subagent_session", {})
            _log(
                f"[step_started] step_id={step['id']} executor={step['executor_name']} "
                f"session_id={session.get('session_id') or 'n/a'}"
            )
            if progress_callback:
                progress_callback(
                    "step_started",
                    {
                        "step_id": step["id"],
                        "executor_name": step["executor_name"],
                        "executor_type": step["executor_type"],
                        "goal": step["goal"],
                        "action_input": step.get("action_input"),
                        "parallel_group": step.get("parallel_group"),
                        "session_id": session.get("session_id"),
                    },
                )

        def find_step_by_executor(executor_name: Optional[str]) -> Optional[Dict[str, Any]]:
            if not executor_name:
                return None
            for planned_step in execution_plan.get("steps", []):
                if planned_step.get("executor_name") == executor_name:
                    return planned_step
            return None

        def find_step_by_id(step_id: Optional[str]) -> Optional[Dict[str, Any]]:
            if not step_id:
                return None
            for planned_step in execution_plan.get("steps", []):
                if planned_step.get("id") == step_id:
                    return planned_step
            return None

        def bind_namespace_to_step(namespace_token: Optional[str], step: Optional[Dict[str, Any]], source: str) -> None:
            if not namespace_token or not step:
                return
            namespace_step_bindings[namespace_token] = step["id"]
            _log_header("STEP BINDING")
            _log(
                _json_preview(
                    {
                        "source": source,
                        "namespace_token": namespace_token,
                        "step_id": step["id"],
                        "executor_name": step["executor_name"],
                    }
                )
            )

        def resolve_step_from_bindings(update_meta: Any) -> Optional[Dict[str, Any]]:
            namespace_parts = self._extract_namespace_parts(update_meta)
            for part in namespace_parts:
                step_id = namespace_step_bindings.get(part)
                resolved = find_step_by_id(step_id)
                if resolved:
                    return resolved
            return None

        def maybe_bind_awaiting_step(update_meta: Any) -> Optional[Dict[str, Any]]:
            namespace_parts = self._extract_namespace_parts(update_meta)
            namespaced_parts = [part for part in namespace_parts if ":" in part and part not in namespace_step_bindings]
            if not namespaced_parts or not awaiting_namespace_step_ids:
                return None
            step_id = awaiting_namespace_step_ids.pop(0)
            step = find_step_by_id(step_id)
            if not step:
                return None
            bind_namespace_to_step(namespaced_parts[0], step, source="awaiting_namespace")
            return step

        def enqueue_awaiting_step(step_id: str) -> None:
            if step_id in awaiting_namespace_step_ids:
                return
            awaiting_namespace_step_ids.append(step_id)
            _log_header("AWAITING NAMESPACE")
            _log(
                _json_preview(
                    {
                        "step_id": step_id,
                        "queue": list(awaiting_namespace_step_ids),
                    }
                )
            )

        def build_chunk(
            *,
            step: Optional[Dict[str, Any]],
            node_name: str,
            update_meta: Any,
            model_name: Optional[str],
            content: str,
            tool_calls: List[Dict[str, Any]],
            tool_result: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            parsed_payload = self._extract_lenient_payload(content) if content else {}
            todos = self._extract_updated_todos_from_text(content) if content else []
            chunk_kind = "text"
            if tool_calls:
                chunk_kind = "tool_call"
            elif tool_result:
                chunk_kind = "tool_result"
            elif parsed_payload:
                chunk_kind = "json_payload"
            chunk = {
                "id": f"chunk_{len(raw_runtime_events) + 1}",
                "sequence": len(raw_runtime_events) + 1,
                "step_id": step["id"] if step else None,
                "executor_name": step["executor_name"] if step else None,
                "node_name": node_name,
                "namespace": self._extract_namespace_parts(update_meta, node_name),
                "model_name": model_name,
                "kind": chunk_kind,
                "content": content,
                "tool_calls": [
                    {
                        "id": call.get("id") or call.get("tool_call_id") or call.get("call_id"),
                        "name": call.get("name") or "unknown_tool",
                        "args": call.get("args", {}),
                    }
                    for call in (tool_calls or [])
                ],
                "parsed_payload": parsed_payload or None,
                "parsed_todos": todos,
                "tool_result": tool_result,
            }
            raw_runtime_events.append(chunk)
            if step:
                step_outputs[step["id"]].setdefault("chunks", []).append(chunk)
            return chunk

        def emit_unlocked_steps() -> None:
            for step in execution_plan.get("steps", []):
                if step["id"] in started_steps:
                    continue
                depends_on = step.get("depends_on", []) or []
                if any(step_status.get(dep, {}).get("status") != "success" for dep in depends_on):
                    continue
                emit_step_started(step)

        def emit_step_activity(step: Dict[str, Any], activity: Dict[str, Any]) -> None:
            activities = step_outputs[step["id"]].setdefault("activities", [])
            activity_id = activity.get("activity_id")
            if activity_id:
                existing_index = next(
                    (index for index, item in enumerate(activities) if item.get("activity_id") == activity_id),
                    -1,
                )
                if existing_index >= 0:
                    merged = {
                        **activities[existing_index],
                        **activity,
                    }
                    merged["todos"] = self._merge_todo_snapshots(
                        activities[existing_index].get("todos"),
                        activity.get("todos"),
                    )
                    activities[existing_index] = merged
                else:
                    activity = dict(activity)
                    activity["todos"] = self._merge_todo_snapshots([], activity.get("todos"))
                    activities.append(activity)
            else:
                activities.append(activity)
            if progress_callback:
                _log(
                    f"[step_progress] step_id={step['id']} executor={step['executor_name']} "
                    f"activity_id={activity.get('activity_id') or 'n/a'} kind={activity.get('kind') or 'unknown'} "
                    f"status={activity.get('status') or 'unknown'}"
                )
                progress_callback(
                    "step_progress",
                    {
                        "step_id": step["id"],
                        "executor_name": step["executor_name"],
                        "summary": activity.get("detail"),
                        "activity": activity,
                        "subagent_session": step_outputs[step["id"]].get("subagent_session"),
                    },
                )

        def subgraph_activity(step: Dict[str, Any], update_meta: Any, node_name: str) -> Dict[str, Any]:
            step_output = step_outputs[step["id"]]
            subgraph_order = step_output.setdefault("_subgraph_order", {})
            subgraph_key = self._derive_subgraph_key(update_meta, node_name, step["executor_name"])
            if subgraph_key not in subgraph_order:
                subgraph_order[subgraph_key] = len(subgraph_order) + 1
            label = "主执行流" if subgraph_key == "main" else f"子流程 {subgraph_order[subgraph_key]}"
            return {
                "activity_id": f"subgraph::{step['id']}::{subgraph_key}",
                "kind": "subgraph",
                "label": label,
                "status": "running",
                "detail": None,
                "todos": [],
            }

        def finalize_step_activities(step_id: str) -> None:
            activities = step_outputs[step_id].get("activities", [])
            finalized: List[Dict[str, Any]] = []
            for activity in activities:
                if activity.get("status") in {"running", "in_progress", "pending", "noted"}:
                    next_activity = dict(activity)
                    next_activity["status"] = "completed"
                    finalized.append(next_activity)
                else:
                    finalized.append(activity)
            step_outputs[step_id]["activities"] = finalized

        def append_subagent_message(
            step: Dict[str, Any],
            content: str,
            *,
            kind: str = "assistant",
            activity_id: Optional[str] = None,
            subgraph_label: Optional[str] = None,
        ) -> Optional[Dict[str, Any]]:
            cleaned = str(content or "").strip()
            if not cleaned:
                return None
            messages = step_outputs[step["id"]].setdefault("subagent_messages", [])
            session = step_outputs[step["id"]].setdefault("subagent_session", {})
            sequence = len(messages) + 1
            message_id = f"{session.get('session_id')}-msg-{sequence}"
            if messages and messages[-1].get("content") == cleaned and messages[-1].get("kind") == kind:
                return messages[-1]
            message_payload = {
                "id": message_id,
                "session_id": session.get("session_id"),
                "step_id": step["id"],
                "actor": step["executor_name"],
                "sequence": sequence,
                "kind": kind,
                "visibility": "internal",
                "content": cleaned,
                "activity_id": activity_id,
                "subgraph_label": subgraph_label,
            }
            messages.append(message_payload)
            session.setdefault("message_ids", []).append(message_id)
            _log(
                f"[subagent_message] step_id={step['id']} executor={step['executor_name']} "
                f"kind={kind} activity_id={activity_id or 'n/a'} content={cleaned[:120]}"
            )
            if progress_callback:
                progress_callback(
                    "step_progress",
                    {
                        "step_id": step["id"],
                        "executor_name": step["executor_name"],
                        "subagent_message": message_payload,
                        "subagent_session": session,
                    },
                )
            return message_payload

        emit_unlocked_steps()

        for update in agent.stream(
            {"messages": [{"role": "user", "content": execution_message}]},
            context={
                "query": query,
                "execution_plan_json": json.dumps(execution_plan, ensure_ascii=False),
                "enable_local_rag": enable_local_rag,
                "enable_finance_data": enable_finance_data,
                "enable_web_search": enable_web_search,
                "enable_visualization": enable_visualization,
            },
            subgraphs=True,
            stream_mode="updates",
        ):
            update_meta = update[0]
            payloads = update[1]
            for node_name, payload in payloads.items():
                if not isinstance(payload, dict) or "messages" not in payload:
                    continue
                messages = payload.get("messages", [])
                if not isinstance(messages, list):
                    messages = getattr(messages, "value", messages)
                if not isinstance(messages, list) or not messages:
                    continue

                message = messages[-1]
                content = _safe_content_text(message).strip()
                tool_calls = getattr(message, "tool_calls", []) or []
                model_name = getattr(message, "response_metadata", {}).get("model_name")
                event = {
                    "node_name": node_name,
                    "content": content,
                    "tool_calls": tool_calls,
                    "model_name": model_name,
                }
                stream_events.append(event)

                matched_step = (
                    resolve_step_from_bindings(update_meta)
                    or maybe_bind_awaiting_step(update_meta)
                    or self._match_plan_step_from_update(execution_plan, update_meta, node_name)
                )
                _log_header("RAW AGENT UPDATE")
                _log(
                    _json_preview(
                        {
                            "update_meta": update_meta,
                            "node_name": node_name,
                            "model_name": model_name,
                            "tool_call_count": len(tool_calls),
                            "content_preview": content[:400] if content else "",
                        }
                    )
                )
                _log_header("STEP MATCH")
                _log(
                    _json_preview(
                        {
                            "node_name": node_name,
                            "update_meta": update_meta,
                            "matched_step_id": matched_step["id"] if matched_step else None,
                            "matched_executor_name": matched_step["executor_name"] if matched_step else None,
                            "namespace_parts": self._extract_namespace_parts(update_meta, node_name),
                            "binding_hit": bool(resolve_step_from_bindings(update_meta)),
                        }
                    )
                )

                if tool_calls:
                    _log_header("TOOL CALLS")
                    if matched_step:
                        emit_step_started(matched_step)
                    for call in tool_calls:
                        tool_name = call.get("name") or "unknown_tool"
                        args = call.get("args", {})
                        call_id = call.get("id") or call.get("tool_call_id") or call.get("call_id")
                        log_tool(tool_name, _json_preview({"node_name": node_name, "call_id": call_id, "args": args}))
                        if tool_name == "task":
                            target_step = find_step_by_executor(args.get("subagent_type"))
                            if target_step:
                                enqueue_awaiting_step(target_step["id"])
                                if call_id:
                                    bind_namespace_to_step(f"tools:{call_id}", target_step, source="task_tool_call")
                                matched_step = target_step
                        chunk = build_chunk(
                            step=matched_step,
                            node_name=node_name,
                            update_meta=update_meta,
                            model_name=model_name,
                            content=content,
                            tool_calls=[call],
                        )
                        if matched_step:
                            pending_tool_calls[matched_step["id"]].append(
                                {
                                    "tool_name": tool_name,
                                    "tool_call_id": call_id,
                                    "args": args,
                                }
                            )
                            activity = subgraph_activity(matched_step, update_meta, node_name)
                            sanitized = self._build_activity_from_tool_call(call) or {}
                            merged_activity = {
                                **activity,
                                "status": "running",
                                "detail": sanitized.get("detail") or activity.get("detail"),
                            }
                            if sanitized.get("todos"):
                                merged_activity["todos"] = sanitized["todos"]
                            emit_step_activity(matched_step, merged_activity)
                            append_subagent_message(
                                matched_step,
                                sanitized.get("detail") or "已进入子流程执行。",
                                kind="status",
                                activity_id=merged_activity.get("activity_id"),
                                subgraph_label=merged_activity.get("label"),
                            )
                            if progress_callback:
                                progress_callback(
                                    "step_progress",
                                    {
                                        "step_id": matched_step["id"],
                                        "executor_name": matched_step["executor_name"],
                                        "summary": sanitized.get("detail") or "已进入子流程执行。",
                                        "chunk": chunk,
                                    },
                                )

                if content:
                    _log_header("MODEL CONTENT")
                    _log(
                        _json_preview(
                            {
                                "node_name": node_name,
                                "model_name": model_name,
                                "content_preview": content[:800],
                            }
                        )
                    )
                    step_sequence += 1
                    content_chunk = build_chunk(
                        step=matched_step,
                        node_name=node_name,
                        update_meta=update_meta,
                        model_name=model_name,
                        content=content,
                        tool_calls=[],
                    )
                    if matched_step and node_name != "tools":
                        emit_step_started(matched_step)
                        step_output = self._parse_step_output(matched_step["executor_name"], content)
                        activities = list(step_outputs[matched_step["id"]].get("activities", []))
                        existing_chunks = list(step_outputs[matched_step["id"]].get("chunks", []))
                        subgraph_order = dict(step_outputs[matched_step["id"]].get("_subgraph_order", {}))
                        current_subgraph = subgraph_activity(matched_step, update_meta, node_name)
                        todo_items = self._extract_todo_items(content)
                        updated_todos = self._extract_updated_todos_from_text(content)
                        todos_for_subgraph = []
                        if updated_todos:
                            todos_for_subgraph = updated_todos
                        for item in todo_items[:6]:
                            todos_for_subgraph.append({"content": item, "status": "in_progress"})
                        is_json_like = (
                            (content.startswith("{") and content.endswith("}"))
                            or (content.startswith("[") and content.endswith("]"))
                        )
                        progress_detail = None
                        if not is_json_like:
                            progress_detail = content[:240]
                        subgraph_update = {
                            **current_subgraph,
                            "detail": progress_detail or step_output.get("summary") or current_subgraph.get("detail"),
                            "status": "completed" if is_json_like else "running",
                        }
                        if todos_for_subgraph:
                            subgraph_update["todos"] = todos_for_subgraph
                        emit_step_activity(matched_step, subgraph_update)
                        append_subagent_message(
                            matched_step,
                            progress_detail or step_output.get("summary") or matched_step.get("goal") or "已更新执行状态。",
                            kind="assistant",
                            activity_id=subgraph_update.get("activity_id"),
                            subgraph_label=subgraph_update.get("label"),
                        )
                        activities = list(step_outputs[matched_step["id"]].get("activities", []))
                        previous_tool_results = step_outputs[matched_step["id"]].get("tool_results", [])
                        existing_messages = list(step_outputs[matched_step["id"]].get("subagent_messages", []))
                        existing_session = dict(step_outputs[matched_step["id"]].get("subagent_session", {}))
                        step_outputs[matched_step["id"]] = step_output
                        step_outputs[matched_step["id"]]["activities"] = activities
                        step_outputs[matched_step["id"]]["chunks"] = existing_chunks
                        step_outputs[matched_step["id"]]["tool_results"] = previous_tool_results
                        step_outputs[matched_step["id"]]["subagent_messages"] = existing_messages
                        step_outputs[matched_step["id"]]["subagent_session"] = existing_session
                        step_outputs[matched_step["id"]]["_subgraph_order"] = subgraph_order
                        step_status[matched_step["id"]] = {
                            "status": "running",
                            "summary": step_output.get("summary") or matched_step.get("goal"),
                        }
                        if progress_callback:
                            progress_callback(
                                "step_progress",
                                {
                                    "step_id": matched_step["id"],
                                    "executor_name": matched_step["executor_name"],
                                    "summary": progress_detail or step_output.get("summary") or matched_step.get("goal"),
                                    "chunk": content_chunk,
                                },
                            )
                if node_name == "tools" and matched_step:
                    parsed_tool_result = self._parse_tool_result_content(content)
                    pending_call = pending_tool_calls[matched_step["id"]].pop(0) if pending_tool_calls[matched_step["id"]] else {}
                    tool_name = pending_call.get("tool_name") or "unknown_tool"
                    tool_call_id = pending_call.get("tool_call_id")
                    if tool_call_id:
                        bind_namespace_to_step(f"tools:{tool_call_id}", matched_step, source="tool_result")
                    _log_header("TOOL RESULT")
                    log_tool(
                        tool_name,
                        _json_preview(
                            {
                                "step_id": matched_step["id"],
                                "executor_name": matched_step["executor_name"],
                                "parsed_tool_result": parsed_tool_result,
                            }
                        ),
                    )
                    result_chunk = build_chunk(
                        step=matched_step,
                        node_name=node_name,
                        update_meta=update_meta,
                        model_name=model_name,
                        content=content,
                        tool_calls=[],
                        tool_result=parsed_tool_result,
                    )
                    step_outputs[matched_step["id"]].setdefault("tool_results", []).append(
                        {
                            "tool_name": tool_name,
                            "args": pending_call.get("args") or {},
                            "result": parsed_tool_result,
                        }
                    )
                    append_subagent_message(
                        matched_step,
                        "已收到一批结构化结果，正在整理为当前步骤输出。",
                        kind="status",
                    )
                    if progress_callback:
                        progress_callback(
                            "reasoning",
                            {
                                "id": f"reasoning-{step_sequence}",
                                "stage": matched_step["executor_name"],
                                "kind": "log",
                                "content": content,
                            },
                        )
                        progress_callback(
                            "step_progress",
                            {
                                "step_id": matched_step["id"],
                                "executor_name": matched_step["executor_name"],
                                "summary": "已收到一批结构化结果，正在整理为当前步骤输出。",
                                "chunk": result_chunk,
                            },
                        )
                elif content:
                    final_text = content

        if final_text is None:
            raise RuntimeError("agent stream ended without a final message")

        _log_header("FINAL RAW OUTPUT")
        _log(final_text)
        parsed = parse_orchestrator_payload(final_text).model_dump()
        for step in execution_plan.get("steps", []):
            if step["executor_name"] == "orchestrator":
                step_outputs[step["id"]] = {
                    "summary": parsed.get("reason") or "final synthesis completed",
                    "whitebox_trace": parsed.get("tool_trace", []) or [],
                    "trace": parsed.get("tool_trace", []) or [],
                    "objective_data": parsed.get("objective_data"),
                    "evidence": parsed.get("evidence", []) or [],
                    "artifacts": parsed.get("artifacts", []) or [],
                    "visualization": parsed.get("visualization"),
                    "activities": [
                        {
                            "kind": "response",
                            "label": "orchestrator",
                            "status": "completed",
                            "detail": parsed.get("reason") or "final synthesis completed",
                        }
                    ],
                    "chunks": [],
                    "subagent_messages": [],
                    "subagent_session": {
                        "session_id": f"session-{step['id']}",
                        "step_id": step["id"],
                        "executor_name": step["executor_name"],
                        "status": "success",
                        "message_ids": [],
                        "artifact_ids": [],
                    },
                    "raw_content": final_text,
                }
        _log_header("PARSED WHITEBOX OUTPUT")
        _log(json.dumps(parsed, ensure_ascii=False, indent=2))
        for step in execution_plan.get("steps", []):
            step_id = step["id"]
            executor_name = step["executor_name"]
            step_output = step_outputs.get(step_id, {})
            if executor_name == "orchestrator":
                step_status[step_id] = {
                    "status": "success",
                    "summary": step_output.get("summary") or "final synthesis completed",
                }
            elif step_id not in started_steps:
                step_status[step_id] = {
                    "status": "skipped",
                    "summary": "not observed in orchestrator stream",
                }
            else:
                step_status[step_id]["status"] = "success"
                step_status[step_id]["summary"] = step_output.get("summary") or step_status[step_id]["summary"]
            finalize_step_activities(step_id)
            if step_status[step_id]["status"] == "success":
                emit_unlocked_steps()
            if progress_callback:
                evidence_cards = self._build_step_evidence_cards(executor_name, step_output, step_id)
                step_artifacts = [dump_model(artifact) for artifact in self._normalize_step_artifacts(executor_name, step_output, step_id)]
                progress_callback(
                    "step_completed",
                    {
                        "step_id": step_id,
                        "executor_name": executor_name,
                        "executor_type": step["executor_type"],
                        "status": step_status[step_id]["status"],
                        "summary": step_status[step_id]["summary"],
                        "whitebox_trace": step_output.get("whitebox_trace", []),
                        "evidence": step_output.get("evidence", []),
                        "artifacts": step_artifacts,
                        "objective_data": step_output.get("objective_data"),
                        "visualization": step_output.get("visualization"),
                        "evidence_cards": evidence_cards,
                        "raw_output": {
                            "summary": step_output.get("summary"),
                            "whitebox_trace": step_output.get("whitebox_trace", []),
                            "objective_data": step_output.get("objective_data"),
                            "activities": step_output.get("activities", []),
                            "chunks": step_output.get("chunks", []),
                            "subagent_messages": step_output.get("subagent_messages", []),
                            "subagent_session": step_output.get("subagent_session"),
                            "tool_results": step_output.get("tool_results", []),
                            "artifacts": step_artifacts,
                            "evidence_cards": evidence_cards,
                            "visualization": step_output.get("visualization"),
                            "raw_content": step_output.get("raw_content"),
                        },
                    },
                )

        return {
            "plan": execution_plan,
            "parsed": parsed,
            "stream_events": stream_events,
            "step_status": step_status,
            "step_outputs": step_outputs,
            "raw_runtime_events": raw_runtime_events,
        }

    def _normalize_rag_source(self, item: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict(item.get("metadata") or {})
        file_path = item.get("file_path") or metadata.get("source") or metadata.get("source_path")
        file_name = item.get("file_name")
        if not file_name and file_path:
            file_name = Path(file_path).name
        page_number = item.get("page_number") or metadata.get("page")
        try:
            page_number = int(page_number) if page_number is not None and str(page_number) != "" else None
        except (TypeError, ValueError):
            page_number = None
        return {
            "title": item.get("title") or "Local RAG",
            "snippet": item.get("snippet") or "",
            "url": item.get("url"),
            "source": item.get("source") or "local_rag",
            "published_at": item.get("published_at"),
            "source_type": "local_rag",
            "file_path": file_path,
            "file_name": file_name,
            "page_number": page_number,
            "chunk_type": item.get("chunk_type") or metadata.get("chunk_type"),
            "highlight_text": item.get("highlight_text") or item.get("snippet") or "",
            "relevance": item.get("relevance"),
            "metadata": metadata,
        }

    def _normalize_web_source(self, item: Dict[str, Any]) -> Dict[str, Any]:
        url = item.get("url")
        domain = None
        if isinstance(url, str) and url:
            domain = urlparse(url).netloc or None
        return {
            "title": item.get("title") or "(untitled)",
            "snippet": item.get("snippet") or "",
            "url": url,
            "source": item.get("source") or "web_search",
            "published_at": item.get("published_at"),
            "source_type": "web_search",
            "highlight_text": item.get("highlight_text") or item.get("snippet") or "",
            "relevance": item.get("relevance"),
            "metadata": {
                **dict(item.get("metadata") or {}),
                **({"domain": domain} if domain else {}),
            },
        }

    def _build_evidence_cards(self, artifacts: List[RuntimeArtifact]) -> List[EvidenceCard]:
        cards: List[EvidenceCard] = []
        for index, artifact in enumerate(artifacts, start=1):
            card = self._runtime_artifact_to_evidence_card(artifact, fallback_index=index)
            if card is not None:
                cards.append(card)
        return cards

    def _build_subagent_sessions(
        self,
        execution_plan: Dict[str, Any],
        step_status: Dict[str, Dict[str, Any]],
        step_outputs: Dict[str, Dict[str, Any]],
    ) -> List[SubagentSessionView]:
        sessions: List[SubagentSessionView] = []
        for step in execution_plan.get("steps", []):
            step_output = step_outputs.get(step["id"], {})
            session = dict(step_output.get("subagent_session") or {})
            if not session:
                continue
            artifacts = self._normalize_step_artifacts(step["executor_name"], step_output, step["id"])
            session["status"] = step_status.get(step["id"], {}).get("status", "pending")
            session["artifact_ids"] = [artifact.artifact_id for artifact in artifacts]
            session["message_ids"] = [item.get("id") for item in step_output.get("subagent_messages", []) if item.get("id")]
            session["messages"] = [SubagentMessageView(**item) for item in step_output.get("subagent_messages", []) if isinstance(item, dict)]
            _log(
                f"[subagent_session] step_id={step['id']} executor={step['executor_name']} "
                f"status={session['status']} messages={len(session['messages'])} artifacts={len(session['artifact_ids'])}"
            )
            sessions.append(SubagentSessionView(**session))
        return sessions

    def _build_message_memory(
        self,
        message_id: str,
        run_id: str,
        answer_markdown: str,
        evidence_cards: List[EvidenceCard],
        referenced_artifact_ids: Optional[List[str]] = None,
    ) -> ConversationMemoryEntry:
        referenced_set = {
            str(artifact_id)
            for artifact_id in (referenced_artifact_ids or [])
            if artifact_id
        }
        selected_cards = [
            card for card in evidence_cards
            if not referenced_set or card.id in referenced_set
        ]
        references = [
            EvidenceReference(
                artifact_id=card.id,
                cite_key=card.cite_key,
                reference_index=card.reference_index,
                title=card.title,
                summary=card.summary or card.snippet[:120],
                evidence_type=card.evidence_type,
            )
            for card in selected_cards[:8]
        ]
        summary = answer_markdown.strip().split("\n")[0][:240] if answer_markdown.strip() else ""
        return ConversationMemoryEntry(
            message_id=message_id,
            role="assistant",
            run_id=run_id,
            content=answer_markdown,
            summary=summary,
            referenced_artifact_ids=[ref.artifact_id for ref in references],
            evidence_references=references,
        )

    def _build_runtime_steps(
        self,
        execution_plan: Dict[str, Any],
        step_status: Dict[str, Dict[str, Any]],
        step_outputs: Dict[str, Dict[str, Any]],
    ) -> List[RuntimeStep]:
        steps: List[RuntimeStep] = []
        for step in execution_plan.get("steps", []):
            step_output = step_outputs.get(step["id"], {})
            artifacts = self._normalize_step_artifacts(step["executor_name"], step_output, step["id"])
            steps.append(
                RuntimeStep(
                    step_id=step["id"],
                    executor_name=step["executor_name"],
                    executor_type=step["executor_type"],
                    status=step_status.get(step["id"], {}).get("status", "skipped"),
                    title=step["goal"],
                    summary=step_status.get(step["id"], {}).get("summary"),
                    depends_on=step.get("depends_on", []),
                    parallel_group=step.get("parallel_group"),
                    trace=step_output.get("trace", []) or step_output.get("whitebox_trace", []),
                    objective_data=step_output.get("objective_data"),
                    artifacts=artifacts,
                    raw_output={
                        "summary": step_output.get("summary"),
                        "raw_content": step_output.get("raw_content"),
                        "activities": step_output.get("activities", []),
                        "chunks": step_output.get("chunks", []),
                        "subagent_messages": step_output.get("subagent_messages", []),
                        "subagent_session": step_output.get("subagent_session"),
                        "tool_results": step_output.get("tool_results", []),
                    },
                )
            )
        return steps

    def _build_runtime_artifacts(self, execution_plan: Dict[str, Any], step_outputs: Dict[str, Dict[str, Any]]) -> List[RuntimeArtifact]:
        artifacts: List[RuntimeArtifact] = []
        seen: set[str] = set()
        for step in execution_plan.get("steps", []):
            for artifact in self._normalize_step_artifacts(step["executor_name"], step_outputs.get(step["id"], {}), step["id"]):
                signature = self._artifact_signature(artifact)
                if signature in seen:
                    continue
                seen.add(signature)
                artifacts.append(artifact)
        return artifacts

    def _build_runtime_events(
        self,
        run_id: Optional[str],
        execution_plan: Dict[str, Any],
        step_status: Dict[str, Dict[str, Any]],
        step_outputs: Dict[str, Dict[str, Any]],
    ) -> List[RuntimeEvent]:
        events: List[RuntimeEvent] = []
        sequence = 1
        events.append(
            RuntimeEvent(
                event="plan_ready",
                run_id=run_id,
                sequence=sequence,
                payload={"execution_plan": execution_plan},
            )
        )
        sequence += 1
        for step in execution_plan.get("steps", []):
            events.append(
                RuntimeEvent(
                    event="step_started",
                    run_id=run_id,
                    step_id=step["id"],
                    sequence=sequence,
                    payload={
                        "executor_name": step["executor_name"],
                        "executor_type": step["executor_type"],
                        "goal": step["goal"],
                    },
                )
            )
            sequence += 1
            step_output = step_outputs.get(step["id"], {})
            for activity in step_output.get("activities", []):
                events.append(
                    RuntimeEvent(
                        event="step_progress",
                        run_id=run_id,
                        step_id=step["id"],
                        sequence=sequence,
                        payload={"activity": activity},
                    )
                )
                sequence += 1
            events.append(
                RuntimeEvent(
                    event="step_completed",
                    run_id=run_id,
                    step_id=step["id"],
                    sequence=sequence,
                    payload={
                        "status": step_status.get(step["id"], {}).get("status", "skipped"),
                        "summary": step_status.get(step["id"], {}).get("summary"),
                    },
                )
            )
            sequence += 1
        return events

    def _reference_markdown(self, evidence_cards: List[EvidenceCard]) -> str:
        lines: List[str] = []
        for index, card in enumerate(evidence_cards, start=1):
            ref_index = card.reference_index or index
            title = card.title or f"Evidence {ref_index}"
            source_label = card.source_label or card.evidence_type
            locator = card.locator
            locator_text = title

            extras: List[str] = [source_label] if source_label else []
            if card.published_at:
                extras.append(card.published_at)
            if locator.file_name:
                page_suffix = f" p.{locator.page_number}" if locator.page_number else ""
                extras.append(f"{locator.file_name}{page_suffix}")
            if card.relevance:
                extras.append(card.relevance)
            lines.append(
                f"- [{ref_index}] {locator_text}" + (f" | {' | '.join(extras)}" if extras else "")
            )
        return "\n".join(lines)

    def _remap_answer_citations(
        self,
        answer_markdown: str,
        referenced_artifact_ids: List[str],
        evidence_cards: List[EvidenceCard],
        runtime_artifacts: Optional[List[RuntimeArtifact]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        answer = (answer_markdown or "").strip()
        if not answer or not evidence_cards:
            history_map = self._history_artifact_reference_map(conversation_history)
            history_cite_map = self._history_cite_key_reference_map(conversation_history)
            if not answer or not history_map:
                if not answer or not history_cite_map:
                    return answer
                return ARTIFACT_CITATION_RE.sub(
                    lambda match: f"[{history_cite_map.get(match.group(1), match.group(1))}]"
                    if match.group(1) in history_cite_map
                    else match.group(0),
                    answer,
                )
            return ARTIFACT_CITATION_RE.sub(
                lambda match: f"[{history_cite_map.get(match.group(1), history_map.get(match.group(1), match.group(1)))}]"
                if match.group(1) in history_map or match.group(1) in history_cite_map
                else match.group(0),
                answer,
            )

        artifact_to_reference: Dict[str, int] = self._history_artifact_reference_map(conversation_history)
        cite_key_to_reference: Dict[str, int] = self._history_cite_key_reference_map(conversation_history)
        step_to_references: Dict[str, List[int]] = {}
        title_to_reference: Dict[str, int] = {}
        for card in evidence_cards:
            if card.id and card.reference_index:
                artifact_to_reference[card.id] = card.reference_index
            if card.cite_key and card.reference_index:
                cite_key_to_reference[card.cite_key] = card.reference_index
            if card.title and card.reference_index:
                title_to_reference[card.title] = card.reference_index
        signature_to_reference = {
            self._signature_from_evidence_card(card): card.reference_index
            for card in evidence_cards
            if card.reference_index
        }
        for artifact in runtime_artifacts or []:
            signature = self._artifact_signature(artifact)
            reference_index = signature_to_reference.get(signature)
            if artifact.step_id and reference_index:
                step_to_references.setdefault(str(artifact.step_id), []).append(reference_index)
        step_to_references = {
            step_id: sorted(set(refs))
            for step_id, refs in step_to_references.items()
        }

        def artifact_replacer(match: re.Match[str]) -> str:
            citation_key = match.group(1)
            reference_index = cite_key_to_reference.get(citation_key)
            if reference_index is None:
                reference_index = artifact_to_reference.get(citation_key)
            if reference_index is None:
                reference_index = title_to_reference.get(citation_key)
            return f"[{reference_index}]" if reference_index is not None else match.group(0)

        def step_replacer(match: re.Match[str]) -> str:
            step_id = match.group(1)
            ordinal = int(match.group(2) or "1")
            refs = step_to_references.get(step_id, [])
            if not refs:
                return match.group(0)
            target_index = refs[min(max(ordinal - 1, 0), len(refs) - 1)]
            return f"[{target_index}]"

        remapped_answer = STEP_CITATION_RE.sub(step_replacer, answer)
        remapped_answer = ARTIFACT_CITATION_RE.sub(artifact_replacer, remapped_answer)

        if ARTIFACT_CITATION_RE.search(answer) or STEP_CITATION_RE.search(answer):
            return remapped_answer

        if not referenced_artifact_ids:
            return remapped_answer

        local_to_global: Dict[int, int] = {}
        for local_index, artifact_id in enumerate(referenced_artifact_ids, start=1):
            reference_index = artifact_to_reference.get(artifact_id)
            if reference_index is None:
                reference_index = title_to_reference.get(artifact_id)
            if reference_index is not None:
                local_to_global[local_index] = reference_index

        if not local_to_global:
            return remapped_answer

        def replacer(match: re.Match[str]) -> str:
            local_index = int(match.group(1))
            return f"[{local_to_global.get(local_index, local_index)}]"

        return re.sub(r"(?<!\])\[(\d+)\](?!\()", replacer, remapped_answer)

    def _answer_with_references(
        self,
        answer_markdown: str,
        evidence_cards: List[EvidenceCard],
        referenced_artifact_ids: Optional[List[str]] = None,
        runtime_artifacts: Optional[List[RuntimeArtifact]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        answer = self._remap_answer_citations(
            answer_markdown,
            referenced_artifact_ids or [],
            evidence_cards,
            runtime_artifacts=runtime_artifacts,
            conversation_history=conversation_history,
        )
        if not evidence_cards:
            return answer

        reference_block = self._reference_markdown(evidence_cards)
        has_reference_section = bool(re.search(r"(^|\n)#{1,6}\s*参考文献", answer))

        if has_reference_section:
            return answer

        return f"{answer}\n\n## 参考文献\n{reference_block}".strip()

    def _build_execution_trace(
        self,
        execution_plan: Dict[str, Any],
        stream_events: List[Dict[str, Any]],
        step_status: Dict[str, Dict[str, Any]],
        step_outputs: Dict[str, Dict[str, Any]],
        evidence_reference_map: Optional[Dict[str, int]] = None,
    ) -> List[ExecutionTraceStep]:
        traces: List[ExecutionTraceStep] = []
        raw_event_texts = [event["content"] for event in stream_events if event.get("content")]
        for sequence, step in enumerate(execution_plan.get("steps", []), start=1):
            stage = "synthesis" if step["executor_type"] == "synthesis" else "subagent"
            if step["executor_name"] == "visualize-agent":
                stage = "visualization"
            step_output = step_outputs.get(step["id"], {})
            current_status = step_status.get(step["id"], {}).get("status", "skipped")
            current_summary = step_status.get(step["id"], {}).get("summary")
            evidence_cards = self._build_step_evidence_cards(step["executor_name"], step_output, step["id"])
            step_artifacts = [dump_model(artifact) for artifact in self._normalize_step_artifacts(step["executor_name"], step_output, step["id"])]
            if evidence_reference_map:
                for card in evidence_cards:
                    signature = self._signature_from_evidence_card(card)
                    if signature in evidence_reference_map:
                        card["reference_index"] = evidence_reference_map[signature]
            traces.append(
                ExecutionTraceStep(
                    step_id=step["id"],
                    sequence=sequence,
                    stage=stage,
                    executor_type=step["executor_type"],
                    executor_name=step["executor_name"],
                    status=current_status,
                    title=step["goal"],
                    summary=current_summary,
                    depends_on=step.get("depends_on", []),
                    parallel_group=step.get("parallel_group"),
                    whitebox_trace=step_output.get("whitebox_trace", []),
                    raw_output={
                        "summary": step_output.get("summary"),
                        "objective_data": step_output.get("objective_data"),
                        "visualization": step_output.get("visualization"),
                        "activities": step_output.get("activities", []),
                        "chunks": step_output.get("chunks", []),
                        "subagent_messages": step_output.get("subagent_messages", []),
                        "subagent_session": step_output.get("subagent_session"),
                        "tool_results": step_output.get("tool_results", []),
                        "artifacts": step_artifacts,
                        "evidence_cards": evidence_cards,
                        "raw_content": step_output.get("raw_content"),
                        "stream_events": raw_event_texts[:12],
                    },
                )
            )
        return traces

    def _build_reasoning_entries(self, execution_plan: Dict[str, Any], parsed: Dict[str, Any], stream_events: List[Dict[str, Any]]) -> List[ReasoningEntry]:
        reasoning = [
            ReasoningEntry(
                id="planner-reasoning",
                stage="planner",
                kind="planner_reasoning",
                content=execution_plan.get("reasoning", ""),
            )
        ]
        for idx, item in enumerate(parsed.get("tool_trace", []) or [], start=1):
            reasoning.append(
                ReasoningEntry(
                    id=f"tool-trace-{idx}",
                    stage="orchestrator",
                    kind="whitebox_trace",
                    content=str(item),
                )
            )
        for idx, event in enumerate(stream_events[:20], start=1):
            if event.get("content"):
                reasoning.append(
                    ReasoningEntry(
                        id=f"log-{idx}",
                        stage=event["node_name"],
                        kind="log",
                        content=event["content"],
                    )
                )
        reasoning.append(
            ReasoningEntry(
                id="synthesis",
                stage="synthesis",
                kind="synthesis",
                content=parsed.get("final_answer_markdown", ""),
            )
        )
        return reasoning

    def _build_response(
        self,
        execution: Dict[str, Any],
        message_id: Optional[str] = None,
        request_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        thinking_mode: bool = True,
    ) -> ChatResponse:
        execution_plan = execution["plan"]
        parsed = execution["parsed"]
        stream_events = execution["stream_events"]
        raw_runtime_events = execution.get("raw_runtime_events", [])
        step_status_map = execution["step_status"]
        step_outputs = execution["step_outputs"]
        reference_offset = self._max_reference_index_from_history(conversation_history)
        runtime_steps = self._build_runtime_steps(execution_plan, step_status_map, step_outputs)
        runtime_artifacts = self._build_runtime_artifacts(execution_plan, step_outputs)
        evidence_cards = self._build_evidence_cards(runtime_artifacts)
        evidence_reference_map = self._assign_reference_indices(evidence_cards, start_index=reference_offset)
        for artifact in runtime_artifacts:
            signature = self._artifact_signature(artifact)
            artifact.reference_index = evidence_reference_map.get(signature)
        answer_markdown = self._answer_with_references(
            parsed.get("final_answer_markdown", ""),
            evidence_cards,
            referenced_artifact_ids=parsed.get("referenced_artifact_ids", []),
            runtime_artifacts=runtime_artifacts,
            conversation_history=conversation_history,
        )
        subagent_sessions = self._build_subagent_sessions(execution_plan, step_status_map, step_outputs)
        effective_message_id = message_id or str(uuid4())
        message_memory = self._build_message_memory(
            effective_message_id,
            effective_message_id,
            answer_markdown,
            evidence_cards,
            referenced_artifact_ids=parsed.get("referenced_artifact_ids", []),
        )

        blocks: List[ContentBlock] = [
            StatusIndicatorBlock(type="status_indicator", content="执行完成"),
        ]

        for step in execution_plan.get("steps", []):
            current_step_status = step_status_map.get(step["id"], {})
            blocks.append(
                ToolExecutionBlock(
                    type="tool_execution",
                    tool_name=step["executor_name"],
                    status=current_step_status.get("status", "skipped"),
                    summary=current_step_status.get("summary"),
                )
            )

        objective_data = parsed.get("objective_data")
        if not isinstance(objective_data, dict):
            objective_data = next(
                (
                    artifact.content
                    for artifact in runtime_artifacts
                    if artifact.artifact_type == "metric" and isinstance(artifact.content, dict)
                ),
                None,
            )
        if isinstance(objective_data, dict) and objective_data:
            blocks.append(
                ObjectiveDataBlock(
                    type="objective_data",
                    data_source="finance-data-subagent",
                    content=objective_data,
                    source_label="Yahoo Finance via yfinance",
                    source_url=self._finance_source_url(objective_data),
                )
            )

        evidence_sources = []
        for artifact in runtime_artifacts:
            card = self._runtime_artifact_to_evidence_card(artifact)
            if card is None:
                continue
            evidence_sources.append(
                RAGEvidenceSource(
                    title=card.title,
                    snippet=card.snippet,
                    url=card.locator.url,
                    source=card.source_label,
                    published_at=card.published_at,
                    source_type=card.evidence_type,
                    file_path=card.locator.file_path,
                    file_name=card.locator.file_name,
                    page_number=card.locator.page_number,
                    chunk_type=card.locator.chunk_type,
                    highlight_text=card.highlight_text,
                    relevance=card.relevance,
                    metadata=card.metadata,
                )
            )
        if evidence_sources:
            blocks.append(RAGEvidenceBlock(type="rag_evidence", sources=evidence_sources))

        visualization_block = None
        visualization = parsed.get("visualization")
        if not (isinstance(visualization, dict) and visualization.get("html_content")):
            visualization = next(
                (
                    {
                        "html_content": artifact.content.get("html_content"),
                        "description": artifact.summary,
                        "chart_type": artifact.content.get("chart_type"),
                        "title": artifact.title,
                    }
                    for artifact in runtime_artifacts
                    if artifact.artifact_type == "chart"
                ),
                None,
            )
        if isinstance(visualization, dict) and visualization.get("html_content"):
            visualization_block = HTMLRenderBlock(
                type="html_render",
                html_content=visualization["html_content"],
                description=visualization.get("description"),
                chart_type=visualization.get("chart_type"),
                title=visualization.get("title"),
            )
            blocks.append(visualization_block)

        blocks.append(LLMSummaryBlock(type="llm_summary", content=answer_markdown))

        whitebox = None
        if thinking_mode:
            layout_hints = FrontendLayoutHints(
                preferred_layout="two_column",
                answer_panel_order=["answer", "visualization", "evidence", "trace", "debug"],
                evidence_tabs=["finance_data", "local_rag", "web_search"],
                default_expanded_trace_steps=[step["id"] for step in execution_plan.get("steps", [])[:2]],
            )
            whitebox = WhiteboxPayload(
                runtime=RuntimePayload(
                    run_id=effective_message_id,
                    status="completed",
                    execution_plan=ExecutionPlanView(
                        intent=execution_plan["intent"],
                        reasoning=execution_plan["reasoning"],
                        requires_visualization=execution_plan.get("requires_visualization", False),
                        synthesis_requirements=execution_plan.get("synthesis_requirements", []),
                        steps=[PlanStepView(**step) for step in execution_plan.get("steps", [])],
                    ),
                    steps=runtime_steps,
                    events=self._build_runtime_events(effective_message_id, execution_plan, step_status_map, step_outputs),
                    reasoning=self._build_reasoning_entries(execution_plan, parsed, stream_events),
                    artifacts=runtime_artifacts,
                    subagent_sessions=subagent_sessions,
                    raw_runtime_events=raw_runtime_events,
                    layout_hints=layout_hints,
                ),
                artifacts=runtime_artifacts,
                execution_plan=ExecutionPlanView(
                    intent=execution_plan["intent"],
                    reasoning=execution_plan["reasoning"],
                    requires_visualization=execution_plan.get("requires_visualization", False),
                    synthesis_requirements=execution_plan.get("synthesis_requirements", []),
                    steps=[PlanStepView(**step) for step in execution_plan.get("steps", [])],
                ),
                execution_trace=self._build_execution_trace(
                    execution_plan,
                    stream_events,
                    step_status_map,
                    step_outputs,
                    evidence_reference_map,
                ),
                reasoning=self._build_reasoning_entries(execution_plan, parsed, stream_events),
                evidence_cards=evidence_cards,
                visualization=visualization_block,
                layout_hints=layout_hints,
            )

        return ChatResponse(
            request_id=request_id,
            message_id=effective_message_id,
            role="assistant",
            status="completed",
            answer_markdown=answer_markdown,
            content_blocks=blocks,
            message_memory=message_memory,
            whitebox=whitebox,
        )

    def build_contract_response(
        self,
        query: str,
        request_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
        enable_local_rag: bool = True,
        enable_finance_data: bool = True,
        enable_web_search: bool = False,
        enable_visualization: bool = False,
        thinking_mode: bool = True,
    ) -> ChatResponse:
        execution = self.execute(
            query=query,
            conversation_history=conversation_history,
            image_base64=image_base64,
            image_url=image_url,
            enable_local_rag=enable_local_rag,
            enable_finance_data=enable_finance_data,
            enable_web_search=enable_web_search,
            enable_visualization=enable_visualization,
        )
        return self._build_response(
            execution,
            request_id=request_id,
            conversation_history=conversation_history,
            thinking_mode=thinking_mode,
        )


    def _sse_event(self, event_name: str, payload: Dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def stream_contract_events(
        self,
        query: str,
        request_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
        enable_local_rag: bool = True,
        enable_finance_data: bool = True,
        enable_web_search: bool = False,
        enable_visualization: bool = False,
        thinking_mode: bool = True,
    ) -> AsyncGenerator[str, None]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[tuple[str, Dict[str, Any]]]] = asyncio.Queue()
        message_id = str(uuid4())
        effective_request_id = request_id or message_id

        def emit(event_name: str, payload: Dict[str, Any]) -> None:
            enriched = {"request_id": effective_request_id, **payload}
            loop.call_soon_threadsafe(queue.put_nowait, (event_name, enriched))

        def progress_callback(event_name: str, payload: Dict[str, Any]) -> None:
            emit(event_name, payload)

        def run() -> None:
            try:
                emit(
                    "status",
                    {
                        "message_id": message_id,
                        "request_id": effective_request_id,
                        "role": "assistant",
                        "status": "processing",
                        "answer_markdown": "",
                        "content_blocks": [
                            dump_model(StatusIndicatorBlock(type="status_indicator", content="正在规划与执行..."))
                        ],
                    },
                )
                execution = None
                last_exc: Optional[Exception] = None
                for attempt in range(1, 4):
                    try:
                        if attempt > 1:
                            _log_header("STREAM RETRY")
                            _log(
                                _json_preview(
                                    {
                                        "attempt": attempt,
                                        "reason": str(last_exc) if last_exc else "unknown",
                                    }
                                )
                            )
                        execution = self.execute(
                            query=query,
                            conversation_history=conversation_history,
                            image_base64=image_base64,
                            image_url=image_url,
                            enable_local_rag=enable_local_rag,
                            enable_finance_data=enable_finance_data,
                            enable_web_search=enable_web_search,
                            enable_visualization=enable_visualization,
                            progress_callback=progress_callback if thinking_mode else None,
                        )
                        break
                    except Exception as exc:  # pragma: no cover
                        last_exc = exc
                        if attempt >= 3 or not _is_transient_stream_error(exc):
                            raise
                        time.sleep(0.8 * attempt)
                if execution is None:
                    raise RuntimeError(str(last_exc) if last_exc else "stream execution failed")
                response = self._build_response(
                    execution=execution,
                    message_id=message_id,
                    request_id=effective_request_id,
                    conversation_history=conversation_history,
                    thinking_mode=thinking_mode,
                )
                emit("completed", dump_model(response))
            except Exception as exc:  # pragma: no cover
                _log_error(_json_preview({"message": "stream_contract_events failed", "error": str(exc)}))
                emit("error", {"message_id": message_id, "error": str(exc)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        asyncio.create_task(asyncio.to_thread(run))

        while True:
            item = await queue.get()
            if item is None:
                break
            event_name, payload = item
            yield self._sse_event(event_name, payload)


router_engine = FinanceAgent()

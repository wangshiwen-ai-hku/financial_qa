"""Backend service using the same orchestrator graph as runner.py."""

from __future__ import annotations

import asyncio
import ast
import json
import re
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional
from urllib.parse import urlparse
from uuid import uuid4

from app.finance_agent.agent import create_finance_agent, plan_query
from app.finance_agent.contracts import extract_json_object, parse_orchestrator_payload, parse_visualization_payload
from app.finance_agent.schema import (
    ChatResponse,
    ContentBlock,
    EvidenceCard,
    EvidenceLocator,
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
    ToolExecutionBlock,
    WhiteboxPayload,
    dump_model,
)
from app.finance_agent.workflow import FeatureFlags


def _log(msg: str) -> None:
    print(f"[AgentService] {msg}")


def _log_header(title: str) -> None:
    print(f"\n=== {title} ===")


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


INLINE_CITATION_RE = re.compile(r"\[\d+\]")
TODO_LINE_RE = re.compile(r"^\s*(?:- \[.\]|-|\*|\d+\.)\s+(.+)$", re.MULTILINE)


class FinanceAgent:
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

    def _execution_message(self, query: str, execution_plan: Dict[str, Any]) -> str:
        execution_plan_json = json.dumps(execution_plan, ensure_ascii=False)
        return (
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
        meta_text = str(update_meta)
        for step in execution_plan.get("steps", []):
            executor_name = step.get("executor_name", "")
            if executor_name and executor_name in meta_text:
                return step
        return self._match_plan_step(execution_plan, node_name)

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

        payload = extract_json_object(content) or {}
        artifacts = payload.get("artifacts", []) if isinstance(payload.get("artifacts"), list) else []
        whitebox_trace = payload.get("trace", []) if isinstance(payload.get("trace"), list) else []
        if not whitebox_trace and isinstance(payload.get("whitebox_trace"), list):
            whitebox_trace = payload.get("whitebox_trace", [])
        summary = (
            payload.get("summary")
            or payload.get("analysis_notes")
            or payload.get("description")
            or payload.get("reason")
            or content.strip()
        )
        visualization = None
        if executor_name == "visualize-agent":
            visualization = self._visualization_from_artifacts(artifacts) or (
                payload.get("visualization") if isinstance(payload.get("visualization"), dict) else None
            )
        return {
            "summary": summary,
            "whitebox_trace": whitebox_trace,
            "trace": whitebox_trace,
            "objective_data": payload.get("objective_data") if isinstance(payload.get("objective_data"), dict) else None,
            "evidence": payload.get("evidence", []) if isinstance(payload.get("evidence"), list) else [],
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

    def _artifact_to_runtime(self, artifact: Dict[str, Any], step_id: str, executor_name: str, index: int) -> RuntimeArtifact:
        artifact_type = str(artifact.get("artifact_type") or "other")
        subtype = artifact.get("subtype")
        raw_content = artifact.get("content") if isinstance(artifact.get("content"), dict) else {}
        content = (
            self._normalize_finance_artifact_content(raw_content)
            if artifact_type == "metric" or subtype == "finance_data"
            else raw_content
        )
        return RuntimeArtifact(
            artifact_id=str(artifact.get("artifact_id") or f"{step_id}-artifact-{index}"),
            artifact_type=artifact_type,
            subtype=subtype,
            title=str(artifact.get("title") or "Untitled artifact"),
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
                    }
                )
        return RuntimeArtifact(
            artifact_id=f"{step_id}-objective",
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
        tool_results = step_output.get("tool_results", []) or []
        if executor_name == "finance-data-subagent":
            for index, item in enumerate(tool_results, start=1):
                if not isinstance(item, dict):
                    continue
                result = item.get("result")
                if isinstance(result, dict):
                    artifacts.extend(
                        self._artifacts_from_finance_tool_result(
                            item.get("tool_name") or "unknown_tool",
                            result,
                            step_id,
                            executor_name,
                            index,
                        )
                    )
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
        for index, item in enumerate(step_output.get("artifacts", []) or [], start=1):
            if isinstance(item, dict):
                artifacts.append(self._artifact_to_runtime(item, step_id, executor_name, index))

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
        return cards

    def _assign_reference_indices(self, evidence_cards: List[EvidenceCard]) -> Dict[str, int]:
        signature_map: Dict[str, int] = {}
        for index, card in enumerate(evidence_cards, start=1):
            card.reference_index = index
            signature_map[self._signature_from_evidence_card(card)] = index
        return signature_map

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

        execution_message = self._execution_message(query, execution_plan)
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
                "raw_content": "",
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
                    },
                )

        def emit_unlocked_steps() -> None:
            for step in execution_plan.get("steps", []):
                if step["id"] in started_steps:
                    continue
                depends_on = step.get("depends_on", []) or []
                if any(step_status.get(dep, {}).get("status") != "success" for dep in depends_on):
                    continue
                emit_step_started(step)
                emit_step_activity(
                    step,
                    {
                        "kind": "progress",
                        "label": "等待步骤输出",
                        "status": "running",
                        "detail": step.get("action_input"),
                    },
                )

        def emit_step_activity(step: Dict[str, Any], activity: Dict[str, Any]) -> None:
            activities = step_outputs[step["id"]].setdefault("activities", [])
            activities.append(activity)
            if progress_callback:
                progress_callback(
                    "step_progress",
                    {
                        "step_id": step["id"],
                        "executor_name": step["executor_name"],
                        "activity": activity,
                    },
                )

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

                matched_step = self._match_plan_step_from_update(execution_plan, update_meta, node_name)

                if tool_calls:
                    _log_header(f"{node_name} | tool_calls")
                    if matched_step:
                        emit_step_started(matched_step)
                        emit_step_activity(
                            matched_step,
                            {
                                "kind": "dispatch",
                                "label": "开始执行计划步骤",
                                "status": "running",
                                "detail": matched_step.get("action_input"),
                            },
                        )
                    for call in tool_calls:
                        tool_name = call.get("name") or "unknown_tool"
                        args = call.get("args", {})
                        _log(f"{tool_name}: {json.dumps(args, ensure_ascii=False)}")
                        if matched_step:
                            pending_tool_calls[matched_step["id"]].append(
                                {
                                    "tool_name": tool_name,
                                    "args": args,
                                }
                            )
                            sanitized = self._build_activity_from_tool_call(call)
                            if sanitized:
                                emit_step_activity(matched_step, sanitized)

                if content:
                    _log_header(f"{node_name}" + (f" | model={model_name}" if model_name else ""))
                    _log(content)
                    step_sequence += 1
                    if matched_step and node_name != "tools":
                        emit_step_started(matched_step)
                        if not step_outputs[matched_step["id"]].get("activities"):
                            emit_step_activity(
                                matched_step,
                                {
                                    "kind": "dispatch",
                                    "label": "开始执行计划步骤",
                                    "status": "running",
                                    "detail": matched_step.get("action_input"),
                                },
                            )
                        step_output = self._parse_step_output(matched_step["executor_name"], content)
                        activities = list(step_outputs[matched_step["id"]].get("activities", []))
                        todo_items = self._extract_todo_items(content)
                        updated_todos = self._extract_updated_todos_from_text(content)
                        if updated_todos:
                            todo_batch_activity = {
                                "kind": "task_list",
                                "label": "更新任务清单",
                                "status": "running",
                                "todos": updated_todos,
                            }
                            emit_step_activity(matched_step, todo_batch_activity)
                            activities.append(todo_batch_activity)
                        for item in todo_items[:6]:
                            todo_activity = {
                                "kind": "todo",
                                "label": item,
                                "status": "noted",
                                "detail": None,
                            }
                            emit_step_activity(matched_step, todo_activity)
                            activities.append(todo_activity)
                        is_json_like = (
                            (content.startswith("{") and content.endswith("}"))
                            or (content.startswith("[") and content.endswith("]"))
                        )
                        if not is_json_like:
                            progress_detail = content[:240]
                            progress_activity = {
                                "kind": "progress",
                                "label": "阶段更新",
                                "status": "running",
                                "detail": progress_detail,
                            }
                            emit_step_activity(matched_step, progress_activity)
                            activities.append(progress_activity)
                        previous_tool_results = step_outputs[matched_step["id"]].get("tool_results", [])
                        step_outputs[matched_step["id"]] = step_output
                        step_outputs[matched_step["id"]]["activities"] = activities
                        step_outputs[matched_step["id"]]["tool_results"] = previous_tool_results
                        step_status[matched_step["id"]] = {
                            "status": "running",
                            "summary": step_output.get("summary") or matched_step.get("goal"),
                        }
                if node_name == "tools" and matched_step:
                    parsed_tool_result = self._parse_tool_result_content(content)
                    pending_call = pending_tool_calls[matched_step["id"]].pop(0) if pending_tool_calls[matched_step["id"]] else {}
                    tool_name = pending_call.get("tool_name") or "unknown_tool"
                    step_outputs[matched_step["id"]].setdefault("tool_results", []).append(
                        {
                            "tool_name": tool_name,
                            "args": pending_call.get("args") or {},
                            "result": parsed_tool_result,
                        }
                    )
                    if progress_callback:
                        progress_callback(
                            "reasoning",
                            {
                                "id": f"reasoning-{step_sequence}",
                                "stage": node_name,
                                "kind": "log",
                                "content": content,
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

    def _build_evidence_cards(self, parsed: Dict[str, Any]) -> List[EvidenceCard]:
        artifacts: List[RuntimeArtifact] = []
        for index, item in enumerate(parsed.get("artifacts", []) or [], start=1):
            if isinstance(item, dict):
                artifacts.append(self._artifact_to_runtime(item, "final", "orchestrator", index))
        if not artifacts:
            objective_data = parsed.get("objective_data")
            if isinstance(objective_data, dict) and objective_data:
                artifacts.append(self._artifact_from_objective_data(objective_data, "final", "orchestrator"))
            for index, item in enumerate(parsed.get("evidence", []) or [], start=1):
                if isinstance(item, dict):
                    artifacts.append(self._artifact_from_legacy_evidence(item, "final", "orchestrator", index))

        cards: List[EvidenceCard] = []
        for index, artifact in enumerate(artifacts, start=1):
            card = self._runtime_artifact_to_evidence_card(artifact, fallback_index=index)
            if card is not None:
                cards.append(card)
        return cards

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
            title = card.title or f"Evidence {index}"
            source_label = card.source_label or card.evidence_type
            locator = card.locator
            locator_text = None
            if locator.url:
                locator_text = f"[{title}]({locator.url})"
            else:
                locator_text = title

            extras: List[str] = [source_label] if source_label else []
            if card.published_at:
                extras.append(card.published_at)
            if locator.file_name:
                page_suffix = f" p.{locator.page_number}" if locator.page_number else ""
                extras.append(f"{locator.file_name}{page_suffix}")
            if card.relevance:
                extras.append(card.relevance)
            lines.append(f"{index}. {locator_text}" + (f" | {' | '.join(extras)}" if extras else ""))
        return "\n".join(lines)

    def _answer_with_references(self, answer_markdown: str, evidence_cards: List[EvidenceCard]) -> str:
        answer = (answer_markdown or "").strip()
        if not evidence_cards:
            return answer

        reference_block = self._reference_markdown(evidence_cards)
        has_reference_section = bool(re.search(r"(^|\n)#{1,6}\s*参考文献", answer))
        has_inline_citations = bool(INLINE_CITATION_RE.search(answer))

        preface = ""
        if not has_inline_citations:
            last_index = len(evidence_cards)
            citation_span = "[1]" if last_index == 1 else f"[1]-[{last_index}]"
            preface = f"\n\n证据引用见参考文献 {citation_span}。"

        if has_reference_section:
            return answer

        return f"{answer}{preface}\n\n## 参考文献\n{reference_block}".strip()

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
        thinking_mode: bool = True,
    ) -> ChatResponse:
        execution_plan = execution["plan"]
        parsed = execution["parsed"]
        stream_events = execution["stream_events"]
        step_status_map = execution["step_status"]
        step_outputs = execution["step_outputs"]
        evidence_cards = self._build_evidence_cards(parsed)
        evidence_reference_map = self._assign_reference_indices(evidence_cards)
        answer_markdown = self._answer_with_references(parsed.get("final_answer_markdown", ""), evidence_cards)
        runtime_steps = self._build_runtime_steps(execution_plan, step_status_map, step_outputs)
        runtime_artifacts = self._build_runtime_artifacts(execution_plan, step_outputs)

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
                    run_id=message_id,
                    status="completed",
                    execution_plan=ExecutionPlanView(
                        intent=execution_plan["intent"],
                        reasoning=execution_plan["reasoning"],
                        requires_visualization=execution_plan.get("requires_visualization", False),
                        synthesis_requirements=execution_plan.get("synthesis_requirements", []),
                        steps=[PlanStepView(**step) for step in execution_plan.get("steps", [])],
                    ),
                    steps=runtime_steps,
                    events=self._build_runtime_events(message_id, execution_plan, step_status_map, step_outputs),
                    reasoning=self._build_reasoning_entries(execution_plan, parsed, stream_events),
                    artifacts=runtime_artifacts,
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
            message_id=message_id or str(uuid4()),
            role="assistant",
            status="completed",
            answer_markdown=answer_markdown,
            content_blocks=blocks,
            whitebox=whitebox,
        )

    def build_contract_response(
        self,
        query: str,
        request_id: Optional[str] = None,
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
            image_base64=image_base64,
            image_url=image_url,
            enable_local_rag=enable_local_rag,
            enable_finance_data=enable_finance_data,
            enable_web_search=enable_web_search,
            enable_visualization=enable_visualization,
        )
        return self._build_response(execution, request_id=request_id, thinking_mode=thinking_mode)

    def _sse_event(self, event_name: str, payload: Dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def stream_contract_events(
        self,
        query: str,
        request_id: Optional[str] = None,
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
                execution = self.execute(
                    query=query,
                    image_base64=image_base64,
                    image_url=image_url,
                    enable_local_rag=enable_local_rag,
                    enable_finance_data=enable_finance_data,
                    enable_web_search=enable_web_search,
                    enable_visualization=enable_visualization,
                    progress_callback=progress_callback if thinking_mode else None,
                )
                response = self._build_response(
                    execution=execution,
                    message_id=message_id,
                    request_id=effective_request_id,
                    thinking_mode=thinking_mode,
                )
                emit("completed", dump_model(response))
            except Exception as exc:  # pragma: no cover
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

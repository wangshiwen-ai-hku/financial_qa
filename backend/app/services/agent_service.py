"""Backend service built on deterministic orchestration plus capability-scoped subagents."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional
from uuid import uuid4

from app.finance_agent.agent import (
    create_finance_data_agent,
    create_rag_search_agent,
    create_visualize_agent,
    create_web_search_agent,
    plan_query,
)
from app.finance_agent.contracts import extract_json_object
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
    StatusIndicatorBlock,
    ToolExecutionBlock,
    WhiteboxPayload,
    dump_model,
)
from app.finance_agent.workflow import FeatureFlags


def _log(msg: str) -> None:
    print(f"[AgentService] {msg}")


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


class FinanceAgent:
    def __init__(self) -> None:
        self.rag_agent = create_rag_search_agent()
        self.finance_agent = create_finance_data_agent()
        self.web_agent = create_web_search_agent()
        self.visualize_agent = create_visualize_agent()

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

    def _worker_prompt(self, query: str, step: Dict[str, Any]) -> str:
        return (
            f"User query:\n{query}\n\n"
            f"Assigned goal:\n{step['goal']}\n\n"
            f"Execution input:\n{step['action_input']}\n\n"
            "Return JSON only."
        )

    def _invoke_worker(self, agent: Any, query: str, step: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": self._worker_prompt(query, step)}]},
            context=context,
        )
        messages = result.get("messages", [])
        raw = _safe_content_text(messages[-1]) if messages else ""
        data = extract_json_object(raw) or {
            "objective_data": None,
            "evidence": [],
            "analysis_notes": raw.strip(),
            "uncertainty": "worker_output_not_json",
            "whitebox_trace": ["worker returned unstructured text"],
        }
        return data

    def route(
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

        context = {
            "query": query,
            "image_base64": image_base64,
            "image_url": image_url,
            "enable_local_rag": enable_local_rag,
            "enable_finance_data": enable_finance_data,
            "enable_web_search": enable_web_search,
            "enable_visualization": enable_visualization,
        }

        worker_map = {
            "rag-search-subagent": self.rag_agent,
            "finance-data-subagent": self.finance_agent,
            "web-search-subagent": self.web_agent,
        }
        plan_steps = [step.model_dump() for step in plan.steps]
        step_by_executor = {step["executor_name"]: step for step in plan_steps}

        results: Dict[str, Dict[str, Any]] = {}
        executed_steps: List[Dict[str, Any]] = []

        root_steps = [
            step
            for step in plan_steps
            if step["executor_type"] == "subagent" and not step["depends_on"]
        ]

        with ThreadPoolExecutor(max_workers=max(1, len(root_steps))) as executor:
            futures = {
                executor.submit(
                    self._invoke_worker,
                    worker_map[step["executor_name"]],
                    query,
                    step,
                    context,
                ): step
                for step in root_steps
                if step["executor_name"] in worker_map
            }
            for future in as_completed(futures):
                step = futures[future]
                try:
                    payload = future.result()
                    results[step["executor_name"]] = payload
                    executed_steps.append(
                        {
                            "step_id": step["id"],
                            "tool_name": step["executor_name"],
                            "status": "success",
                            "summary": payload.get("analysis_notes") or step["goal"],
                            "whitebox_trace": payload.get("whitebox_trace", []) or [],
                            "raw_output": payload,
                        }
                    )
                except Exception as exc:  # pragma: no cover
                    error_payload = {
                        "error": str(exc),
                        "evidence": [],
                        "objective_data": None,
                        "analysis_notes": str(exc),
                        "whitebox_trace": ["worker execution failed"],
                    }
                    results[step["executor_name"]] = error_payload
                    executed_steps.append(
                        {
                            "step_id": step["id"],
                            "tool_name": step["executor_name"],
                            "status": "failed",
                            "summary": str(exc),
                            "whitebox_trace": error_payload["whitebox_trace"],
                            "raw_output": error_payload,
                        }
                    )

        visualize_step = next((step for step in plan_steps if step["executor_name"] == "visualize-agent"), None)
        visualization_payload = None
        finance_payload = results.get("finance-data-subagent")
        if visualize_step and finance_payload and finance_payload.get("objective_data"):
            viz_query = json.dumps(
                {
                    "query": query,
                    "finance_data": finance_payload.get("objective_data"),
                    "analysis_notes": finance_payload.get("analysis_notes"),
                },
                ensure_ascii=False,
            )
            try:
                visualization_payload = self._invoke_worker(
                    self.visualize_agent,
                    viz_query,
                    visualize_step,
                    context,
                )
                executed_steps.append(
                    {
                        "step_id": visualize_step["id"],
                        "tool_name": "visualize-agent",
                        "status": "success",
                        "summary": visualization_payload.get("description") or "visualization generated",
                        "whitebox_trace": visualization_payload.get("whitebox_trace", []) or [],
                        "raw_output": visualization_payload,
                    }
                )
            except Exception as exc:  # pragma: no cover
                executed_steps.append(
                    {
                        "step_id": visualize_step["id"],
                        "tool_name": "visualize-agent",
                        "status": "failed",
                        "summary": str(exc),
                        "whitebox_trace": ["visualization failed"],
                        "raw_output": {"error": str(exc)},
                    }
                )

        synthesis_step = next((step for step in plan_steps if step["executor_type"] == "synthesis"), None)
        if synthesis_step:
            executed_steps.append(
                {
                    "step_id": synthesis_step["id"],
                    "tool_name": synthesis_step["executor_name"],
                    "status": "success",
                    "summary": "synthesized worker outputs into final response contract",
                    "whitebox_trace": ["merge finance, rag, web, and visualization payloads into response"],
                    "raw_output": None,
                }
            )

        return {
            "plan": plan.model_dump(),
            "plan_steps": plan_steps,
            "step_by_executor": step_by_executor,
            "results": results,
            "executed_steps": executed_steps,
            "visualization": visualization_payload,
        }

    def _merge_evidence(self, results: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        for payload in results.values():
            for item in payload.get("evidence", []) or []:
                if isinstance(item, dict):
                    merged.append(item)
            objective = payload.get("objective_data")
            if payload.get("agent_type") == "local_rag" and isinstance(objective, dict):
                for item in objective.get("sources", []) or []:
                    if isinstance(item, dict):
                        merged.append(item)
        return merged

    def _build_summary(self, query: str, routed: Dict[str, Any]) -> str:
        lines = [f"问题：{query}"]
        finance_payload = routed["results"].get("finance-data-subagent")
        rag_payload = routed["results"].get("rag-search-subagent")
        web_payload = routed["results"].get("web-search-subagent")

        if finance_payload and finance_payload.get("analysis_notes"):
            lines.append(f"行情数据：{finance_payload['analysis_notes']}")
        if rag_payload and rag_payload.get("analysis_notes"):
            lines.append(f"本地知识：{rag_payload['analysis_notes']}")
        if web_payload and web_payload.get("analysis_notes"):
            lines.append(f"联网证据：{web_payload['analysis_notes']}")

        if len(lines) == 1:
            lines.append("未获得足够结果。")
        return "\n\n".join(lines)

    def _build_execution_plan_view(self, routed: Dict[str, Any]) -> ExecutionPlanView:
        plan = routed["plan"]
        return ExecutionPlanView(
            intent=plan["intent"],
            reasoning=plan["reasoning"],
            requires_visualization=plan.get("requires_visualization", False),
            synthesis_requirements=plan.get("synthesis_requirements", []),
            steps=[PlanStepView(**step) for step in plan.get("steps", [])],
        )

    def _finance_source_url(self, objective_data: Dict[str, Any]) -> Optional[str]:
        symbol = objective_data.get("symbol")
        if not symbol:
            return None
        return f"https://finance.yahoo.com/quote/{symbol}"

    def _normalize_rag_source(self, item: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict(item.get("metadata") or {})
        title = item.get("title") or "Local RAG"
        snippet = item.get("snippet") or ""
        source = item.get("source") or "Local RAG"

        file_path = item.get("file_path") or metadata.get("source") or metadata.get("source_path")
        file_name = item.get("file_name")
        if not file_name and file_path:
            file_name = Path(file_path).name

        page_number = item.get("page_number") or metadata.get("page")
        try:
            page_number = int(page_number) if page_number is not None and str(page_number) != "" else None
        except (TypeError, ValueError):
            page_number = None

        chunk_type = item.get("chunk_type") or metadata.get("chunk_type")
        if not file_name:
            title_head = title.split("[", 1)[0].strip()
            if title_head and title_head.lower() != "local rag":
                file_name = title_head

        return {
            "title": title,
            "snippet": snippet,
            "url": item.get("url"),
            "source": source,
            "published_at": item.get("published_at"),
            "source_type": "local_rag",
            "file_path": file_path,
            "file_name": file_name,
            "page_number": page_number,
            "chunk_type": chunk_type,
            "highlight_text": item.get("highlight_text") or snippet,
            "relevance": item.get("relevance"),
            "metadata": metadata,
        }

    def _normalize_web_source(self, item: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict(item.get("metadata") or {})
        url = item.get("url") or metadata.get("url")
        return {
            "title": item.get("title") or "(untitled)",
            "snippet": item.get("snippet") or "",
            "url": url,
            "source": item.get("source") or "Web Search",
            "published_at": item.get("published_at"),
            "source_type": "web_search",
            "highlight_text": item.get("highlight_text") or item.get("snippet") or "",
            "relevance": item.get("relevance"),
            "metadata": metadata,
        }

    def _build_evidence_cards(self, routed: Dict[str, Any]) -> List[EvidenceCard]:
        cards: List[EvidenceCard] = []
        evidence_index = 1

        finance_payload = routed["results"].get("finance-data-subagent")
        objective_data = finance_payload.get("objective_data") if finance_payload else None
        if isinstance(objective_data, dict) and objective_data:
            symbol = objective_data.get("symbol") or "unknown"
            as_of = objective_data.get("as_of") or objective_data.get("end_date") or objective_data.get("resolved_date")
            snippet = json.dumps(objective_data, ensure_ascii=False)
            cards.append(
                EvidenceCard(
                    id=f"ev-{evidence_index}",
                    evidence_type="finance_data",
                    title=f"{symbol} market data",
                    summary=finance_payload.get("analysis_notes"),
                    snippet=snippet,
                    source_label="Yahoo Finance via yfinance",
                    published_at=as_of,
                    relevance="用于展示结构化行情与价格事实",
                    locator=EvidenceLocator(
                        locator_type="finance_site",
                        label="Yahoo Finance Quote",
                        url=self._finance_source_url(objective_data),
                    ),
                    metadata=objective_data,
                )
            )
            evidence_index += 1

        rag_payload = routed["results"].get("rag-search-subagent") or {}
        rag_items = []
        if isinstance(rag_payload.get("evidence"), list):
            rag_items.extend([item for item in rag_payload["evidence"] if isinstance(item, dict)])
        if isinstance(rag_payload.get("objective_data"), dict):
            rag_items.extend(
                [item for item in rag_payload["objective_data"].get("sources", []) or [] if isinstance(item, dict)]
            )
        for item in rag_items:
            normalized = self._normalize_rag_source(item)
            cards.append(
                EvidenceCard(
                    id=f"ev-{evidence_index}",
                    evidence_type="local_rag",
                    title=normalized["title"],
                    summary="本地知识库命中",
                    snippet=normalized["snippet"],
                    source_label=normalized["source"],
                    published_at=normalized["published_at"],
                    relevance=normalized["relevance"],
                    highlight_text=normalized["highlight_text"],
                    locator=EvidenceLocator(
                        locator_type="local_file",
                        label=normalized["file_name"] or normalized["title"],
                        file_path=normalized["file_path"],
                        file_name=normalized["file_name"],
                        page_number=normalized["page_number"],
                        chunk_type=normalized["chunk_type"],
                    ),
                    metadata=normalized["metadata"],
                )
            )
            evidence_index += 1

        web_payload = routed["results"].get("web-search-subagent") or {}
        web_items = [item for item in web_payload.get("evidence", []) or [] if isinstance(item, dict)]
        for item in web_items:
            normalized = self._normalize_web_source(item)
            cards.append(
                EvidenceCard(
                    id=f"ev-{evidence_index}",
                    evidence_type="web_search",
                    title=normalized["title"],
                    summary="外部网页/新闻证据",
                    snippet=normalized["snippet"],
                    source_label=normalized["source"],
                    published_at=normalized["published_at"],
                    relevance=normalized["relevance"],
                    highlight_text=normalized["highlight_text"],
                    locator=EvidenceLocator(
                        locator_type="web_page",
                        label=normalized["source"],
                        url=normalized["url"],
                    ),
                    metadata=normalized["metadata"],
                )
            )
            evidence_index += 1

        return cards

    def _build_reasoning_entries(self, query: str, routed: Dict[str, Any], answer_markdown: str) -> List[ReasoningEntry]:
        entries = [
            ReasoningEntry(
                id="reasoning-planner",
                stage="planner",
                kind="planner_reasoning",
                content=routed["plan"]["reasoning"],
            )
        ]
        for executor_name, payload in routed["results"].items():
            analysis_notes = payload.get("analysis_notes")
            if analysis_notes:
                entries.append(
                    ReasoningEntry(
                        id=f"reasoning-{executor_name}",
                        stage=executor_name,
                        kind="analysis_notes",
                        content=analysis_notes,
                    )
                )
            for idx, trace_item in enumerate(payload.get("whitebox_trace", []) or [], start=1):
                entries.append(
                    ReasoningEntry(
                        id=f"trace-{executor_name}-{idx}",
                        stage=executor_name,
                        kind="whitebox_trace",
                        content=str(trace_item),
                    )
                )
        entries.append(
            ReasoningEntry(
                id="reasoning-synthesis",
                stage="synthesis",
                kind="synthesis",
                content=answer_markdown or f"问题：{query}",
            )
        )
        return entries

    def _build_execution_trace(self, routed: Dict[str, Any]) -> List[ExecutionTraceStep]:
        trace_steps: List[ExecutionTraceStep] = []
        step_lookup = {step["id"]: step for step in routed["plan_steps"]}
        execution_lookup = {step["step_id"]: step for step in routed["executed_steps"]}

        for sequence, plan_step in enumerate(routed["plan_steps"], start=1):
            executed = execution_lookup.get(plan_step["id"])
            if plan_step["executor_type"] == "synthesis":
                stage = "synthesis"
            elif plan_step["executor_name"] == "visualize-agent":
                stage = "visualization"
            else:
                stage = "subagent"

            trace_steps.append(
                ExecutionTraceStep(
                    step_id=plan_step["id"],
                    sequence=sequence,
                    stage=stage,
                    executor_type=plan_step["executor_type"],
                    executor_name=plan_step["executor_name"],
                    status=(executed or {}).get("status", "skipped"),
                    title=plan_step["goal"],
                    summary=(executed or {}).get("summary"),
                    depends_on=step_lookup[plan_step["id"]].get("depends_on", []),
                    parallel_group=plan_step.get("parallel_group"),
                    whitebox_trace=(executed or {}).get("whitebox_trace", []) or [],
                    raw_output=(executed or {}).get("raw_output"),
                )
            )
        return trace_steps

    def _build_layout_hints(self, routed: Dict[str, Any]) -> FrontendLayoutHints:
        tabs: List[str] = []
        if routed["results"].get("finance-data-subagent", {}).get("objective_data"):
            tabs.append("finance_data")
        if routed["results"].get("rag-search-subagent"):
            tabs.append("local_rag")
        if routed["results"].get("web-search-subagent"):
            tabs.append("web_search")
        if routed.get("visualization"):
            tabs.append("visualization")

        default_expanded = []
        for step in routed["plan_steps"]:
            if step["executor_name"] in {"finance-data-subagent", "web-search-subagent"}:
                default_expanded.append(step["id"])

        return FrontendLayoutHints(
            preferred_layout="two_column",
            answer_panel_order=["answer", "visualization", "evidence", "trace", "debug"],
            evidence_tabs=tabs,
            default_expanded_trace_steps=default_expanded,
        )

    def build_contract_response(
        self,
        query: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
        enable_local_rag: bool = True,
        enable_finance_data: bool = True,
        enable_web_search: bool = False,
        enable_visualization: bool = False,
    ) -> ChatResponse:
        routed = self.route(
            query=query,
            image_base64=image_base64,
            image_url=image_url,
            enable_local_rag=enable_local_rag,
            enable_finance_data=enable_finance_data,
            enable_web_search=enable_web_search,
            enable_visualization=enable_visualization,
        )

        answer_markdown = self._build_summary(query, routed)
        blocks: List[ContentBlock] = [
            StatusIndicatorBlock(
                type="status_indicator",
                content="正在执行 capability-scoped subagents...",
            )
        ]

        for step in routed["executed_steps"]:
            blocks.append(
                ToolExecutionBlock(
                    type="tool_execution",
                    tool_name=step["tool_name"],
                    status=step["status"],
                    summary=step["summary"],
                )
            )

        finance_payload = routed["results"].get("finance-data-subagent")
        if finance_payload and finance_payload.get("objective_data"):
            blocks.append(
                ObjectiveDataBlock(
                    type="objective_data",
                    data_source="finance-data-subagent",
                    content=finance_payload["objective_data"],
                    source_label="Yahoo Finance via yfinance",
                    source_url=self._finance_source_url(finance_payload["objective_data"]),
                )
            )

        merged_evidence = self._merge_evidence(routed["results"])
        if merged_evidence:
            normalized_sources = []
            for item in merged_evidence:
                if not isinstance(item, dict):
                    continue
                source_name = str(item.get("source") or "")
                if "web" in source_name.lower():
                    normalized_sources.append(RAGEvidenceSource(**self._normalize_web_source(item)))
                else:
                    normalized_sources.append(RAGEvidenceSource(**self._normalize_rag_source(item)))
            blocks.append(RAGEvidenceBlock(type="rag_evidence", sources=normalized_sources))

        visualization = routed.get("visualization")
        visualization_block: Optional[HTMLRenderBlock] = None
        if visualization and visualization.get("html_content"):
            visualization_block = HTMLRenderBlock(
                type="html_render",
                html_content=visualization["html_content"],
                description=visualization.get("description"),
                chart_type=visualization.get("chart_type"),
                title=visualization.get("title"),
            )
            blocks.append(visualization_block)

        blocks.append(LLMSummaryBlock(type="llm_summary", content=answer_markdown))

        whitebox = WhiteboxPayload(
            execution_plan=self._build_execution_plan_view(routed),
            execution_trace=self._build_execution_trace(routed),
            reasoning=self._build_reasoning_entries(query, routed, answer_markdown),
            evidence_cards=self._build_evidence_cards(routed),
            visualization=visualization_block,
            layout_hints=self._build_layout_hints(routed),
        )

        return ChatResponse(
            message_id=str(uuid4()),
            role="assistant",
            status="completed",
            answer_markdown=answer_markdown,
            content_blocks=blocks,
            whitebox=whitebox,
        )

    async def stream_contract_events(
        self,
        query: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
        enable_local_rag: bool = True,
        enable_finance_data: bool = True,
        enable_web_search: bool = False,
        enable_visualization: bool = False,
    ) -> AsyncGenerator[str, None]:
        processing_payload = ChatResponse(
            message_id=str(uuid4()),
            role="assistant",
            status="processing",
            answer_markdown="",
            content_blocks=[StatusIndicatorBlock(type="status_indicator", content="正在规划与执行 subagents...")],
            whitebox=WhiteboxPayload(
                layout_hints=FrontendLayoutHints(
                    preferred_layout="two_column",
                    answer_panel_order=["answer", "visualization", "evidence", "trace", "debug"],
                    evidence_tabs=[],
                    default_expanded_trace_steps=[],
                )
            ),
        )
        yield f"data: {json.dumps(dump_model(processing_payload), ensure_ascii=False)}\n\n"

        completed_payload = self.build_contract_response(
            query=query,
            image_base64=image_base64,
            image_url=image_url,
            enable_local_rag=enable_local_rag,
            enable_finance_data=enable_finance_data,
            enable_web_search=enable_web_search,
            enable_visualization=enable_visualization,
        )
        yield f"data: {json.dumps(dump_model(completed_payload), ensure_ascii=False)}\n\n"


router_engine = FinanceAgent()

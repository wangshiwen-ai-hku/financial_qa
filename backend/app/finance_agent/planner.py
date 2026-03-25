"""Hybrid planner: LLM query normalization plus deterministic capability gating."""

from __future__ import annotations

import json
from typing import Optional

try:
    from langchain_core.messages import HumanMessage, SystemMessage
except Exception:  # pragma: no cover
    HumanMessage = None
    SystemMessage = None

try:
    from app.services.llm_service import get_llm
except Exception:  # pragma: no cover
    get_llm = None

from .contracts import ExecutionPlanPayload, NormalizedQueryPayload, parse_normalized_query_payload
from .prompt import CURRENT_DATE, NORMALIZER_INSTRUCTIONS
from .workflow import FeatureFlags, build_execution_plan


def _contains_any(query: str, tokens: tuple[str, ...]) -> bool:
    lowered = query.lower()
    return any(token in query for token in tokens) or any(token in lowered for token in tokens)


def _fallback_normalize_query(query: str, has_image: bool = False) -> NormalizedQueryPayload:
    intent = "mixed"
    should_use_local_rag = False
    should_use_finance_data = False
    should_use_web_search = False
    wants_causal_analysis = _contains_any(query, ("为什么", "原因", "驱动", "新闻", "发生了什么", "why"))
    wants_visualization = _contains_any(query, ("图", "图表", "可视化", "chart", "plot"))

    if has_image:
        intent = "image"
    elif _contains_any(query, ("价格", "股价", "走势", "行情", "ticker", "quote", "股票", "涨跌", "最近", "近期", "咋样", "怎么样")):
        intent = "asset_causal" if wants_causal_analysis else "asset_trend"
        should_use_finance_data = True
        should_use_web_search = wants_causal_analysis
    elif _contains_any(query, ("融资", "财报", "定义", "什么是", "业务", "历史", "情况")):
        intent = "knowledge"
        should_use_local_rag = True

    return NormalizedQueryPayload.model_validate(
        {
            "original_query": query,
            "normalized_query": query,
            "intent": intent,
            "target_entity": None,
            "ticker": None,
            "time_horizon": "7d" if _contains_any(query, ("最近", "近期", "近7天", "一周")) else None,
            "wants_causal_analysis": wants_causal_analysis,
            "wants_visualization": wants_visualization,
            "should_use_local_rag": should_use_local_rag,
            "should_use_finance_data": should_use_finance_data,
            "should_use_web_search": should_use_web_search,
            "reasoning": "fallback_normalizer",
        }
    )


def normalize_query(query: str, has_image: bool = False) -> NormalizedQueryPayload:
    """Use LLM to normalize noisy user queries into structured intent."""

    if get_llm is None or SystemMessage is None or HumanMessage is None:
        return _fallback_normalize_query(query, has_image=has_image)

    llm = get_llm(streaming=False, t=0.0, provider="gemini")
    if llm is None:
        return _fallback_normalize_query(query, has_image=has_image)

    user_input = {
        "query": query,
        "has_image": has_image,
    }
    try:
        ai_msg = llm.invoke(
            [
                SystemMessage(content=NORMALIZER_INSTRUCTIONS.format(date=CURRENT_DATE)),
                HumanMessage(content=json.dumps(user_input, ensure_ascii=False)),
            ]
        )
        content = getattr(ai_msg, "content", "") or ""
        normalized = parse_normalized_query_payload(content, original_query=query)
        if normalized.normalized_query:
            return normalized
    except Exception:  # pragma: no cover
        pass
    return _fallback_normalize_query(query, has_image=has_image)


def _build_steps(query_for_execution: str, plan) -> list[dict]:
    steps = []
    step_index = 1
    dependency_ids = []

    for subagent in plan.subagents:
        step_id = f"step_{step_index}"
        goal_map = {
            "rag-search-subagent": "retrieve local knowledge evidence and extract a grounded answer",
            "finance-data-subagent": "retrieve market data and compute structured financial metrics",
            "web-search-subagent": "retrieve public web evidence only when enabled and relevant",
            "visualize-agent": "render HTML visualization from verified finance data",
        }
        depends_on = []
        parallel_group = "group_1"
        if subagent == "visualize-agent":
            depends_on = ["step_1"] if any(s == "finance-data-subagent" for s in plan.subagents) else []
            parallel_group = "group_2"
        steps.append(
            {
                "id": step_id,
                "executor_type": "visualization" if subagent == "visualize-agent" else "subagent",
                "executor_name": subagent,
                "goal": goal_map[subagent],
                "action_input": query_for_execution,
                "depends_on": depends_on,
                "parallel_group": parallel_group,
            }
        )
        if subagent != "visualize-agent":
            dependency_ids.append(step_id)
        step_index += 1

    steps.append(
        {
            "id": f"step_{step_index}",
            "executor_type": "synthesis",
            "executor_name": "orchestrator",
            "goal": "synthesize enabled subagent evidence into the final answer",
            "action_input": query_for_execution,
            "depends_on": dependency_ids + ([f"step_{step_index-1}"] if plan.requires_visualization else []),
            "parallel_group": None,
        }
    )
    return steps


def generate_execution_plan(
    query: str,
    image_base64: Optional[str] = None,
    image_url: Optional[str] = None,
    feature_flags: Optional[FeatureFlags] = None,
) -> ExecutionPlanPayload:
    """Normalize the query with LLM, then apply deterministic gating and planning."""

    has_image = bool(image_base64 or image_url)
    normalized = normalize_query(query=query, has_image=has_image)
    flags = feature_flags or FeatureFlags()

    # Local-first override: knowledge-style company facts should always try local RAG first
    # when that capability is enabled. This does not disable other enabled evidence sources;
    # it only guarantees local retrieval is attempted and prioritized.
    if normalized.intent == "knowledge":
        normalized.should_use_local_rag = flags.local_rag
        normalized.should_use_web_search = flags.web_search or normalized.should_use_web_search

    gated_flags = FeatureFlags(
        local_rag=flags.local_rag and normalized.should_use_local_rag,
        finance_data=flags.finance_data and normalized.should_use_finance_data,
        web_search=flags.web_search and normalized.should_use_web_search,
        visualization=flags.visualization and normalized.wants_visualization,
    )

    if not any((gated_flags.local_rag, gated_flags.finance_data, gated_flags.web_search)) and not has_image:
        if normalized.intent == "knowledge":
            gated_flags = FeatureFlags(
                local_rag=flags.local_rag,
                finance_data=False,
                web_search=flags.web_search and False,
                visualization=False,
            )
        elif normalized.intent in {"asset_snapshot", "asset_trend", "asset_causal"}:
            gated_flags = FeatureFlags(
                local_rag=False,
                finance_data=flags.finance_data,
                web_search=flags.web_search and normalized.wants_causal_analysis,
                visualization=flags.visualization and normalized.wants_visualization,
            )

    plan = build_execution_plan(
        query=normalized.normalized_query,
        has_image=has_image,
        feature_flags=gated_flags,
    )

    steps = _build_steps(normalized.normalized_query, plan)
    return ExecutionPlanPayload.model_validate(
        {
            "intent": normalized.intent,
            "reasoning": f"normalizer={normalized.reasoning} | planner={' | '.join(plan.reasoning)}",
            "requires_visualization": plan.requires_visualization,
            "steps": steps,
            "synthesis_requirements": plan.synthesis_requirements,
        }
    )

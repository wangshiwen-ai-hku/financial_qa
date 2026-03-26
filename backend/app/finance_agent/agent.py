"""Capability-scoped finance agent workers and planning helpers."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel

from deepagents import create_deep_agent

from app.services.llm_service import get_llm

from .contracts import parse_execution_plan_payload, parse_visualization_payload
from .planner import generate_execution_plan, normalize_query
from .prompt import (
    CURRENT_DATE,
    FINANCE_DATA_INSTRUCTIONS,
    ORCHESTRATOR_INSTRUCTIONS,
    RAG_SEARCH_INSTRUCTIONS,
    VISUALIZE_INSTRUCTIONS,
    WEB_SEARCH_INSTRUCTIONS,
)
from .workflow import FeatureFlags

try:
    from .tools import (
        finance_api_tool,
        finance_get_daily_bars,
        finance_get_daily_price,
        finance_get_period_change,
        finance_get_quote,
        local_rag_tool,
        web_search_tool,
    )
except Exception:  # pragma: no cover
    finance_api_tool = None
    finance_get_daily_bars = None
    finance_get_daily_price = None
    finance_get_period_change = None
    finance_get_quote = None
    local_rag_tool = None
    web_search_tool = None


class RuntimeContext(BaseModel):
    query: Optional[str] = None
    image_base64: Optional[str] = None
    image_url: Optional[str] = None
    language: Optional[Literal["zh", "en"]] = None
    requested_capability: Optional[Literal["qa", "visualization"]] = None
    execution_plan_json: Optional[str] = None
    enable_local_rag: bool = True
    enable_finance_data: bool = True
    enable_web_search: bool = False
    enable_visualization: bool = False


current_date = datetime.now().strftime("%Y-%m-%d")
skill_dir = os.path.join(os.path.dirname(__file__), "skills")

orchestrator_llm = get_llm(streaming=False, t=0.0, provider="gemini")
rag_llm = get_llm(streaming=False, t=0.0, provider="volcengine")
finance_llm = get_llm(streaming=False, t=0.0, provider="volcengine")
web_llm = get_llm(streaming=False, t=0.0, provider="gemini")
visualize_llm = get_llm(streaming=False, t=0.0, provider="gemini")


rag_search_skill = {
    "name": "rag-search-subagent",
    "description": "Search the local knowledge base and return grounded local evidence only.",
    "system_prompt": RAG_SEARCH_INSTRUCTIONS.format(date=current_date),
    "tools": [tool for tool in [local_rag_tool] if tool is not None],
    "skills": [os.path.join(skill_dir, "rag_search")],
    "model": rag_llm,
}


finance_data_skill = {
    "name": "finance-data-subagent",
    "description": "Retrieve structured financial market data without web/news retrieval.",
    "system_prompt": FINANCE_DATA_INSTRUCTIONS.format(date=current_date),
    "tools": [
        tool
        for tool in [
            finance_get_quote,
            finance_get_period_change,
            finance_get_daily_price,
            finance_get_daily_bars,
            finance_api_tool,
        ]
        if tool is not None
    ],
    "skills": [os.path.join(skill_dir, "financial_search")],
    "model": finance_llm,
}


web_search_skill = {
    "name": "web-search-subagent",
    "description": "Retrieve public web/news evidence when web search is enabled.",
    "system_prompt": WEB_SEARCH_INSTRUCTIONS.format(date=current_date),
    "tools": [tool for tool in [web_search_tool] if tool is not None],
    "skills": [os.path.join(skill_dir, "web_search")],
    "model": web_llm,
}


visualize_skill = {
    "name": "visualize-agent",
    "description": "Render HTML visualization from verified structured finance data only.",
    "system_prompt": VISUALIZE_INSTRUCTIONS.format(date=current_date),
    "tools": [],
    "skills": [os.path.join(skill_dir, "visualize_skill")],
    "model": visualize_llm,
}


ALL_SUBAGENT_SKILLS = {
    "rag-search-subagent": rag_search_skill,
    "finance-data-subagent": finance_data_skill,
    "web-search-subagent": web_search_skill,
    "visualize-agent": visualize_skill,
}


def create_worker_agent(skill_spec: Dict[str, Any]):
    return create_deep_agent(
        model=skill_spec["model"],
        tools=skill_spec.get("tools", []),
        system_prompt=skill_spec["system_prompt"],
        skills=skill_spec.get("skills", []),
        context_schema=RuntimeContext,
        name=skill_spec["name"],
    )


def create_rag_search_agent():
    return create_worker_agent(rag_search_skill)


def create_finance_data_agent():
    return create_worker_agent(finance_data_skill)


def create_web_search_agent():
    return create_worker_agent(web_search_skill)


def create_visualize_agent():
    return create_worker_agent(visualize_skill)


def create_finance_agent(allowed_subagents: Optional[list[str]] = None):
    """Compatibility wrapper for old runner/debug utilities."""

    if allowed_subagents is None:
        subagents = list(ALL_SUBAGENT_SKILLS.values())
    else:
        subagents = [
            ALL_SUBAGENT_SKILLS[name]
            for name in allowed_subagents
            if name in ALL_SUBAGENT_SKILLS
        ]

    return create_deep_agent(
        model=orchestrator_llm,
        tools=[],
        system_prompt=ORCHESTRATOR_INSTRUCTIONS.format(date=CURRENT_DATE),
        subagents=subagents,
        context_schema=RuntimeContext,
    )


agent = create_finance_agent()


def plan_query(
    query: str,
    image_base64: Optional[str] = None,
    image_url: Optional[str] = None,
    feature_flags: Optional[FeatureFlags] = None,
):
    return generate_execution_plan(
        query=query,
        image_base64=image_base64,
        image_url=image_url,
        feature_flags=feature_flags,
    )


def debug_plan_query(
    query: str,
    image_base64: Optional[str] = None,
    image_url: Optional[str] = None,
    feature_flags: Optional[FeatureFlags] = None,
) -> Dict[str, Any]:
    plan = plan_query(
        query=query,
        image_base64=image_base64,
        image_url=image_url,
        feature_flags=feature_flags,
    )
    return {
        "query": query,
        "has_image": bool(image_base64 or image_url),
        "intent": plan.intent,
        "steps": [step.model_dump() for step in plan.steps],
        "reasoning": plan.reasoning,
        "requires_visualization": plan.requires_visualization,
        "synthesis_requirements": plan.synthesis_requirements,
    }


def print_debug_plan(
    query: str,
    image_base64: Optional[str] = None,
    image_url: Optional[str] = None,
    feature_flags: Optional[FeatureFlags] = None,
) -> Dict[str, Any]:
    snapshot = debug_plan_query(
        query=query,
        image_base64=image_base64,
        image_url=image_url,
        feature_flags=feature_flags,
    )
    print("=== Finance Agent Debug Plan ===")
    print(f"query: {snapshot['query']}")
    print(f"has_image: {snapshot['has_image']}")
    print(f"intent: {snapshot['intent']}")
    print(f"requires_visualization: {snapshot['requires_visualization']}")
    print(f"reasoning: {snapshot['reasoning']}")
    print("steps:")
    for step in snapshot["steps"]:
        print(
            f"- {step['id']} | {step['executor_type']} | {step['executor_name']} | "
            f"depends_on={step['depends_on']} | parallel_group={step['parallel_group']}"
        )
        print(f"  goal: {step['goal']}")
        print(f"  action_input: {step['action_input']}")
    return snapshot


def debug_normalized_query(query: str, image_base64: Optional[str] = None, image_url: Optional[str] = None) -> Dict[str, Any]:
    normalized = normalize_query(query=query, has_image=bool(image_base64 or image_url))
    return normalized.model_dump()


def parse_visualize_result(raw: str | dict) -> dict:
    return parse_visualization_payload(raw).model_dump()


__all__ = [
    "RuntimeContext",
    "agent",
    "create_finance_agent",
    "create_rag_search_agent",
    "create_finance_data_agent",
    "create_web_search_agent",
    "create_visualize_agent",
    "rag_search_skill",
    "finance_data_skill",
    "web_search_skill",
    "visualize_skill",
    "plan_query",
    "debug_plan_query",
    "print_debug_plan",
    "debug_normalized_query",
    "parse_execution_plan_payload",
    "parse_visualize_result",
]

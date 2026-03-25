"""Pure planning rules for finance agent orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal


QueryKind = Literal[
    "asset_direct",
    "asset_causal",
    "knowledge",
    "image",
    "visualization",
    "mixed",
]


ASSET_KEYWORDS = ("价格", "股价", "涨跌", "走势", "行情", "quote", "price", "ticker")
CAUSE_KEYWORDS = ("为什么", "原因", "怎么了", "发生了什么", "大跌", "大涨", "驱动")
VISUAL_KEYWORDS = ("画图", "图表", "可视化", "chart", "plot", "绘制")
KNOWLEDGE_KEYWORDS = ("什么是", "区别", "定义", "财报", "年报", "季报", "指标", "市盈率")


@dataclass(frozen=True)
class FeatureFlags:
    local_rag: bool = True
    finance_data: bool = True
    web_search: bool = False
    visualization: bool = False


@dataclass(frozen=True)
class ExecutionPlan:
    query_kind: QueryKind
    subagents: List[str] = field(default_factory=list)
    reasoning: List[str] = field(default_factory=list)
    requires_visualization: bool = False
    synthesis_requirements: List[str] = field(default_factory=list)


def classify_query(query: str, has_image: bool = False) -> QueryKind:
    """Classify the query for deterministic orchestration."""

    if has_image:
        return "image"

    lowered = query.lower()

    if any(token in query for token in VISUAL_KEYWORDS) or any(token in lowered for token in VISUAL_KEYWORDS):
        return "visualization"

    has_asset = any(token in query for token in ASSET_KEYWORDS) or any(token in lowered for token in ASSET_KEYWORDS)
    has_cause = any(token in query for token in CAUSE_KEYWORDS) or any(token in lowered for token in CAUSE_KEYWORDS)
    has_knowledge = any(token in query for token in KNOWLEDGE_KEYWORDS) or any(token in lowered for token in KNOWLEDGE_KEYWORDS)

    if has_asset and has_cause:
        return "asset_causal"
    if has_cause and not has_knowledge:
        return "asset_causal"
    if has_asset:
        return "asset_direct"
    if has_knowledge:
        return "knowledge"
    return "mixed"


def build_execution_plan(
    query: str,
    has_image: bool = False,
    feature_flags: FeatureFlags | None = None,
) -> ExecutionPlan:
    """Build a deterministic plan.

    Orchestrator responsibilities:
    - no direct retrieval tools
    - delegates to capability-scoped subagents
    """

    flags = feature_flags or FeatureFlags()
    kind = classify_query(query, has_image=has_image)
    wants_visual = flags.visualization and (
        any(token in query for token in VISUAL_KEYWORDS)
        or any(token in query.lower() for token in VISUAL_KEYWORDS)
    )

    synthesis_requirements = [
        "区分客观数据与分析结论",
        "保留证据来源",
    ]

    if kind == "image":
        return ExecutionPlan(
            query_kind=kind,
            subagents=[],
            reasoning=[
                "detected image input, so image analysis must run first",
                "asset or knowledge retrieval is deferred unless explicitly requested",
            ],
            synthesis_requirements=synthesis_requirements,
        )
    if kind == "knowledge":
        subagents = []
        reasoning = ["detected knowledge intent"]
        if flags.local_rag:
            subagents.append("rag-search-subagent")
            reasoning.append("local knowledge is enabled and should be preferred first")
        if flags.web_search:
            subagents.append("web-search-subagent")
            reasoning.append("web search is enabled and can provide supplemental public evidence")
        return ExecutionPlan(
            query_kind=kind,
            subagents=subagents,
            reasoning=reasoning,
            synthesis_requirements=synthesis_requirements + ["若本地证据存在，优先使用本地证据回答；联网证据仅作补充"],
        )

    if kind == "asset_direct":
        subagents = []
        reasoning = ["detected asset-question intent"]
        if flags.finance_data:
            subagents.append("finance-data-subagent")
            reasoning.append("finance data capability is enabled")
        if wants_visual and flags.finance_data:
            subagents.append("visualize-agent")
            reasoning.append("visualization is enabled and explicitly requested")
        return ExecutionPlan(
            query_kind=kind,
            subagents=subagents,
            reasoning=reasoning,
            requires_visualization=wants_visual and flags.finance_data,
            synthesis_requirements=synthesis_requirements + ["优先总结价格走势与区间涨跌数据"],
        )

    if kind == "asset_causal":
        subagents = []
        reasoning = ["detected asset causal intent"]
        if flags.finance_data:
            subagents.append("finance-data-subagent")
            reasoning.append("finance data should confirm whether a move happened")
        if flags.web_search:
            subagents.append("web-search-subagent")
            reasoning.append("web search is enabled for event evidence")
        if wants_visual and flags.finance_data:
            subagents.append("visualize-agent")
            reasoning.append("visualization is enabled and explicitly requested")
        return ExecutionPlan(
            query_kind=kind,
            subagents=subagents,
            reasoning=reasoning,
            requires_visualization=wants_visual and flags.finance_data,
            synthesis_requirements=synthesis_requirements + ["区分行情确认与原因证据"],
        )

    if kind == "visualization":
        subagents = []
        reasoning = ["detected visualization intent"]
        if flags.finance_data:
            subagents.append("finance-data-subagent")
            reasoning.append("visualization requires structured finance data first")
        if flags.visualization and flags.finance_data:
            subagents.append("visualize-agent")
            reasoning.append("visualization capability is enabled")
        return ExecutionPlan(
            query_kind=kind,
            subagents=subagents,
            reasoning=reasoning,
            requires_visualization=flags.visualization and flags.finance_data,
            synthesis_requirements=synthesis_requirements + ["若生成图表，图表必须基于已验证数据"],
        )

    return ExecutionPlan(
        query_kind=kind,
        subagents=[
            name
            for name, enabled in (
                ("rag-search-subagent", flags.local_rag),
                ("finance-data-subagent", flags.finance_data),
                ("web-search-subagent", flags.web_search),
                ("visualize-agent", wants_visual and flags.finance_data),
            )
            if enabled
        ],
        reasoning=[
            "query is mixed or ambiguous",
            "run enabled capability-scoped subagents and let synthesis reconcile the evidence",
        ],
        requires_visualization=wants_visual and flags.finance_data,
        synthesis_requirements=synthesis_requirements,
    )

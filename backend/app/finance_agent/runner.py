"""Deepagents graph runner with terminal trace for finance_agent.

This is the local entrypoint for validating the full orchestration loop before
integrating with ``agent_service``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.finance_agent.agent import create_finance_agent, plan_query
    from app.finance_agent.contracts import parse_orchestrator_payload
    from app.finance_agent.workflow import FeatureFlags
else:
    from .agent import create_finance_agent, plan_query
    from .contracts import parse_orchestrator_payload
    from .workflow import FeatureFlags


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


def _print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def _print_model_update(node_name: str, payload: dict[str, Any]) -> None:
    messages = payload.get("messages", [])
    if not messages:
        return

    # Handle LangGraph Overwrite/Wrapped updates
    if not isinstance(messages, list):
        messages = getattr(messages, "value", messages)

    if not isinstance(messages, list) or not messages:
        return

    message = messages[-1]
    content = _safe_content_text(message).strip()
    tool_calls = getattr(message, "tool_calls", []) or []
    model_name = getattr(message, "response_metadata", {}).get("model_name")

    label = f"{node_name}"
    if model_name:
        label += f" | model={model_name}"

    _print_header(label)
    if tool_calls:
        print("tool_calls:")
        for call in tool_calls:
            print(f"- {call.get('name')}: {json.dumps(call.get('args', {}), ensure_ascii=False)}")
    if content:
        print("content:")
        print(content)


def _print_tool_update(node_name: str, payload: dict[str, Any]) -> None:
    messages = payload.get("messages", [])
    if not messages:
        return

    if not isinstance(messages, list):
        messages = getattr(messages, "value", messages)

    if not isinstance(messages, list) or not messages:
        return

    message = messages[-1]
    content = _safe_content_text(message).strip()
    _print_header(f"{node_name} | tool_result")
    if content:
        print(content)
    else:
        print(str(message))


def stream_with_trace(
    query: str,
    enable_local_rag: bool = True,
    enable_finance_data: bool = True,
    enable_web_search: bool = False,
    enable_visualization: bool = False,
) -> dict[str, Any]:
    """Invoke the real deepagents graph and print a detailed terminal trace."""

    agent = create_finance_agent()
    # if agent is None:
    #     raise RuntimeError(
    #         "finance agent graph is unavailable. Ensure deepagents, langchain dependencies, "
    #         "tools, and LLM configuration are installed in the active Python environment."
    #     )

    feature_flags = FeatureFlags(
        local_rag=enable_local_rag,
        finance_data=enable_finance_data,
        web_search=enable_web_search,
        visualization=enable_visualization,
    )

    execution_plan = plan_query(query, feature_flags=feature_flags)
    final_update: dict[str, Any] | None = None
    final_text: str | None = None
    _print_header("INPUT")
    print(query)
    _print_header("FEATURE FLAGS")
    print(
        json.dumps(
            {
                "enable_local_rag": enable_local_rag,
                "enable_finance_data": enable_finance_data,
                "enable_web_search": enable_web_search,
                "enable_visualization": enable_visualization,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    _print_header("EXECUTION PLAN")
    print(json.dumps(execution_plan.model_dump(), ensure_ascii=False, indent=2))

    execution_plan_json = json.dumps(execution_plan.model_dump(), ensure_ascii=False)
    execution_message = (
        "User query:\n"
        f"{query}\n\n"
        "Validated execution plan:\n"
        f"{execution_plan_json}\n\n"
        "Follow this plan unless a step is impossible, and record any deviation in tool_trace."
    )

    for update in agent.stream(
        {"messages": [{"role": "user", "content": execution_message}]},
        context={
            "query": query,
            "execution_plan_json": execution_plan_json,
            "enable_local_rag": enable_local_rag,
            "enable_finance_data": enable_finance_data,
            "enable_web_search": enable_web_search,
            "enable_visualization": enable_visualization,
        },
        subgraphs=True,
        stream_mode="updates",
    ):
        final_update = update[1]
        for node_name, payload in update[1].items():
            if node_name == "model":
                _print_model_update(node_name, payload)
            elif node_name == "tools":
                _print_tool_update(node_name, payload)
            else:
                if isinstance(payload, dict) and "messages" in payload:
                    _print_model_update(node_name, payload)

            if isinstance(payload, dict) and "messages" in payload:
                messages = payload.get("messages", [])
                if not isinstance(messages, list):
                    messages = getattr(messages, "value", messages)
                if isinstance(messages, list) and messages:
                    candidate_text = _safe_content_text(messages[-1]).strip()
                    if candidate_text:
                        final_text = candidate_text

    if final_update is None:
        raise RuntimeError("agent produced no updates")
    if final_text is None:
        raise RuntimeError("agent stream ended without a final message")

    _print_header("FINAL RAW OUTPUT")
    print(final_text)

    parsed = parse_orchestrator_payload(final_text)

    _print_header("PARSED WHITEBOX OUTPUT")
    print(json.dumps(parsed.model_dump(), ensure_ascii=False, indent=2))

    return parsed.model_dump()


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run finance_agent deepagents graph with full terminal trace.")
    parser.add_argument("query", help="The user query to run through the finance agent.")
    parser.add_argument("--disable-local-rag", action="store_true", help="Disable local RAG subagent.")
    parser.add_argument("--disable-finance-data", action="store_true", help="Disable finance data subagent.")
    parser.add_argument("--enable-web-search", action="store_true", help="Enable web search subagent.")
    parser.add_argument("--enable-visualization", action="store_true", help="Enable visualization subagent.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    stream_with_trace(
        args.query,
        enable_local_rag=not args.disable_local_rag,
        enable_finance_data=not args.disable_finance_data,
        enable_web_search=args.enable_web_search,
        enable_visualization=args.enable_visualization,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

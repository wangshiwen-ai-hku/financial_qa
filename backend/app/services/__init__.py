"""Lazy service exports.

Keep the public name ``router_engine`` for compatibility without importing the
full router stack during unrelated module imports.
"""

from __future__ import annotations


def __getattr__(name: str):
    if name == "router_engine":
        from app.services.agent_service import router_engine

        return router_engine
    raise AttributeError(name)


__all__ = ["router_engine"]

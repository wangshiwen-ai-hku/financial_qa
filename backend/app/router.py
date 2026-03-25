"""兼容导出层。

说明：原有 router.py 已拆分到 schemas/ + services/ + tools/。
该文件仅用于保持历史导入路径兼容。
"""

from app.finance_agent.schema import ChatRequest, ChatResponse
from app.services.agent_service import FinanceAgent, router_engine

__all__ = ["ChatRequest", "ChatResponse", "FinanceAgent", "router_engine"]

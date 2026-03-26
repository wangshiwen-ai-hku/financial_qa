"""FastAPI 后端入口。

职责：
1) 加载环境变量（dotenv）。
2) 配置 CORS，支持前端跨域。
3) 暴露 /api/chat 接口：
   - 非流式：返回最终回答 + whitebox contract。
   - 流式：返回 SSE 事件流。
4) 暴露 /api/chat/plan 接口：
   - 仅返回 planner 结果，便于前端联调白盒视图。
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

# 启动时加载 .env（例如 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL）
load_dotenv()

from app.finance_agent.schema import ChatRequest, ChatResponse
from app.services.agent_service import router_engine

app = FastAPI(
    title="Financial Asset QA Backend",
    version="2.0.0",
    description=(
        "Evidence-first financial QA backend with multi-tool agent orchestration, "
        "image understanding, and comprehensive analysis."
    ),
)

# CORS 允许前端跨域访问。
# 通过 CORS_ALLOW_ORIGINS 配置，多个域名用逗号分隔。
# 未配置时默认 '*'，便于本地联调。
origins = [o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """健康检查接口。"""

    return {"status": "ok", "version": "2.0.0"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """统一聊天入口（v3: answer + whitebox contract）。

    路由说明：
    - req.stream=False：同步返回一次性 JSON。
    - req.stream=True：返回 SSE 事件流。
    - 响应主体包含：
      - answer_markdown：最终回答
      - whitebox.execution_plan：规划结果
      - whitebox.execution_trace：执行时间线
      - whitebox.evidence_cards：前端证据卡片数据
      - whitebox.reasoning：结构化 reasoning / trace 数据
    - content_blocks 保留用于向后兼容旧前端。
    """

    if req.stream:
        return StreamingResponse(
            router_engine.stream_contract_events(
                req.query,
                request_id=req.request_id,
                conversation_history=[dump.model_dump() if hasattr(dump, "model_dump") else dump.dict() for dump in req.conversation_history],
                image_base64=req.image_base64,
                image_url=req.image_url,
                enable_local_rag=req.enable_local_rag,
                enable_finance_data=req.enable_finance_data,
                enable_web_search=req.enable_web_search,
                enable_visualization=req.enable_visualization,
                thinking_mode=req.thinking_mode,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    return router_engine.build_contract_response(
        req.query,
        request_id=req.request_id,
        conversation_history=[dump.model_dump() if hasattr(dump, "model_dump") else dump.dict() for dump in req.conversation_history],
        image_base64=req.image_base64,
        image_url=req.image_url,
        enable_local_rag=req.enable_local_rag,
        enable_finance_data=req.enable_finance_data,
        enable_web_search=req.enable_web_search,
        enable_visualization=req.enable_visualization,
        thinking_mode=req.thinking_mode,
    )


@app.post("/api/chat/plan")
async def chat_plan(req: ChatRequest):
    """仅返回规划结果，供前端在执行前调试 whitebox plan 视图。"""

    execution_plan = router_engine.preview_plan(
        req.query,
        image_base64=req.image_base64,
        image_url=req.image_url,
        enable_local_rag=req.enable_local_rag,
        enable_finance_data=req.enable_finance_data,
        enable_web_search=req.enable_web_search,
        enable_visualization=req.enable_visualization,
    )
    return {
        "query": req.query,
        "execution_plan": execution_plan,
    }

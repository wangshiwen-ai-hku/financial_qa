"""FastAPI 后端入口。

职责：
1) 加载环境变量（dotenv）。
2) 配置 CORS，支持前端跨域。
3) 暴露 /api/chat 接口：
   - 非流式：返回结构化 JSON Contract。
   - 流式：预留 SSE StreamingResponse 结构。
   - 支持图片多模态输入。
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
    """统一聊天入口（v2: 支持图片多模态 + 多工具编排）。

    路由说明：
    - req.stream=False：同步返回一次性 JSON（符合 README 契约）。
    - req.stream=True：返回 SSE 事件流。
    - req.image_base64 / req.image_url：可选图片输入，触发图片分析。
    """

    if req.stream:
        return StreamingResponse(
            router_engine.stream_contract_events(
                req.query,
                image_base64=req.image_base64,
                image_url=req.image_url,
                enable_local_rag=req.enable_local_rag,
                enable_finance_data=req.enable_finance_data,
                enable_web_search=req.enable_web_search,
                enable_visualization=req.enable_visualization,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    return router_engine.build_contract_response(
        req.query,
        image_base64=req.image_base64,
        image_url=req.image_url,
        enable_local_rag=req.enable_local_rag,
        enable_finance_data=req.enable_finance_data,
        enable_web_search=req.enable_web_search,
        enable_visualization=req.enable_visualization,
    )

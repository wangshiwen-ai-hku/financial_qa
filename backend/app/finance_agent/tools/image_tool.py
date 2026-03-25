"""Image_Analysis_Tool: 金融图表/图片多模态分析工具。

借助 Gemini / GPT-4o 等多模态 LLM 解读用户上传的金融相关图片，
包括 K线图、财务报表截图、趋势图、新闻截图等。

返回结构与 RAG/Web 对齐，方便前端统一渲染。
"""

from __future__ import annotations

import base64
import os
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field


class ImageAnalysisInput(BaseModel):
    """Image_Analysis_Tool 输入参数。"""

    query: str = Field(
        ...,
        description="用户关于图片的问题，例如'这张K线图说明了什么趋势？'",
    )
    image_base64: Optional[str] = Field(
        default=None,
        description="Base64 编码的图片数据（不含 data:image/... 前缀）。",
    )
    image_url: Optional[str] = Field(
        default=None,
        description="图片的 URL 地址。",
    )


def _log(msg: str) -> None:
    """白盒日志。"""
    print(f"[ImageTool] {msg}")


def _detect_mime_type(b64_data: str) -> str:
    """从 base64 头部魔数推断 MIME 类型。"""
    try:
        header = base64.b64decode(b64_data[:32])
        if header[:8] == b"\x89PNG\r\n\x1a\n":
            return "image/png"
        if header[:2] == b"\xff\xd8":
            return "image/jpeg"
        if header[:4] == b"GIF8":
            return "image/gif"
        if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            return "image/webp"
    except Exception:
        pass
    return "image/png"  # 默认 PNG


def _build_vision_messages(
    query: str,
    image_base64: Optional[str] = None,
    image_url: Optional[str] = None,
) -> List:
    """构建多模态消息列表（兼容 OpenAI Vision API 格式）。"""

    system_msg = SystemMessage(
        content=(
            "你是一位专业的金融分析师，擅长解读各类金融图表和报表图片。\n"
            "请基于图片内容进行专业、客观的分析。\n\n"
            "分析规则：\n"
            "1. 识别图片类型（K线图、柱状图、折线图、财报表格、新闻截图等）。\n"
            "2. 提取图中的关键数据点（价格、日期、成交量、指标值等）。\n"
            "3. 描述趋势和模式（上涨、下跌、震荡、突破、支撑/阻力位等）。\n"
            "4. 如果是财报/表格截图，提取关键财务指标并对比。\n"
            "5. 结合用户的问题给出有理有据的分析。\n"
            "6. 指出图中值得关注的异常或重点区域。\n"
            "7. 不要预测未来走势，只基于图片中的客观事实分析。\n"
        )
    )

    # 构建 user message 的 content 列表
    content_parts: List[Dict[str, Any]] = [
        {"type": "text", "text": query},
    ]

    if image_base64:
        # 清理前缀（如 data:image/png;base64, ）
        clean_b64 = re.sub(r"^data:image/[^;]+;base64,", "", image_base64)
        mime_type = _detect_mime_type(clean_b64)
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{clean_b64}",
                },
            }
        )
    elif image_url:
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": image_url},
            }
        )

    human_msg = HumanMessage(content=content_parts)
    return [system_msg, human_msg]


@tool(
    "Image_Analysis_Tool",
    args_schema=ImageAnalysisInput,
    return_direct=False,
)
def image_analysis_tool(
    query: str,
    image_base64: Optional[str] = None,
    image_url: Optional[str] = None,
) -> Dict[str, Any]:
    """用于解读用户上传的金融相关图片（K线图、财报截图、趋势图等）。

    排他边界：
    - 只处理图片内容分析。
    - 需要用户提供图片（base64 或 URL）。
    - 不替代行情 API 或 RAG 知识检索。
    """

    if not image_base64 and not image_url:
        return {
            "analysis": "未提供图片数据，无法进行图片分析。请上传图片或提供图片URL。",
            "sources": [
                {
                    "title": "图片分析",
                    "snippet": "未提供图片，无法分析。",
                    "source": "Image Analysis",
                }
            ],
        }

    _log(f"开始分析图片，query={query}")
    _log(f"image_base64={'provided' if image_base64 else 'N/A'}, image_url={image_url or 'N/A'}")

    try:
        from app.services.llm_service import get_multimodal_llm

        llm = get_multimodal_llm(streaming=False)
        if llm is None:
            return {
                "analysis": "多模态 LLM 不可用，无法分析图片。请配置 GEMINI_API_KEY 或支持 Vision 的模型。",
                "sources": [
                    {
                        "title": "图片分析失败",
                        "snippet": "多模态 LLM 不可用。",
                        "source": "Image Analysis",
                    }
                ],
            }

        messages = _build_vision_messages(
            query=query,
            image_base64=image_base64,
            image_url=image_url,
        )

        ai_msg = llm.invoke(messages)
        analysis = (ai_msg.content or "").strip() if hasattr(ai_msg, "content") else ""

        if not analysis:
            analysis = "图片分析完成，但未能生成有效结论。"

        _log(f"图片分析完成，结果长度={len(analysis)}")

        return {
            "analysis": analysis,
            "sources": [
                {
                    "title": "图片分析结果",
                    "snippet": analysis[:500] if len(analysis) > 500 else analysis,
                    "url": image_url,
                    "source": "Image Analysis (Multimodal LLM)",
                }
            ],
        }
    except Exception as exc:
        _log(f"图片分析失败: {exc}")
        return {
            "analysis": f"图片分析失败：{exc}",
            "sources": [
                {
                    "title": "图片分析失败",
                    "snippet": f"分析过程中出现错误: {exc}",
                    "source": "Image Analysis",
                }
            ],
            "error": str(exc),
        }

"""三层漏斗路由服务 v2.0 —— 多工具 Agent 编排 + 图片多模态 + 证据融合。

核心升级：
1. L3 从「排他单工具」升级为「Agent 多工具编排」
2. 支持图片输入的多模态问答
3. 多工具结果融合后统一做综合分析
4. LLM 总结 prompt 增强，要求多源交叉验证
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage

from app.finance_agent.schema import (
    ChatResponse,
    ContentBlock,
    ImageAnalysisBlock,
    LLMSummaryBlock,
    ObjectiveDataBlock,
    RAGEvidenceBlock,
    RAGEvidenceSource,
    StatusIndicatorBlock,
    ToolExecutionBlock,
    dump_model,
)
from app.services.llm_service import get_multimodal_llm, init_llm
from app.finance_agent.tools import finance_api_tool, image_analysis_tool, local_rag_tool, web_search_tool


def _log(msg: str) -> None:
    """白盒日志。"""
    print(f"[Router] {msg}")


class ThreeLayerFunnelRouter:
    """后端核心路由引擎 v2.0。

    分发流程：
    1) Level 1 正则拦截 URL。
    2) Level 2 关键词语义路由（mock）。
    3) Level 3 LLM Agent 多工具编排（核心升级）。

    新增能力：
    - 图片多模态分析
    - 多工具联合调用
    - 证据融合与综合分析
    """

    URL_REGEX = re.compile(r"https?://\\S+", re.IGNORECASE)

    MARKET_KEYWORDS = ["价格", "涨跌", "市值", "成交量", "quote", "price", "行情", "ticker", "股价"]
    RAG_KEYWORDS = ["什么", "财报", "年报", "解释", "定义", "为什么", "风险", "业务"]

    # 需要多工具综合的模式关键词
    COMPOUND_KEYWORDS = [
        "走势", "趋势", "分析", "综合", "为什么涨", "为什么跌", "看法",
        "近期", "最近", "怎么了", "怎么样", "如何", "影响",
        "前景", "研判", "评价", "比较", "对比",
    ]

    def __init__(self) -> None:
        self.tools = [finance_api_tool, local_rag_tool, web_search_tool, image_analysis_tool]
        self.model = init_llm()

    # ──────────────────────────────────────────────────────────
    # Level 1 & 2: 保留原有快速路由
    # ──────────────────────────────────────────────────────────

    def level1_rule_intercept(self, query: str) -> Optional[str]:
        """L1: 命中 URL 则强制走网页检索。"""
        if self.URL_REGEX.search(query):
            return "requires_web_scraper"
        return None

    def level2_semantic_route_mock(self, query: str) -> str:
        """L2: 轻量关键词路由。"""
        lowered = query.lower()
        if any(k.lower() in lowered for k in self.MARKET_KEYWORDS):
            return "market_api"
        if any(k.lower() in lowered for k in self.RAG_KEYWORDS):
            return "local_rag"
        return "local_rag"

    # ──────────────────────────────────────────────────────────
    # 意图分析：判断是否需要多工具 / 图片分析
    # ──────────────────────────────────────────────────────────

    def _is_compound_query(self, query: str) -> bool:
        """判断是否为综合性查询，需要多工具协作。"""
        return any(kw in query for kw in self.COMPOUND_KEYWORDS)

    def _has_image(
        self,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
    ) -> bool:
        """判断请求是否包含图片。"""
        return bool(image_base64 or image_url)

    # ──────────────────────────────────────────────────────────
    # Level 3: Agent 多工具编排（核心升级）
    # ──────────────────────────────────────────────────────────

    def _plan_tool_calls(
        self,
        query: str,
        level1_tag: Optional[str],
        level2_intent: str,
        has_image: bool,
    ) -> List[str]:
        """智能工具编排：基于意图分析决定调用哪些工具。

        策略：
        1. 有图片 → 必调 Image_Analysis_Tool
        2. URL → 必调 Web_Search_Tool
        3. 行情关键词 + 综合分析 → Finance_API_Tool + Web_Search_Tool
        4. 综合查询 → 多工具联合
        5. 简单查询 → 使用 LLM Function Calling 单工具
        """

        planned_tools: List[str] = []

        # 规则 1: 图片分析
        if has_image:
            planned_tools.append("Image_Analysis_Tool")

        # 规则 2: URL 强制 Web 检索
        if level1_tag == "requires_web_scraper":
            if "Web_Search_Tool" not in planned_tools:
                planned_tools.append("Web_Search_Tool")
            return planned_tools

        # 规则 3: 综合性查询 → 多工具
        is_compound = self._is_compound_query(query)
        if is_compound:
            _log(f"检测到综合性查询，启用多工具编排: query={query}")

            if level2_intent == "market_api":
                # 行情 + 新闻 + 可选RAG
                planned_tools.extend(["Finance_API_Tool", "Web_Search_Tool"])
            else:
                # RAG + Web 双路补充
                planned_tools.extend(["Local_RAG_Tool", "Web_Search_Tool"])

            # 去重
            return list(dict.fromkeys(planned_tools))

        # 规则 4: 使用 LLM 决策（回退为单工具模式）
        if not planned_tools:
            single = self._llm_select_single_tool(query, level2_intent)
            planned_tools.append(single)

        return list(dict.fromkeys(planned_tools))

    def _llm_select_single_tool(self, query: str, level2_intent: str) -> str:
        """LLM Function Calling 选择单一最佳工具。"""

        if self.model is None:
            return "Finance_API_Tool" if level2_intent == "market_api" else "Local_RAG_Tool"

        now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        system_prompt = (
            "你是金融问答系统的工具路由器。"
            f"当前系统时间：{now_text}。"
            "你必须且只能选择一个工具：Finance_API_Tool / Local_RAG_Tool / Web_Search_Tool。"
            "选择标准：\n"
            "1) 实时价格/涨跌/行情 -> Finance_API_Tool。\n"
            "2) 本地知识解释/财报/公司信息 -> Local_RAG_Tool。\n"
            "3) URL/网页新闻/实时事件 -> Web_Search_Tool。\n"
        )

        # 只绑定3个主要工具（排除 Image_Analysis_Tool，图片由规则控制）
        non_image_tools = [finance_api_tool, local_rag_tool, web_search_tool]
        bound = self.model.bind_tools(non_image_tools)

        try:
            ai_msg = bound.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=query),
            ])
            if ai_msg.tool_calls:
                return ai_msg.tool_calls[0]["name"]
        except Exception as exc:
            _log(f"LLM tool selection failed: {exc}")

        return "Finance_API_Tool" if level2_intent == "market_api" else "Local_RAG_Tool"

    # ──────────────────────────────────────────────────────────
    # 工具执行
    # ──────────────────────────────────────────────────────────

    def _execute_tool(
        self,
        tool_name: str,
        query: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """执行指定工具，返回 (result, status)。"""

        try:
            if tool_name == "Finance_API_Tool":
                result = finance_api_tool.invoke({"query": query})
            elif tool_name == "Web_Search_Tool":
                result = web_search_tool.invoke({"query": query, "max_results": 5})
            elif tool_name == "Image_Analysis_Tool":
                result = image_analysis_tool.invoke({
                    "query": query,
                    "image_base64": image_base64,
                    "image_url": image_url,
                })
            else:
                result = local_rag_tool.invoke({"query": query})

            normalized = self._normalize_tool_result(result)
            _log(f"工具 {tool_name} 执行成功")
            return normalized, "success"
        except Exception as exc:
            _log(f"工具 {tool_name} 执行失败: {exc}")
            return {"error": str(exc), "sources": []}, "failed"

    def _execute_multi_tools(
        self,
        tools: List[str],
        query: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """依次执行多个工具，收集所有结果。

        返回列表，每项包含：
        - tool_name: 工具名
        - result: 工具结果
        - status: success / failed
        """

        results = []
        for tool_name in tools:
            result, status = self._execute_tool(
                tool_name, query,
                image_base64=image_base64,
                image_url=image_url,
            )
            results.append({
                "tool_name": tool_name,
                "result": result,
                "status": status,
            })
        return results

    # ──────────────────────────────────────────────────────────
    # 结果标准化（保留原有逻辑）
    # ──────────────────────────────────────────────────────────

    def _safe_json_loads(self, value: str) -> Optional[Any]:
        try:
            return json.loads(value)
        except Exception:
            return None

    def _normalize_tool_result(self, tool_result: Any) -> Dict[str, Any]:
        """统一工具输出结构。"""

        if isinstance(tool_result, dict):
            for key in ("output", "result", "data"):
                nested = tool_result.get(key)
                if isinstance(nested, dict):
                    merged = dict(nested)
                    if "sources" not in merged and isinstance(tool_result.get("sources"), list):
                        merged["sources"] = tool_result["sources"]
                    return merged
                if isinstance(nested, str):
                    parsed = self._safe_json_loads(nested)
                    if isinstance(parsed, dict):
                        return parsed
            return tool_result

        if isinstance(tool_result, str):
            parsed = self._safe_json_loads(tool_result)
            if isinstance(parsed, dict):
                return parsed
            return {
                "sources": [
                    {
                        "title": "Tool Raw Output",
                        "snippet": tool_result,
                        "source": "Tool",
                    }
                ]
            }

        return {"raw_tool_result": str(tool_result)}

    def _extract_sources(self, normalized_tool_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """从工具结果中提取 sources 列表。"""
        raw_sources = normalized_tool_result.get("sources", [])
        if isinstance(raw_sources, list):
            return [s for s in raw_sources if isinstance(s, dict)]
        return []

    # ──────────────────────────────────────────────────────────
    # 证据融合（核心新增）
    # ──────────────────────────────────────────────────────────

    def _fuse_evidence(
        self,
        multi_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """将多个工具的结果融合为统一的证据集。

        策略：
        1. Finance API 数据 → objective_data
        2. RAG/Web sources → 合并为统一 sources 列表
        3. Image analysis → 独立保留
        4. 所有来源标注出处
        """

        fused = {
            "finance_data": None,
            "merged_sources": [],
            "image_analysis": None,
            "tools_used": [],
        }

        for item in multi_results:
            tool_name = item["tool_name"]
            result = item["result"]
            status = item["status"]

            if status != "success":
                fused["tools_used"].append({"tool": tool_name, "status": "failed"})
                continue

            fused["tools_used"].append({"tool": tool_name, "status": "success"})

            if tool_name == "Finance_API_Tool":
                fused["finance_data"] = result

            elif tool_name == "Image_Analysis_Tool":
                fused["image_analysis"] = result.get("analysis", "")
                # 同时将图片分析结果加入 sources
                img_sources = self._extract_sources(result)
                for s in img_sources:
                    s["source"] = "Image Analysis"
                fused["merged_sources"].extend(img_sources)

            else:
                # RAG / Web sources
                sources = self._extract_sources(result)
                source_label = "Local RAG" if tool_name == "Local_RAG_Tool" else "Web Search"
                for s in sources:
                    if not s.get("source"):
                        s["source"] = source_label
                fused["merged_sources"].extend(sources)

        return fused

    # ──────────────────────────────────────────────────────────
    # 综合 LLM 总结（增强版）
    # ──────────────────────────────────────────────────────────

    def _generate_llm_summary(
        self,
        query: str,
        fused_evidence: Dict[str, Any],
        tools_used: List[str],
    ) -> str:
        """增强版 LLM 总结：基于多工具融合证据生成综合分析。"""

        if self.model is None:
            return self._fallback_summary(fused_evidence)

        now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 构建工具来源说明
        tools_desc = "、".join(tools_used) if tools_used else "无"

        system_prompt = (
            '你是一个极其严谨的专业金融分析师。\n'
            '你正在基于多个数据源的检索结果来回答用户的问题。\n'
            f'当前系统时间：{now_text}。\n'
            f'使用的数据工具：{tools_desc}。\n\n'
            '【综合分析规则 - 必须严格遵守】：\n'
            '1. 多源交叉验证：当多个工具返回了结果时，你必须综合所有来源进行分析，'
            '不得只看单一来源。\n'
            '2. 数据优先原则：优先引用客观数据（如行情API的价格/涨跌幅），'
            '然后用RAG/Web的信息做补充解释。\n'
            '3. 来源标注：在回答中明确标注关键信息的来源'
            '（如"根据行情数据"、"根据知识库资料"、"根据近期新闻"）。\n'
            '4. 时间线完整性：当问题涉及特定事件时，按时间顺序逐一列举。\n'
            '5. 聚合严谨性：对"最高/最低/合计/历次"等聚合问题，'
            '先列出所有数据点再得出结论。\n'
            '6. 图片分析：如果有图片分析结果，将其作为重要证据纳入综合分析。\n'
            '7. 区分事实与推断：明确标注哪些是客观事实，哪些是基于数据的推断。\n'
            '8. 不足说明：如果数据不足以完整回答，请明确指出缺失部分。\n'
            '9. 禁止预测：不要预测未来走势，只基于已有数据分析。\n'
            '10. 结构化输出：使用清晰的分点或分段来组织回答。\n'
        )

        # 构建证据文本
        evidence_parts = []

        # Finance API 数据
        finance_data = fused_evidence.get("finance_data")
        if finance_data:
            evidence_parts.append(
                f"【行情数据（Finance API）】\n"
                f"{json.dumps(finance_data, ensure_ascii=False, indent=2)}"
            )

        # 图片分析
        img_analysis = fused_evidence.get("image_analysis")
        if img_analysis:
            evidence_parts.append(
                f"【图片分析结果】\n{img_analysis}"
            )

        # 知识库 + Web 文本
        merged_sources = fused_evidence.get("merged_sources", [])
        if merged_sources:
            sources_text = ""
            for idx, s in enumerate(merged_sources, 1):
                source_label = s.get("source", "Unknown")
                title = s.get("title", "")
                snippet = s.get("snippet", "")
                url = s.get("url", "")
                sources_text += (
                    f"\n--- 证据 #{idx} [{source_label}] ---\n"
                    f"标题: {title}\n"
                    f"内容: {snippet}\n"
                )
                if url:
                    sources_text += f"URL: {url}\n"
            evidence_parts.append(f"【检索证据】{sources_text}")

        evidence_text = "\n\n".join(evidence_parts) if evidence_parts else "无可用证据。"

        user_prompt = (
            f"用户问题：{query}\n\n"
            f"以下是从 {len(tools_used)} 个工具收集到的全部证据：\n\n"
            f"{evidence_text}\n\n"
            "请综合以上所有证据，给出全面、专业、有据可依的分析回答。"
        )

        try:
            ai_msg = self.model.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])
            summary = (ai_msg.content or "").strip() if hasattr(ai_msg, "content") else ""
            if summary:
                return summary
            return "已完成多源数据检索，但总结结果为空，请参考上方证据块。"
        except Exception as exc:
            _log(f"LLM summary failed: {exc}")
            return f"已完成数据检索，但总结阶段出现异常：{exc}"

    def _fallback_summary(self, fused_evidence: Dict[str, Any]) -> str:
        """LLM 不可用时的安全降级总结。"""

        parts = []

        finance_data = fused_evidence.get("finance_data")
        if finance_data:
            symbol = finance_data.get("symbol")
            price = finance_data.get("price")
            pct = finance_data.get("percent_change")
            currency = finance_data.get("currency", "")
            if symbol and price is not None:
                parts.append(
                    f"{symbol} 当前价格约为 {price} {currency}，"
                    f"今日涨跌幅约 {pct}%（基于 Market API 数据）。"
                )

        img_analysis = fused_evidence.get("image_analysis")
        if img_analysis:
            parts.append(f"图片分析：{img_analysis[:200]}")

        merged_sources = fused_evidence.get("merged_sources", [])
        if merged_sources:
            snippets = [s.get("snippet", "") for s in merged_sources[:3]]
            merged = " ".join(s for s in snippets if s).strip()
            if merged:
                parts.append(merged)

        if parts:
            return "\n\n".join(parts)
        return "已完成数据检索，但当前总结模型不可用，请根据上方证据块查看详情。"

    # ──────────────────────────────────────────────────────────
    # 主路由入口
    # ──────────────────────────────────────────────────────────

    def route(
        self,
        query: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """主路由入口：支持多工具编排和图片输入。"""

        has_image = self._has_image(image_base64, image_url)
        level1_tag = self.level1_rule_intercept(query)
        level2_intent = self.level2_semantic_route_mock(query)

        # 工具编排
        planned_tools = self._plan_tool_calls(
            query, level1_tag, level2_intent, has_image
        )

        _log(f"═══ Router v2.0 Start ═══")
        _log(f"query={query}")
        _log(f"has_image={has_image}, L1={level1_tag}, L2={level2_intent}")
        _log(f"planned_tools={planned_tools}")

        # 执行多工具
        multi_results = self._execute_multi_tools(
            tools=planned_tools,
            query=query,
            image_base64=image_base64,
            image_url=image_url,
        )

        # 证据融合
        fused = self._fuse_evidence(multi_results)

        _log(f"fused: finance_data={'有' if fused['finance_data'] else '无'}, "
             f"sources={len(fused['merged_sources'])}, "
             f"image_analysis={'有' if fused['image_analysis'] else '无'}")

        # ── RAG 空结果时的 Web 兜底 ──
        fallback_used = False
        if (
            len(planned_tools) == 1
            and planned_tools[0] == "Local_RAG_Tool"
            and not fused["merged_sources"]
        ):
            _log("RAG 无结果，触发 Web 兜底")
            web_result, web_status = self._execute_tool("Web_Search_Tool", query)
            if web_status == "success":
                web_sources = self._extract_sources(web_result)
                for s in web_sources:
                    s["source"] = "Web Search"
                fused["merged_sources"].extend(web_sources)
                multi_results.append({
                    "tool_name": "Web_Search_Tool",
                    "result": web_result,
                    "status": "success",
                })
                fused["tools_used"].append({"tool": "Web_Search_Tool", "status": "success"})
                fallback_used = True

        return {
            "level1_tag": level1_tag,
            "level2_intent": level2_intent,
            "planned_tools": planned_tools,
            "multi_results": multi_results,
            "fused_evidence": fused,
            "fallback_used": fallback_used,
        }

    # ──────────────────────────────────────────────────────────
    # 构建最终响应
    # ──────────────────────────────────────────────────────────

    def build_contract_response(
        self,
        query: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
    ) -> ChatResponse:
        """组装为 README 约定的结构化 JSON（v2: 多工具 + 图片）。"""

        routed = self.route(query, image_base64=image_base64, image_url=image_url)
        fused = routed["fused_evidence"]
        multi_results = routed["multi_results"]
        planned_tools = routed["planned_tools"]

        blocks: List[ContentBlock] = [
            StatusIndicatorBlock(
                type="status_indicator",
                content=f"正在执行多工具编排...（工具：{', '.join(planned_tools)}）",
            )
        ]

        # 1. 工具执行记录
        for item in multi_results:
            blocks.append(
                ToolExecutionBlock(
                    type="tool_execution",
                    tool_name=item["tool_name"],
                    status=item["status"],
                    summary=self._tool_execution_summary(item),
                )
            )

        # 2. Finance 行情数据
        finance_data = fused.get("finance_data")
        if finance_data:
            blocks.append(
                ObjectiveDataBlock(
                    type="objective_data",
                    data_source="Market API (yfinance)",
                    content=finance_data,
                )
            )

        # 3. 图片分析结果
        img_analysis = fused.get("image_analysis")
        if img_analysis:
            blocks.append(
                ImageAnalysisBlock(
                    type="image_analysis",
                    analysis=img_analysis,
                    image_url=image_url,
                )
            )

        # 4. RAG / Web 证据
        merged_sources = fused.get("merged_sources", [])
        if merged_sources:
            sources = [RAGEvidenceSource(**s) for s in merged_sources]
            blocks.append(RAGEvidenceBlock(type="rag_evidence", sources=sources))

        # 5. LLM 综合总结
        tools_used = [t["tool"] for t in fused.get("tools_used", []) if t["status"] == "success"]
        summary = self._generate_llm_summary(
            query=query,
            fused_evidence=fused,
            tools_used=tools_used,
        )
        blocks.append(LLMSummaryBlock(type="llm_summary", content=summary))

        return ChatResponse(
            message_id=str(uuid4()),
            role="assistant",
            status="completed",
            content_blocks=blocks,
        )

    def _tool_execution_summary(self, item: Dict[str, Any]) -> str:
        """为 ToolExecutionBlock 生成简要描述。"""

        tool_name = item["tool_name"]
        status = item["status"]
        result = item.get("result", {})

        if status != "success":
            return f"{tool_name} 执行失败"

        if tool_name == "Finance_API_Tool":
            symbol = result.get("symbol", "?")
            price = result.get("price")
            return f"获取 {symbol} 行情：价格 {price}" if price else f"查询 {symbol} 行情"

        if tool_name == "Image_Analysis_Tool":
            return "图片内容分析完成"

        sources = self._extract_sources(result)
        return f"检索到 {len(sources)} 条证据"

    # ──────────────────────────────────────────────────────────
    # SSE 流式（预留）
    # ──────────────────────────────────────────────────────────

    async def stream_contract_events(
        self,
        query: str,
        image_base64: Optional[str] = None,
        image_url: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """SSE 预留：先发 processing，再发 completed。"""

        processing_payload = ChatResponse(
            message_id=str(uuid4()),
            role="assistant",
            status="processing",
            content_blocks=[
                StatusIndicatorBlock(type="status_indicator", content="正在进行多工具路由分析..."),
            ],
        )
        yield f"data: {json.dumps(dump_model(processing_payload), ensure_ascii=False)}\\n\\n"

        completed_payload = self.build_contract_response(
            query, image_base64=image_base64, image_url=image_url
        )
        yield f"data: {json.dumps(dump_model(completed_payload), ensure_ascii=False)}\\n\\n"


router_engine = ThreeLayerFunnelRouter()

"""Web_Search_Tool: 互联网检索工具。

关键要求：
- 使用 duckduckgo-search 的 DDGS。
- 默认返回前 3 条结果，并可映射到 rag_evidence.sources。
"""

from __future__ import annotations

from urllib.parse import urlparse
from typing import Any, Dict, List

# from duckduckgo_search import DDGS
from ddgs import DDGS
from langchain_core.tools import tool


@tool(
    "Web_Search_Tool",
    return_direct=False,
)
def web_search_tool(query: str, max_results: int = 3) -> Dict[str, Any]:
    """仅用于互联网公开网页/新闻检索，返回可引用证据片段。

    排他边界：
    - 只用于网页与新闻检索。
    - 不读取本地知识库。
    - 不替代行情 API。
    """

    max_results = max(1, min(max_results, 3))

    try:
        sources: List[Dict[str, str]] = []
        with DDGS() as ddgs:
            # 使用 text 检索，timelimit='m' 偏向近期结果。
            results = ddgs.text(
                query,
                region="wt-wt",
                safesearch="moderate",
                timelimit="m",
                max_results=max_results,
            )
            for item in results:
                title = (item.get("title") or "").strip()
                snippet = (item.get("body") or "").strip()
                url = (item.get("href") or "").strip()
                if not (title or snippet or url):
                    continue
                sources.append(
                    {
                        "title": title or "(no title)",
                        "snippet": snippet or "(no snippet)",
                        "url": url,
                        "source": "Web Search (DuckDuckGo)",
                        "highlight_text": snippet or "(no snippet)",
                        "metadata": {
                            "query": query,
                            "domain": urlparse(url).netloc if url else None,
                        },
                    }
                )
                if len(sources) >= max_results:
                    break

        return {
            "query": query,
            "sources": sources,
        }
    except Exception as exc:  # pragma: no cover
        return {
            "query": query,
            "sources": [
                {
                    "title": "Web search failed",
                    "snippet": f"duckduckgo-search 调用失败: {exc}",
                    "url": "",
                    "source": "Web Search (DuckDuckGo)",
                    "highlight_text": f"duckduckgo-search 调用失败: {exc}",
                    "metadata": {
                        "query": query,
                        "domain": None,
                    },
                }
            ],
            "error": str(exc),
        }

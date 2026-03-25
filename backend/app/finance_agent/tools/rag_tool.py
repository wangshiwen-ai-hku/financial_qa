"""Local_RAG_Tool v3.0: 父子chunk + 聚合查询感知 + 相邻页扩展 + 增强召回。

核心优化点（相比 v2）：
1. 聚合查询检测：识别 最高/最低/合计/历次 等聚合意图，自动扩大召回范围
2. 父 chunk 上下文扩展：命中事件 chunk 后，自动拉取同页完整内容（parent chunk）
3. 相邻页扩展：自动拉取 page±1 的 chunk，保证跨页事件完整
4. 更大召回窗口：DENSE/SPARSE K 提升，TOP_N 动态调整
5. 多查询策略：对事实性问题自动拆分子查询并合并结果
"""

from __future__ import annotations

import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app import CHROMA_DB_DIR

BM25_PICKLE_NAME = "bm25_retriever.pkl"
PARENT_COLLECTION_NAME = "parent_chunks"

# ── 检索参数 ──────────────────────────────────────────────
DENSE_K_INITIAL = 30
SPARSE_K_INITIAL = 30
DENSE_SCORE_THRESHOLD = 0.35      # 适度放宽，避免漏召回关键 chunk
RRF_K = 60
TOP_N_RETURN = 8                  # 常规查询返回条数
TOP_N_RETURN_AGGREGATION = 15     # 聚合查询返回更多条
SNIPPET_MAX_LEN = 500             # snippet 长度增加，减少截断丢失

# 黑名单
FILENAME_BLACKLIST = ["secret", "test", "demo", "sample"]

# ── 聚合查询关键词 ────────────────────────────────────────
AGGREGATION_KEYWORDS = [
    "最高", "最低", "最大", "最小", "合计", "总共", "一共", "平均",
    "历次", "所有", "每次", "每一次", "分别", "汇总", "变化",
    "多少次", "几次", "历年", "历史", "全部",
]

# 金融核心事件词
FINANCIAL_EVENTS = [
    "退出", "减资", "增资", "投资", "融资", "收购", "合并", "上市",
    "亏损", "盈利", "分红", "持股", "设立", "认缴", "注册资本", "注销",
    "回购", "增减资", "股权转让", "出资",
]

# 受控词扩展映射
CONTROLLED_EXPANSION = {
    "资本是谁": ["资本方", "新增股东", "认购方", "出资方", "股东是谁", "投资方"],
    "资本分别是谁": ["资本方", "新增股东", "认购方", "出资方", "减资方", "减少认缴", "退出"],
    "减资": ["退出", "减少注册资本", "减少认缴"],
    "增资": ["新增股东", "认购", "出资认购", "增资事项"],
    "持股比例": ["持股比例", "股权结构", "认缴注册资本"],
}

# ── 进程内缓存 ────────────────────────────────────────────
_CACHE: Dict[str, Any] = {
    "vectordb": None,
    "parent_db": None,
    "bm25": None,
    "chroma_dir": None,
}


class LocalRAGInput(BaseModel):
    """Local_RAG_Tool 输入参数。"""

    query: str = Field(
        ...,
        description=(
            "用于检索本地金融知识库。"
            "【强制规则】：在提取搜索词（query）时，必须绝对保留用户提问中的原始专有名词、公司名称、"
            "时间及财务术语（如'大疆基金'、'减资'），严禁进行任何同义词替换或过度总结！"
        ),
    )
    company: Optional[str] = Field(
        default=None,
        description="可选公司代码，例如 BABA。若可识别，请传入以提高检索精度。",
    )
    year: Optional[str] = Field(
        default=None,
        description="可选年份，例如 2023。若可识别，请传入以提高检索精度。",
    )


def _log(msg: str) -> None:
    """白盒日志输出到终端。"""
    print(f"[RAG] {msg}")


def _get_chroma_dir() -> Path:
    explicit_dir = os.getenv("CHROMA_DB_DIR", "").strip()
    if explicit_dir:
        return Path(explicit_dir).expanduser().resolve()
    return CHROMA_DB_DIR


def _build_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _load_bm25_retriever(chroma_dir: Path) -> Optional[BM25Retriever]:
    bm25_file = chroma_dir / BM25_PICKLE_NAME
    if not bm25_file.exists():
        return None
    try:
        with bm25_file.open("rb") as f:
            retriever = pickle.load(f)
        if isinstance(retriever, BM25Retriever):
            retriever.k = SPARSE_K_INITIAL
            return retriever
    except Exception as exc:
        _log(f"BM25 加载失败: {exc}")
        return None
    return None


def _ensure_resources() -> Tuple[Optional[Chroma], Optional[Chroma], Optional[BM25Retriever], Path]:
    """懒加载检索资源：主向量库 + 父 chunk 向量库 + BM25。"""

    chroma_dir = _get_chroma_dir()
    _log(f"using chroma_dir={chroma_dir}")

    if _CACHE["vectordb"] is not None and _CACHE["chroma_dir"] == str(chroma_dir):
        return _CACHE["vectordb"], _CACHE["parent_db"], _CACHE["bm25"], chroma_dir

    if not chroma_dir.exists() or not any(chroma_dir.iterdir()):
        _log("chroma directory missing or empty")
        return None, None, None, chroma_dir

    embeddings = _build_embeddings()

    vectordb = Chroma(
        persist_directory=str(chroma_dir),
        embedding_function=embeddings,
    )

    # 尝试加载 parent collection
    parent_db: Optional[Chroma] = None
    try:
        parent_db = Chroma(
            persist_directory=str(chroma_dir),
            embedding_function=embeddings,
            collection_name=PARENT_COLLECTION_NAME,
        )
        if parent_db._collection.count() == 0:
            parent_db = None
    except Exception:
        parent_db = None

    bm25 = _load_bm25_retriever(chroma_dir)

    _CACHE["vectordb"] = vectordb
    _CACHE["parent_db"] = parent_db
    _CACHE["bm25"] = bm25
    _CACHE["chroma_dir"] = str(chroma_dir)

    return vectordb, parent_db, bm25, chroma_dir


# ── 工具函数 ──────────────────────────────────────────────

def _build_filter(company: Optional[str], year: Optional[str]) -> Dict[str, Any]:
    filter_dict: Dict[str, Any] = {}
    if company and company.strip():
        filter_dict["company"] = company.strip().upper()
    if year and year.strip():
        filter_dict["year"] = year.strip()
    return filter_dict


def _doc_match_filter(doc: Document, filter_dict: Dict[str, Any]) -> bool:
    if not filter_dict:
        return True
    metadata = doc.metadata or {}
    for key, value in filter_dict.items():
        if str(metadata.get(key, "")) != str(value):
            return False
    return True


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _doc_key(doc: Document) -> Tuple[str, str, str]:
    metadata = doc.metadata or {}
    source = str(metadata.get("source_file") or metadata.get("source") or "")
    page = str(metadata.get("page", ""))
    content_key = _normalize_text(doc.page_content)[:220]
    return source, page, content_key


def _is_aggregation_query(query: str) -> bool:
    """检测是否为聚合型查询（需要全面扫描的类型）。"""
    return any(kw in query for kw in AGGREGATION_KEYWORDS)


def _extract_anchor_words(query: str) -> Tuple[List[str], List[str]]:
    """从 query 中提取核心实体词和事件词。"""
    tokens = re.findall(r"[\u4e00-\u9fa5]{2,}", query)
    entities = []
    events = []
    for t in tokens:
        if t in FINANCIAL_EVENTS:
            events.append(t)
        else:
            entities.append(t)
    return entities, events


def _expand_query(query: str) -> str:
    """受控词扩展：增强 factoid query 的字面命中。"""
    expanded_parts = [query]
    for trigger, terms in CONTROLLED_EXPANSION.items():
        if trigger in query:
            _log(f"Matched expansion trigger: {trigger} -> {terms}")
            expanded_parts.extend(terms)
    return " ".join(expanded_parts)


def _build_sub_queries(query: str, events: List[str]) -> List[str]:
    """对包含多个事件的复合查询，拆分成子查询以提高各事件的召回率。

    例如 "2019年增资和减资的资本分别是谁"
    -> ["2019年增资", "2019年减资", "2019年增资和减资的资本分别是谁"]
    """
    if len(events) < 2:
        return []

    year_match = re.search(r"\d{4}年?", query)
    year_prefix = year_match.group() if year_match else ""

    sub_queries = []
    for event in events:
        sub_q = f"{year_prefix}{event}" if year_prefix else event
        sub_queries.append(sub_q)
        _log(f"[Sub-query] Generated: {sub_q}")

    return sub_queries


def _get_2grams(text: str) -> set:
    """生成 2-gram 字符组。"""
    chars = re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]", text)
    if len(chars) < 2:
        return set(chars)
    return {f"{chars[i]}{chars[i+1]}" for i in range(len(chars) - 1)}


def _sparse_overlap_filter(docs: List[Document], query: str, threshold: float = 0.04) -> List[Document]:
    """基于 2-gram 的保守重合度过滤。"""
    query_ngrams = _get_2grams(query)
    if not query_ngrams:
        return docs

    filtered = []
    for doc in docs:
        doc_ngrams = _get_2grams(doc.page_content)
        overlap = query_ngrams.intersection(doc_ngrams)
        score = len(overlap) / len(query_ngrams)
        if score >= threshold:
            filtered.append(doc)
        else:
            _log(f"[Sparse Filtered] {doc.metadata.get('source_file')} p{doc.metadata.get('page','')} | 2-GRAM {score:.2f} < {threshold}")
    return filtered


def _filename_filter(docs: List[Document], stage_name: str) -> List[Document]:
    """硬过滤：黑名单文件名。"""
    filtered = []
    for doc in docs:
        filename = (doc.metadata.get("source_file") or "").lower()
        if any(bad in filename for bad in FILENAME_BLACKLIST):
            _log(f"[{stage_name} Filtered] {filename} | Reason: BLACKLIST")
            continue
        filtered.append(doc)
    return filtered


# ── 上下文扩展（核心改进） ────────────────────────────────

def _expand_with_parent_chunks(
    docs: List[Document],
    parent_db: Optional[Chroma],
    vectordb: Chroma,
    query: str,
    is_aggregation: bool,
) -> List[Document]:
    """多层上下文扩展策略：

    1. 对命中 chunk，拉取其所在页的 parent chunk（完整页内容）
    2. 拉取相邻页（page±1）的 parent chunk
    3. 对聚合查询，额外做主题相关的全量扫描
    """
    expanded_docs = list(docs)
    seen_keys: Set[Tuple[str, str, str]] = {_doc_key(d) for d in docs}
    seen_pages: Set[Tuple[str, int]] = set()

    # 收集已命中的 source_file + page 组合
    for doc in docs:
        meta = doc.metadata or {}
        source = meta.get("source_file", "")
        page = meta.get("page")
        if source and page is not None:
            seen_pages.add((source, int(page)))

    # 决定扩展范围
    max_expand_docs = 5 if not is_aggregation else 10
    expand_count = 0

    for doc in docs:
        if expand_count >= max_expand_docs:
            break

        meta = doc.metadata or {}
        source = meta.get("source_file")
        page = meta.get("page")
        if not (source and page):
            continue

        page = int(page)
        # 需要拉取的页集合：当前页 + 相邻页
        pages_to_fetch = [page]
        if page > 1:
            pages_to_fetch.append(page - 1)
        pages_to_fetch.append(page + 1)

        for target_page in pages_to_fetch:
            page_key = (source, target_page)
            if page_key in seen_pages and target_page != page:
                continue  # 已经有这个页的 chunk 了（除了当前页需要补全）

            # 策略 1: 从 parent_db 拉取完整页
            if parent_db is not None:
                try:
                    results = parent_db._collection.get(
                        where={"$and": [{"source_file": source}, {"page": target_page}]}
                    )
                    if results and results["documents"]:
                        for content, m in zip(results["documents"], results["metadatas"]):
                            new_doc = Document(page_content=content, metadata=m)
                            key = _doc_key(new_doc)
                            if key not in seen_keys:
                                _log(f"[Parent Expanded] {source} page {target_page}")
                                expanded_docs.append(new_doc)
                                seen_keys.add(key)
                                expand_count += 1
                                seen_pages.add(page_key)
                except Exception as e:
                    _log(f"Parent expansion failed: {e}")

            # 策略 2: 回退到主 collection 的同页 chunks
            if page_key not in seen_pages:
                try:
                    results = vectordb._collection.get(
                        where={"$and": [{"source_file": source}, {"page": target_page}]}
                    )
                    if results and results["documents"]:
                        for content, m in zip(results["documents"], results["metadatas"]):
                            new_doc = Document(page_content=content, metadata=m)
                            key = _doc_key(new_doc)
                            if key not in seen_keys:
                                _log(f"[Context Expanded] {source} page {target_page}")
                                expanded_docs.append(new_doc)
                                seen_keys.add(key)
                                expand_count += 1
                        seen_pages.add(page_key)
                except Exception as e:
                    _log(f"Context expansion failed: {e}")

    return expanded_docs


def _aggregation_full_scan(
    vectordb: Chroma,
    parent_db: Optional[Chroma],
    query: str,
    entities: List[str],
    events: List[str],
    filter_dict: Dict[str, Any],
    existing_docs: List[Document],
) -> List[Document]:
    """聚合查询全量扫描：针对 max/min/sum 类问题，拉取所有相关 chunk。

    策略：用核心实体词（如"王兴兴"）+ 事件词（如"持股"）作为锚点，
    从 parent_db 或 vectordb 做大范围语义检索。
    """
    seen_keys: Set[Tuple[str, str, str]] = {_doc_key(d) for d in existing_docs}
    extra_docs: List[Document] = []

    # 构建聚合扫描查询：用关键实体 + 事件词
    scan_queries = []
    if entities and events:
        for entity in entities[:3]:
            for event in events[:2]:
                scan_queries.append(f"{entity} {event}")

    # 也用原始查询做一次大 K 检索
    scan_queries.append(query)

    target_db = parent_db if parent_db is not None else vectordb
    scan_k = 30

    for sq in scan_queries:
        try:
            results = target_db.similarity_search_with_relevance_scores(
                query=sq,
                k=scan_k,
                filter=filter_dict if filter_dict else None,
            )
            for doc, score in results:
                if score < 0.25:  # 非常宽松的阈值
                    continue
                key = _doc_key(doc)
                if key not in seen_keys:
                    # 检查是否包含核心实体
                    content = doc.page_content
                    if entities and any(e in content for e in entities):
                        _log(f"[Aggregation Scan] score={score:.3f} | {doc.metadata.get('source_file')} p{doc.metadata.get('page','')}")
                        extra_docs.append(doc)
                        seen_keys.add(key)
        except Exception as e:
            _log(f"Aggregation scan failed for '{sq}': {e}")

    return extra_docs


# ── RRF 融合 ──────────────────────────────────────────────

def _rrf_fuse(
    dense_docs: Sequence[Document],
    sparse_docs: Sequence[Document],
    entities: List[str] = None,
    events: List[str] = None,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
    top_n: int = TOP_N_RETURN,
) -> List[Document]:
    """RRF 混合检索融合，带 Entity/Event Soft Boost。"""

    score_map: Dict[Tuple[str, str, str], float] = {}
    doc_map: Dict[Tuple[str, str, str], Document] = {}

    for rank, doc in enumerate(dense_docs, start=1):
        key = _doc_key(doc)
        doc_map[key] = doc
        score_map[key] = score_map.get(key, 0.0) + dense_weight * (1.0 / (RRF_K + rank))

    for rank, doc in enumerate(sparse_docs, start=1):
        key = _doc_key(doc)
        doc_map[key] = doc
        score_map[key] = score_map.get(key, 0.0) + sparse_weight * (1.0 / (RRF_K + rank))

    # Soft Boost: 命中 Entity 或 Event 加分
    if entities or events:
        for key, doc in doc_map.items():
            content = doc.page_content
            boost = 0.0
            if entities and any(e in content for e in entities):
                boost += 0.01
            if events and any(ev in content for ev in events):
                boost += 0.01
            score_map[key] += boost

    ranked_keys = sorted(score_map.keys(), key=lambda k: score_map[k], reverse=True)
    ranked_docs = [doc_map[k] for k in ranked_keys]
    return ranked_docs[:top_n]


# ── 格式化输出 ────────────────────────────────────────────

def _format_snippet(text: str, max_len: int = SNIPPET_MAX_LEN) -> str:
    cleaned = _normalize_text(text)
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len] + "..."


def _format_docs_to_sources(docs: Sequence[Document]) -> List[Dict[str, str]]:
    sources: List[Dict[str, str]] = []
    seen_snippets: Set[str] = set()

    for doc in docs:
        metadata = doc.metadata or {}
        source_path = str(metadata.get("source") or "")
        source_file = metadata.get("source_file") or (Path(source_path).name if source_path else "unknown")

        company = str(metadata.get("company") or "").strip()
        year = str(metadata.get("year") or "").strip()
        page = str(metadata.get("page") or "").strip()
        chunk_type = metadata.get("chunk_type", "child")

        title = source_file
        tags = [x for x in [company, year, f"p.{page}" if page else ""] if x]
        if chunk_type == "parent":
            tags.append("full-page")
        if tags:
            title = f"{source_file} [{' '.join(tags)}]"

        snippet = _format_snippet(doc.page_content)

        # 去重：避免相同内容重复出现
        dedup_key = snippet[:200]
        if dedup_key in seen_snippets:
            continue
        seen_snippets.add(dedup_key)

        sources.append(
            {
                "title": title,
                "snippet": snippet,
                "url": None,
                "source": "Local RAG",
                "file_path": source_path or None,
                "file_name": source_file,
                "page_number": int(page) if page.isdigit() else None,
                "chunk_type": str(chunk_type),
                "highlight_text": snippet,
                "metadata": {
                    "source": source_path or None,
                    "source_file": source_file,
                    "page": int(page) if page.isdigit() else None,
                    "chunk_type": str(chunk_type),
                    "company": company or None,
                    "year": year or None,
                },
            }
        )
    return sources


def _empty_kb_response(reason: str) -> Dict[str, Any]:
    return {
        "sources": [
            {
                "title": "知识库状态",
                "snippet": reason,
                "source": "Local RAG",
            }
        ]
    }


# ── 主入口 ────────────────────────────────────────────────

@tool(
    "Local_RAG_Tool",
    args_schema=LocalRAGInput,
    return_direct=False,
)
def local_rag_tool(query: str, company: Optional[str] = None, year: Optional[str] = None) -> Dict[str, Any]:
    """用于检索本地金融知识库。

    【强制规则】：在提取搜索词（query）时，必须绝对保留用户提问中的原始专有名词、公司名称、
    时间及财务术语（如'大疆基金'、'减资'），严禁进行任何同义词替换或过度总结！

    说明：v3.0 支持聚合查询感知、父子chunk扩展、多查询策略。
    """

    vectordb, parent_db, bm25_base, chroma_dir = _ensure_resources()

    if vectordb is None:
        return _empty_kb_response("知识库尚未初始化或无相关内容，请先运行 backend/ingest.py。")

    try:
        try:
            if vectordb._collection.count() == 0:
                return _empty_kb_response("知识库为空，请先运行 ingest 脚本导入文档。")
        except Exception:
            pass

        filter_dict = _build_filter(company=company, year=year)
        query_to_search = query.strip()
        entities, events = _extract_anchor_words(query_to_search)
        is_agg = _is_aggregation_query(query_to_search)

        # 动态 TOP_N
        top_n = TOP_N_RETURN_AGGREGATION if is_agg else TOP_N_RETURN

        # 白盒日志
        _log(f"═══ RAG v3.0 Start ═══")
        _log(f"query={query_to_search}")
        _log(f"is_aggregation={is_agg}, top_n={top_n}")
        _log(f"anchors: entities={entities}, events={events}")
        _log(f"filter={filter_dict if filter_dict else '{}'}")

        # ─── Step 1: 查询扩展 ───────────────────────────────
        expanded_query = _expand_query(query_to_search)
        _log(f"expanded_query={expanded_query}")

        # ─── Step 2: 多查询策略（复合事件拆分）─────────────
        sub_queries = _build_sub_queries(query_to_search, events)

        # ─── Step 3: Dense retrieval ────────────────────────
        all_dense_docs: List[Document] = []

        # 主查询
        raw_dense = vectordb.similarity_search_with_relevance_scores(
            query=expanded_query,
            k=DENSE_K_INITIAL,
            filter=filter_dict if filter_dict else None,
        )
        for doc, score in raw_dense:
            if score >= DENSE_SCORE_THRESHOLD:
                all_dense_docs.append(doc)
            else:
                _log(f"[Dense Filtered] p{doc.metadata.get('page','')} score={score:.3f} < {DENSE_SCORE_THRESHOLD}")

        _log(f"dense_main: raw={len(raw_dense)}, passed={len(all_dense_docs)}")

        # 子查询补充（只对有多个事件的复合问题）
        for sq in sub_queries:
            try:
                sq_results = vectordb.similarity_search_with_relevance_scores(
                    query=sq,
                    k=15,
                    filter=filter_dict if filter_dict else None,
                )
                added = 0
                for doc, score in sq_results:
                    if score >= DENSE_SCORE_THRESHOLD:
                        key = _doc_key(doc)
                        if not any(_doc_key(d) == key for d in all_dense_docs):
                            all_dense_docs.append(doc)
                            added += 1
                _log(f"dense_sub '{sq}': raw={len(sq_results)}, new_added={added}")
            except Exception as e:
                _log(f"Sub-query dense failed for '{sq}': {e}")

        # ─── Step 4: Sparse retrieval (BM25) ────────────────
        all_sparse_docs: List[Document] = []
        if bm25_base is not None:
            try:
                # 主查询
                raw_sparse = bm25_base.invoke(query_to_search)
                sparse_filtered = [d for d in raw_sparse if _doc_match_filter(d, filter_dict)]
                sparse_filtered = _sparse_overlap_filter(sparse_filtered, query_to_search, threshold=0.04)
                all_sparse_docs.extend(sparse_filtered)
                _log(f"sparse_main: raw={len(raw_sparse)}, passed={len(sparse_filtered)}")

                # 子查询补充
                for sq in sub_queries:
                    try:
                        sq_sparse = bm25_base.invoke(sq)
                        sq_filtered = [d for d in sq_sparse if _doc_match_filter(d, filter_dict)]
                        sq_filtered = _sparse_overlap_filter(sq_filtered, sq, threshold=0.04)
                        added = 0
                        for doc in sq_filtered:
                            key = _doc_key(doc)
                            if not any(_doc_key(d) == key for d in all_sparse_docs):
                                all_sparse_docs.append(doc)
                                added += 1
                        _log(f"sparse_sub '{sq}': added={added}")
                    except Exception:
                        pass
            except Exception as exc:
                _log(f"BM25 检索异常，已降级: {exc}")

        # ─── Step 5: 文件名黑名单过滤 ───────────────────────
        dense_clean = _filename_filter(all_dense_docs, "Dense")
        sparse_clean = _filename_filter(all_sparse_docs, "Sparse")

        # ─── Step 6: RRF 融合 ───────────────────────────────
        fused_docs = _rrf_fuse(
            dense_docs=dense_clean,
            sparse_docs=sparse_clean,
            entities=entities,
            events=events,
            top_n=top_n,
        )
        _log(f"RRF fused: {len(fused_docs)} docs")

        # ─── Step 7: 上下文扩展（父chunk + 相邻页）─────────
        expanded_docs = _expand_with_parent_chunks(
            docs=fused_docs,
            parent_db=parent_db,
            vectordb=vectordb,
            query=query_to_search,
            is_aggregation=is_agg,
        )
        _log(f"After parent/neighbor expansion: {len(expanded_docs)} docs (was {len(fused_docs)})")

        # ─── Step 8: 聚合查询全量扫描 ──────────────────────
        if is_agg and entities:
            agg_extra = _aggregation_full_scan(
                vectordb=vectordb,
                parent_db=parent_db,
                query=query_to_search,
                entities=entities,
                events=events,
                filter_dict=filter_dict,
                existing_docs=expanded_docs,
            )
            if agg_extra:
                expanded_docs.extend(agg_extra)
                _log(f"Aggregation scan added: {len(agg_extra)} extra docs")

        final_docs = expanded_docs

        if not final_docs:
            return _empty_kb_response("抱歉，未找到具有足够相关性的知识片段，请尝试调整搜索词。")

        sources = _format_docs_to_sources(final_docs)

        # 白盒日志：最终结果
        _log(f"═══ Final: {len(sources)} sources ═══")
        for idx, item in enumerate(sources, start=1):
            _log(f"#{idx} {item['title']} | {item['snippet'][:100]}")

        return {"sources": sources}
    except Exception as exc:
        return _empty_kb_response(f"知识库检索失败：{exc}")

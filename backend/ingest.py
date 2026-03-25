"""离线入库脚本（RAG 3.0: 父子chunk + 逐页完整保留 + 增强Metadata + Hybrid索引）。

能力：
1) 使用 pdfplumber 逐页解析 PDF，拼接纯文本 + 表格 Markdown。
2) 从文件名提取 company/year（如 BABA_2023_财报.pdf）。
3) 双层切片策略：
   - parent_chunk: 逐页完整内容（不切分），用于上下文扩展
   - child_chunk: RecursiveCharacterTextSplitter 切分的细粒度片段
4) 写入 Chroma 向量库（child_chunk 写入主 collection，parent_chunk 写入 parent collection）。
5) 使用 child_chunk 构建 BM25Retriever，并 pickle 持久化。
"""

from __future__ import annotations

import argparse
import pickle
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pdfplumber
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from app import CHROMA_DB_DIR


FILENAME_META_PATTERN = re.compile(r"^(?P<company>[A-Za-z0-9\.\-]+)_(?P<year>\d{4})_.*$")
BM25_PICKLE_NAME = "bm25_retriever.pkl"
PARENT_COLLECTION_NAME = "parent_chunks"


def _resolve_default_paths() -> Tuple[Path, Path]:
    backend_dir = Path(__file__).resolve().parent
    project_root = backend_dir.parent
    data_dir = project_root / "data"
    persist_dir = CHROMA_DB_DIR
    return data_dir, persist_dir


def _extract_filename_metadata(file_path: Path) -> Dict[str, str]:
    """从文件名提取 company/year。匹配失败则置空字符串。"""

    stem = file_path.stem
    match = FILENAME_META_PATTERN.match(stem)
    if not match:
        return {"company": "", "year": ""}

    return {
        "company": (match.group("company") or "").upper(),
        "year": match.group("year") or "",
    }


def _escape_md_cell(value: Optional[str]) -> str:
    text = (value or "").replace("\n", " ").strip()
    return text.replace("|", "\\|")


def _table_to_markdown(table: List[List[Optional[str]]]) -> str:
    """把 pdfplumber 的二维表转为 Markdown。"""

    if not table:
        return ""

    max_cols = max(len(row) for row in table if row)
    normalized: List[List[str]] = []
    for row in table:
        raw = row or []
        padded = raw + [""] * (max_cols - len(raw))
        normalized.append([_escape_md_cell(cell) for cell in padded])

    if not normalized:
        return ""

    header = normalized[0]
    divider = ["---"] * len(header)
    body = normalized[1:] if len(normalized) > 1 else []

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(divider) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _parse_pdf_with_tables(pdf_path: Path) -> List[Document]:
    """逐页解析 PDF：文本 + 表格 Markdown。"""

    file_meta = _extract_filename_metadata(pdf_path)
    docs: List[Document] = []
    total_pages = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        total_pages = len(pdf.pages)
        for page_index, page in enumerate(pdf.pages, start=1):
            page_text = (page.extract_text() or "").strip()

            table_sections: List[str] = []
            for idx, table in enumerate(page.extract_tables() or [], start=1):
                md = _table_to_markdown(table)
                if md:
                    table_sections.append(f"[Table {idx}]\n{md}")

            combined = "\n\n".join([x for x in [page_text, "\n\n".join(table_sections)] if x]).strip()
            if not combined:
                continue

            docs.append(
                Document(
                    page_content=combined,
                    metadata={
                        "source": str(pdf_path),
                        "source_file": pdf_path.name,
                        "page": page_index,
                        "total_pages": total_pages,
                        "company": file_meta["company"],
                        "year": file_meta["year"],
                        "doc_type": "pdf",
                    },
                )
            )

    return docs


def _load_pdf_documents(data_dir: Path) -> List[Document]:
    docs: List[Document] = []
    for pdf_path in data_dir.rglob("*.pdf"):
        try:
            docs.extend(_parse_pdf_with_tables(pdf_path))
        except Exception as exc:
            print(f"[WARN] PDF 解析失败，已跳过: {pdf_path} ({exc})")
    return docs


def _load_txt_documents(data_dir: Path) -> List[Document]:
    loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True},
        show_progress=True,
        use_multithreading=True,
    )

    raw_docs = loader.load()
    docs: List[Document] = []
    for doc in raw_docs:
        source = Path(str(doc.metadata.get("source", "")))
        file_meta = _extract_filename_metadata(source)

        metadata = dict(doc.metadata or {})
        metadata["source"] = str(source)
        metadata["source_file"] = source.name if source.name else "unknown"
        metadata["company"] = file_meta["company"]
        metadata["year"] = file_meta["year"]
        metadata["doc_type"] = "txt"

        docs.append(Document(page_content=doc.page_content, metadata=metadata))
    return docs


def _build_bm25_retriever(chunks: List[Document]) -> BM25Retriever:
    """构建 BM25 检索器（Sparse Retrieval，字面命中强）。"""

    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = 10
    return retriever


def _persist_bm25_retriever(retriever: BM25Retriever, persist_dir: Path) -> None:
    out = persist_dir / BM25_PICKLE_NAME
    with out.open("wb") as f:
        pickle.dump(retriever, f)


def ingest(
    data_dir: Path,
    persist_dir: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> None:
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] data 目录不存在，已自动创建: {data_dir}")
        print("[INFO] 请将 PDF/TXT 文件放入该目录后重新运行 ingest.py")
        return

    raw_docs = _load_pdf_documents(data_dir) + _load_txt_documents(data_dir)
    if not raw_docs:
        print(f"[INFO] 未在 {data_dir} 发现可解析的 PDF/TXT 文件，无需入库。")
        return

    # ── 双层切片策略 ────────────────────────────────────────

    # Layer 1: parent_chunks = 逐页完整内容（不切分）
    parent_chunks = []
    for doc in raw_docs:
        parent_meta = dict(doc.metadata or {})
        parent_meta["chunk_type"] = "parent"
        parent_meta["parent_id"] = f"{parent_meta.get('source_file', '')}__page_{parent_meta.get('page', 0)}"
        parent_chunks.append(
            Document(page_content=doc.page_content, metadata=parent_meta)
        )

    # Layer 2: child_chunks = RecursiveCharacterTextSplitter 细粒度切片
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", " ", ""],
    )
    child_chunks_raw = splitter.split_documents(raw_docs)

    # 为每个 child_chunk 添加 parent_id 和 chunk_index
    child_chunks = []
    page_counter: Dict[str, int] = {}
    for chunk in child_chunks_raw:
        meta = dict(chunk.metadata or {})
        parent_id = f"{meta.get('source_file', '')}__page_{meta.get('page', 0)}"
        meta["parent_id"] = parent_id
        meta["chunk_type"] = "child"

        # 计算同页内的 chunk_index
        counter_key = parent_id
        idx = page_counter.get(counter_key, 0)
        meta["chunk_index"] = idx
        page_counter[counter_key] = idx + 1

        child_chunks.append(Document(page_content=chunk.page_content, metadata=meta))

    if not child_chunks:
        print("[INFO] 文档切分后为空，未写入向量库。")
        return

    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # ── 主 collection：child_chunks（检索用）──────────────
    vectordb = Chroma.from_documents(
        documents=child_chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )
    if hasattr(vectordb, "persist"):
        vectordb.persist()

    # ── parent collection：完整页内容（上下文扩展用）───────
    parent_vectordb = Chroma.from_documents(
        documents=parent_chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name=PARENT_COLLECTION_NAME,
    )
    if hasattr(parent_vectordb, "persist"):
        parent_vectordb.persist()

    # 与向量库使用同一批切片，构建并持久化 BM25。
    bm25 = _build_bm25_retriever(child_chunks)
    _persist_bm25_retriever(bm25, persist_dir)

    print(f"[OK] 入库完成：")
    print(f"     原始文档（逐页）: {len(raw_docs)} 页")
    print(f"     Parent Chunks:    {len(parent_chunks)} 条")
    print(f"     Child Chunks:     {len(child_chunks)} 条")
    print(f"     chunk_size={chunk_size}, overlap={chunk_overlap}")
    print(f"[OK] 向量库目录：{persist_dir}")
    print(f"[OK] BM25 索引：{persist_dir / BM25_PICKLE_NAME}")


def main() -> None:
    default_data_dir, default_persist_dir = _resolve_default_paths()

    parser = argparse.ArgumentParser(description="Ingest PDF/TXT files into local Chroma DB")
    parser.add_argument("--data_dir", type=str, default=str(default_data_dir))
    parser.add_argument("--persist_dir", type=str, default=str(default_persist_dir))
    parser.add_argument("--chunk_size", type=int, default=800)
    parser.add_argument("--chunk_overlap", type=int, default=150)
    args = parser.parse_args()

    ingest(
        data_dir=Path(args.data_dir).resolve(),
        persist_dir=Path(args.persist_dir).resolve(),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )


if __name__ == "__main__":
    main()

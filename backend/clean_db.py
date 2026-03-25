"""清理本地知识库目录（chroma_db）。

用途：开发阶段快速重置向量库与 BM25 索引。

示例：
  cd backend
  python clean_db.py --yes
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from app import CHROMA_DB_DIR


def _default_db_dir() -> Path:
    return CHROMA_DB_DIR


def clean_db(db_dir: Path, recreate: bool = True) -> None:
    if db_dir.exists():
        shutil.rmtree(db_dir)
        print(f"[CLEAN] 已删除目录: {db_dir}")
    else:
        print(f"[CLEAN] 目录不存在，无需删除: {db_dir}")

    if recreate:
        db_dir.mkdir(parents=True, exist_ok=True)
        print(f"[CLEAN] 已重建空目录: {db_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean local Chroma/BM25 database directory")
    parser.add_argument("--db_dir", type=str, default=str(_default_db_dir()))
    parser.add_argument("--no-recreate", action="store_true", help="删除后不重建空目录")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    args = parser.parse_args()

    db_dir = Path(args.db_dir).resolve()

    if not args.yes:
        answer = input(f"确认清理数据库目录 {db_dir} ? [y/N]: ").strip().lower()
        if answer not in {"y", "yes"}:
            print("[CLEAN] 已取消。")
            return

    clean_db(db_dir=db_dir, recreate=not args.no_recreate)


if __name__ == "__main__":
    main()

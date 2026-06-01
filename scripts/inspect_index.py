"""檢視 ChromaDB 索引內容，供人工驗證品質。"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from kb_rag.config import COLLECTION_NAME, VECTOR_DB_DIR


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="檢視 ChromaDB 索引內容")
    parser.add_argument(
        "--collection-name",
        type=str,
        default=COLLECTION_NAME,
        help="ChromaDB collection 名稱",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=VECTOR_DB_DIR.as_posix(),
        help="ChromaDB 持久化路徑",
    )
    return parser.parse_args()


def _preview(text: str, limit: int = 200) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[:limit]}..."


def _extract_source(metadata: dict[str, Any] | None) -> str:
    if not metadata:
        return "unknown"
    source = metadata.get("source")
    return str(source) if source else "unknown"


def _load_all_source_counts(collection: Any, total_chunks: int, batch_size: int = 500) -> Counter[str]:
    source_counter: Counter[str] = Counter()
    for offset in range(0, total_chunks, batch_size):
        batch = collection.get(
            offset=offset,
            limit=batch_size,
            include=["metadatas"],
        )
        metadatas = batch.get("metadatas") or []
        for metadata in metadatas:
            source_counter[_extract_source(metadata)] += 1
    return source_counter


def main() -> None:
    args = _parse_args()

    db_path = Path(args.db_path).resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"ChromaDB 路徑不存在：{db_path}")

    client = chromadb.PersistentClient(path=db_path.as_posix())
    try:
        collection = client.get_collection(name=args.collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"找不到 collection：{args.collection_name}（db={db_path}）"
        ) from exc

    total_chunks = int(collection.count())
    source_counter = _load_all_source_counts(collection=collection, total_chunks=total_chunks)

    print("=== 索引檢視結果 ===")
    print(f"Collection：{args.collection_name}")
    print(f"ChromaDB 路徑：{db_path}")
    print(f"總 chunk 數：{total_chunks}")
    print(f"不同來源檔案數：{len(source_counter)}")
    print("")

    print("=== 各來源檔案 chunk 數 ===")
    if not source_counter:
        print("(無資料)")
    else:
        for source, count in sorted(source_counter.items(), key=lambda x: x[0]):
            print(f"- {source}: {count}")
    print("")

    sample_size = min(3, total_chunks)
    print(f"=== 隨機抽樣 {sample_size} 個 chunk ===")
    if sample_size == 0:
        print("(無資料可抽樣)")
        return

    random_indices = random.sample(range(total_chunks), k=sample_size)
    for i, idx in enumerate(random_indices, start=1):
        row = collection.get(offset=idx, limit=1, include=["documents", "metadatas"])
        docs = row.get("documents") or []
        metas = row.get("metadatas") or []

        text = str(docs[0]) if docs else ""
        metadata = dict(metas[0]) if metas and metas[0] else {}
        source = _extract_source(metadata)
        page = metadata.get("page", "unknown")
        extract_method = metadata.get("extract_method", "unknown")

        print(f"[Sample {i}] offset={idx}")
        print(f"- preview(前200字): {_preview(text, 200)}")
        print(
            f"- metadata: source={source}, page={page}, extract_method={extract_method}"
        )
        print(f"- chunk 長度(字數): {len(text)}")
        print("")


if __name__ == "__main__":
    main()

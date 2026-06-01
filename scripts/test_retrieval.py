"""純檢索測試腳本：驗證 ChromaDB 向量檢索效果（不呼叫 LLM）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from kb_rag.config import COLLECTION_NAME, RETRIEVAL_TOP_K, VECTOR_DB_DIR
from vector_store import ChromaVectorStore


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="測試 ChromaDB 向量檢索（不含生成）")
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="要測試的問題文字",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=RETRIEVAL_TOP_K,
        help="回傳前 k 筆最相似 chunk",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=COLLECTION_NAME,
        help="ChromaDB collection 名稱",
    )
    return parser.parse_args()


def _preview(text: str, max_chars: int = 300) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[:max_chars]}..."


def _distance_to_similarity(distance: float | None) -> float | None:
    """將 Chroma 距離轉成可讀性較高的相似度分數（0~1，越大越相似）。"""
    if distance is None:
        return None
    return 1.0 / (1.0 + max(distance, 0.0))


def _safe_meta(metadata: dict[str, Any], key: str, default: str = "unknown") -> str:
    value = metadata.get(key, default)
    return str(value)


def main() -> None:
    args = _parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k 必須 > 0")

    store = ChromaVectorStore(
        persist_directory=VECTOR_DB_DIR,
        collection_name=args.collection_name,
    )

    results = store.query(query_text=args.query, top_k=args.top_k)

    print("=== Retrieval 測試結果（不含 LLM）===")
    print(f"query: {args.query}")
    print(f"collection: {args.collection_name}")
    print(f"top-k: {args.top_k}")
    print(f"ChromaDB 路徑: {Path(VECTOR_DB_DIR).resolve()}")
    print("-" * 100)

    if not results:
        print("查無結果，請先確認已執行 build_index 並成功寫入向量。")
        return

    for rank, item in enumerate(results, start=1):
        metadata = item.get("metadata", {})
        distance = item.get("distance")
        similarity = _distance_to_similarity(distance)
        source = _safe_meta(metadata, "source")
        page = _safe_meta(metadata, "page")
        text = str(item.get("text", ""))

        print(f"[Top {rank}]")
        if similarity is not None:
            print(f"- 相似度分數: {similarity:.6f}")
        else:
            print("- 相似度分數: N/A")
        print(f"- 來源檔名: {source}")
        print(f"- 頁碼: {page}")
        print(f"- 內容前 300 字: {_preview(text, 300)}")
        print("")


if __name__ == "__main__":
    main()

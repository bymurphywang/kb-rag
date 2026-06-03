"""CLI 測試 RAG：檢索 + 生成（不含 UI）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from kb_rag.config import COLLECTION_NAME, RETRIEVAL_TOP_K
from rag_engine import RAGEngine


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="測試 RAG 問答（CLI）")
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="問題內容",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=RETRIEVAL_TOP_K,
        help="檢索 top-k",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=COLLECTION_NAME,
        help="ChromaDB collection 名稱",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="關閉 LLM 重排序（僅用向量檢索順序），方便對照效果",
    )
    return parser.parse_args()


def _preview(text: str, max_chars: int = 300) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[:max_chars]}..."


def main() -> None:
    args = _parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k 必須 > 0")

    engine = RAGEngine(collection_name=args.collection_name)
    result = engine.answer(query=args.query, k=args.top_k, rerank=not args.no_rerank)

    print("=== RAG 測試結果 ===")
    print(f"問題：{args.query}")
    print("")

    print("【答案】")
    print(result["answer"])
    print("")

    print("【引用來源】")
    if not result["sources"]:
        print("- (無)")
    else:
        for item in result["sources"]:
            print(
                f"- [來源 {item['source_id']}] {item['source']} (第 {item['page']} 頁)"
            )
    print("")

    print("【檢索到的原文片段】")
    if not result["retrieved_chunks"]:
        print("- (無)")
    else:
        for chunk in result["retrieved_chunks"]:
            metadata = chunk["metadata"]
            source = str(metadata.get("source", "unknown.pdf"))
            page = metadata.get("page", "unknown")
            score = chunk.get("similarity")
            score_text = f"{score:.6f}" if score is not None else "N/A"
            print(
                f"- [來源 {chunk['source_id']}] score={score_text} "
                f"| {source} 第 {page} 頁"
            )
            print(f"  片段: {_preview(chunk['text'], 300)}")
    print("")

    print("【耗時】")
    print(f"- 重排序: {'開啟' if not args.no_rerank else '關閉'}")
    print(f"- 檢索耗時: {result['retrieval_time_sec']:.3f} 秒")
    print(f"- 重排耗時: {result['rerank_time_sec']:.3f} 秒")
    print(f"- 生成耗時: {result['generation_time_sec']:.3f} 秒")


if __name__ == "__main__":
    main()

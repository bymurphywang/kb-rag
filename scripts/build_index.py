"""建立向量索引流程：PDF -> 抽取 -> chunk -> 向量化 -> 寫入 ChromaDB。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from chunker import chunk_extracted_pages
from kb_rag.config import (
    COLLECTION_NAME,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION,
    PDF_DIR,
    VECTOR_DB_DIR,
)
from pdf_processor import extract_pdf_pages
from vector_store import ChromaVectorStore


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="建立 PDF 向量索引")
    parser.add_argument(
        "--pdf-dir",
        type=str,
        default=PDF_DIR.as_posix(),
        help="PDF 資料夾路徑（預設：data/pdfs）",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=COLLECTION_NAME,
        help="ChromaDB collection 名稱",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="每批向量化與寫入的 chunk 數量",
    )
    parser.add_argument(
        "--min-text-length",
        type=int,
        default=MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION,
        help="頁面直接抽取最小文字門檻，低於此值才跑 OCR",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help="chunk 字元長度",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=CHUNK_OVERLAP,
        help="chunk 重疊字元數",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="重建 collection（先清空再寫入）",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    pdf_dir = Path(args.pdf_dir).resolve()
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF 目錄不存在：{pdf_dir}")

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"找不到 PDF 檔案：{pdf_dir}")

    all_chunks: list[dict[str, Any]] = []
    processed_files = 0

    for pdf_path in tqdm(pdf_files, desc="PDF 抽取與切塊", unit="file"):
        pages = extract_pdf_pages(
            pdf_path=pdf_path,
            min_text_length=args.min_text_length,
        )
        chunks = chunk_extracted_pages(
            pages=pages,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )

        all_chunks.extend(chunks)
        processed_files += 1

    vector_store = ChromaVectorStore(
        persist_directory=VECTOR_DB_DIR,
        collection_name=args.collection_name,
    )
    if args.reset:
        vector_store.reset_collection()

    written_count = vector_store.add_chunks(
        chunks=all_chunks,
        batch_size=args.batch_size,
        show_progress=True,
    )

    print("\n=== 建立索引完成 ===")
    print(f"處理檔案數：{processed_files}")
    print(f"產生 chunk 數：{len(all_chunks)}")
    print(f"寫入向量數：{written_count}")
    print(f"目前 collection 總向量數：{vector_store.count()}")
    print(f"ChromaDB 路徑：{Path(VECTOR_DB_DIR).resolve()}")


if __name__ == "__main__":
    main()

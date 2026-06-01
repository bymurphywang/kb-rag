"""文字切塊模組：將頁面內容切成可向量化的 chunk。"""

from __future__ import annotations

from typing import TypedDict

from kb_rag.config import CHUNK_OVERLAP, CHUNK_SIZE


class ChunkedDocument(TypedDict):
    """單一 chunk 的標準資料格式。"""

    text: str
    source: str
    page: int
    extract_method: str
    chunk_index: int


def _normalize_text(text: str) -> str:
    """統一空白，避免切塊時受到換行與多空白影響。"""
    return " ".join(text.split())


def chunk_extracted_pages(
    pages: list[dict[str, object]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[ChunkedDocument]:
    """將 `pdf_processor` 的頁面結果切塊並保留 metadata。

    Args:
        pages: 由 `extract_pdf_pages()` 回傳的 list of dict
        chunk_size: 每塊字元數
        chunk_overlap: 相鄰 chunk 重疊字元數

    Returns:
        list[ChunkedDocument]
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必須 > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不可為負數")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必須小於 chunk_size")

    step = chunk_size - chunk_overlap
    all_chunks: list[ChunkedDocument] = []

    for page in pages:
        text = _normalize_text(str(page.get("text", "")))
        if not text:
            continue

        source = str(page.get("source", "unknown.pdf"))
        page_num = int(page.get("page", 0))
        extract_method = str(page.get("extract_method", "unknown"))

        chunk_idx = 0
        for start in range(0, len(text), step):
            chunk_text = text[start : start + chunk_size].strip()
            if not chunk_text:
                continue

            all_chunks.append(
                ChunkedDocument(
                    text=chunk_text,
                    source=source,
                    page=page_num,
                    extract_method=extract_method,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

    return all_chunks

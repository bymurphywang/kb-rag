"""文字切塊模組：將頁面內容切成可向量化的 chunk。

切塊改用 LangChain 的 `RecursiveCharacterTextSplitter`，優先沿著
段落 → 句子 → 詞的邊界切，避免把完整語意單位從中間硬切斷。
"""

from __future__ import annotations

from typing import TypedDict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from kb_rag.config import CHUNK_OVERLAP, CHUNK_SIZE


# 中英混雜文件的切割優先序：先試段落與換行，再退到中英文句末標點，
# 最後才退到逗號、空白與單一字元。上游已將換行壓成空白，因此句末
# 標點是實際發揮作用的主要邊界。
_SEPARATORS: list[str] = [
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    "! ",
    "? ",
    "; ",
    "，",
    ", ",
    " ",
    "",
]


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

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_SEPARATORS,
        length_function=len,
        keep_separator="end",  # 句末標點留在前一塊結尾，chunk 不以孤立標點開頭
    )

    all_chunks: list[ChunkedDocument] = []

    # 逐頁切塊：chunk 不跨頁，確保 [來源 N] 的頁碼精準可追溯。
    for page in pages:
        text = _normalize_text(str(page.get("text", "")))
        if not text:
            continue

        source = str(page.get("source", "unknown.pdf"))
        page_num = int(page.get("page", 0))
        extract_method = str(page.get("extract_method", "unknown"))

        chunk_idx = 0
        for piece in splitter.split_text(text):
            chunk_text = piece.strip()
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

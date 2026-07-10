"""PDF 混合抽取模組。

策略：
1) 先使用 PyMuPDF 直接抽文字
2) 若文字長度低於門檻，再針對該頁跑 RapidOCR
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TypedDict

import fitz
from rapidocr_onnxruntime import RapidOCR

from kb_rag.config import MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION


# OCR 引擎載入 ONNX 模型的成本高，採 lazy singleton：
# 第一次真的遇到需要 OCR 的頁面才初始化，且跨多份 PDF 共用。
_OCR_ENGINE: RapidOCR | None = None


def _get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


class ExtractedPage(TypedDict):
    """單頁抽取結果。"""

    text: str
    source: str
    page: int
    extract_method: str


def _normalize_text(text: str) -> str:
    """整理空白，避免多餘換行造成長度判斷失真。"""
    return " ".join(text.split())


def _extract_text_with_ocr(page: fitz.Page) -> str:
    """將頁面轉為影像後執行 OCR。"""
    ocr_engine = _get_ocr_engine()
    # 提高解析度可改善掃描檔的 OCR 辨識率
    pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)

    temp_image_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            temp_image_path = Path(temp_file.name)
        pix.save(temp_image_path.as_posix())

        ocr_result, _ = ocr_engine(temp_image_path.as_posix())
        if not ocr_result:
            return ""

        lines: list[str] = []
        for item in ocr_result:
            # RapidOCR 單行資料常見格式：
            # [box_points, text, score]
            if len(item) >= 2 and isinstance(item[1], str):
                lines.append(item[1])
        return _normalize_text(" ".join(lines))
    finally:
        if temp_image_path and temp_image_path.exists():
            temp_image_path.unlink()


def extract_pdf_pages(
    pdf_path: str | Path,
    min_text_length: int = MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION,
) -> list[ExtractedPage]:
    """抽取單一 PDF 每一頁內容，並回傳標準化結果。

    Args:
        pdf_path: PDF 檔案路徑
        min_text_length: 直接抽取文字最小長度門檻，低於此值才觸發 OCR

    Returns:
        list[ExtractedPage]: 每頁一筆資料，包含 text/source/page/extract_method
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 PDF：{path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"檔案不是 PDF：{path}")

    results: list[ExtractedPage] = []

    with fitz.open(path.as_posix()) as doc:
        for page_index, page in enumerate(doc):
            direct_text = _normalize_text(page.get_text("text"))
            direct_len = len(direct_text)

            if direct_len >= min_text_length:
                final_text = direct_text
                method = "pymupdf"
            else:
                ocr_text = _extract_text_with_ocr(page)
                # 低文字量頁面一律標記為 OCR 路徑；若 OCR 無結果則保留直接抽取文字兜底
                final_text = ocr_text or direct_text
                method = "rapidocr"

            results.append(
                ExtractedPage(
                    text=final_text,
                    source=path.name,
                    page=page_index + 1,  # 使用 1-based 頁碼便於對照 PDF
                    extract_method=method,
                )
            )

    return results

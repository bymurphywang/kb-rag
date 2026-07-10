"""pdf_processor 模組測試：直接抽取路徑與輸入驗證（不觸發 OCR 模型載入）。"""

import fitz
import pytest

from pdf_processor import _normalize_text, extract_pdf_pages


@pytest.fixture
def text_pdf(tmp_path):
    """建立一份兩頁、文字充足（不會觸發 OCR）的 PDF。"""
    path = tmp_path / "法規範例.pdf"
    doc = fitz.open()
    for i in range(2):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"Article {i + 1}: sample regulation text for direct extraction. " * 3,
        )
    doc.save(path.as_posix())
    doc.close()
    return path


def test_direct_extraction_uses_pymupdf(text_pdf):
    pages = extract_pdf_pages(text_pdf, min_text_length=40)

    assert len(pages) == 2
    for i, page in enumerate(pages):
        assert page["extract_method"] == "pymupdf"
        assert page["source"] == "法規範例.pdf"
        assert page["page"] == i + 1  # 1-based 頁碼
        assert "sample regulation" in page["text"]


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        extract_pdf_pages("不存在的檔案.pdf")


def test_non_pdf_extension_raises(tmp_path):
    txt = tmp_path / "not_pdf.txt"
    txt.write_text("hello")
    with pytest.raises(ValueError):
        extract_pdf_pages(txt)


def test_normalize_text_collapses_whitespace():
    assert _normalize_text("第一條\n  規定 \t內容") == "第一條 規定 內容"

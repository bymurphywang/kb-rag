"""chunker 模組測試：切塊尺寸、metadata 保留、跨頁隔離與參數驗證。"""

import pytest

from chunker import chunk_extracted_pages


def _page(text: str, source: str = "測試.pdf", page: int = 1) -> dict:
    return {"text": text, "source": source, "page": page, "extract_method": "pymupdf"}


def test_long_text_splits_within_chunk_size():
    text = "本校學生申請獎學金應符合下列條件。" * 100
    chunks = chunk_extracted_pages([_page(text)], chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= 200
        assert chunk["source"] == "測試.pdf"
        assert chunk["page"] == 1
        assert chunk["extract_method"] == "pymupdf"


def test_chunk_index_increments_per_page():
    text = "第一條規定內容。" * 60
    chunks = chunk_extracted_pages([_page(text)], chunk_size=150, chunk_overlap=30)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_chunks_do_not_cross_pages():
    pages = [
        _page("第一頁的內容。" * 50, page=1),
        _page("第二頁的內容。" * 50, page=2),
    ]
    chunks = chunk_extracted_pages(pages, chunk_size=150, chunk_overlap=30)

    for chunk in chunks:
        if chunk["page"] == 1:
            assert "第二頁" not in chunk["text"]
        else:
            assert "第一頁" not in chunk["text"]
    # 每頁的 chunk_index 各自從 0 起算
    first_page_indices = [c["chunk_index"] for c in chunks if c["page"] == 1]
    second_page_indices = [c["chunk_index"] for c in chunks if c["page"] == 2]
    assert first_page_indices[0] == 0
    assert second_page_indices[0] == 0


def test_empty_pages_are_skipped():
    chunks = chunk_extracted_pages([_page(""), _page("   ")])
    assert chunks == []


def test_short_text_returns_single_chunk():
    chunks = chunk_extracted_pages([_page("簡短內容。")], chunk_size=600, chunk_overlap=120)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "簡短內容。"


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 150)],
)
def test_invalid_parameters_raise(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        chunk_extracted_pages([_page("內容")], chunk_size=chunk_size, chunk_overlap=chunk_overlap)

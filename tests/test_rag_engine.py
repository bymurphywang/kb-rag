"""rag_engine 模組測試：純函式與參數驗證（不需要 Ollama / ChromaDB 服務）。"""

import pytest

from rag_engine import (
    RAGEngine,
    _distance_to_similarity,
    _extract_source_item,
    extract_cited_ids,
)


# ---- extract_cited_ids ----

def test_single_citation():
    assert extract_cited_ids("依規定辦理 [來源 1]。") == [1]

def test_merged_citation_in_one_bracket():
    assert extract_cited_ids("申請資格如下 [來源 1, 來源 4]。") == [1, 4]

def test_multiple_brackets_sorted_and_deduped():
    assert extract_cited_ids("金額 [來源 3]，期限 [來源 1]，另見 [來源 3]。") == [1, 3]

def test_no_citation_returns_empty():
    assert extract_cited_ids("無法在文件中找到相關資訊。") == []

def test_bracket_without_source_keyword_ignored():
    assert extract_cited_ids("第 [1] 條規定") == []


# ---- _distance_to_similarity ----

def test_distance_none_returns_none():
    assert _distance_to_similarity(None) is None

def test_distance_zero_is_full_similarity():
    assert _distance_to_similarity(0.0) == 1.0

def test_distance_one_is_half():
    assert _distance_to_similarity(1.0) == 0.5

def test_negative_distance_clamped():
    assert _distance_to_similarity(-5.0) == 1.0


# ---- _extract_source_item ----

def test_source_item_parses_int_page():
    item = _extract_source_item(2, {"source": "法規.pdf", "page": "3", "extract_method": "pymupdf"})
    assert item == {
        "source_id": 2,
        "source": "法規.pdf",
        "page": 3,
        "extract_method": "pymupdf",
    }

def test_source_item_falls_back_to_defaults():
    item = _extract_source_item(1, {})
    assert item["source"] == "unknown.pdf"
    assert item["page"] == "unknown"


# ---- RAGEngine ----

def test_invalid_retrieval_mode_raises():
    with pytest.raises(ValueError):
        RAGEngine(retrieval_mode="bogus")

def test_best_similarity_picks_max_and_ignores_none():
    chunks = [
        {"similarity": 0.4},
        {"similarity": None},
        {"similarity": 0.7},
    ]
    assert RAGEngine._best_similarity(chunks) == 0.7

def test_best_similarity_all_none_returns_none():
    assert RAGEngine._best_similarity([{"similarity": None}]) is None

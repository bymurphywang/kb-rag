"""bm25_index 模組測試：中英斷詞、BM25 查詢與 RRF 融合。"""

import pytest

from bm25_index import BM25Index, rrf_fuse, tokenize


def _entries(texts: list[str]) -> list[dict]:
    return [
        {"id": f"doc{i}", "text": text, "metadata": {"source": f"doc{i}.pdf"}}
        for i, text in enumerate(texts)
    ]


# ---- tokenize ----

def test_tokenize_chinese():
    tokens = tokenize("研究生獎助學金辦法")
    assert len(tokens) >= 2
    assert all(token.strip() for token in tokens)

def test_tokenize_mixed_language_lowercases():
    tokens = tokenize("Streamlit 介面與 RAG 問答")
    assert "streamlit" in tokens
    assert "rag" in tokens

def test_tokenize_filters_punctuation():
    assert tokenize("，。！？；：") == []


# ---- BM25Index ----

def test_query_ranks_keyword_match_first():
    index = BM25Index(
        _entries(
            [
                "宿舍保證金於離宿檢查合格後無息退還",
                "研究生獎助學金分為教學研究行政三種",
                "社團成立需要二十五人以上聯名發起",
            ]
        )
    )
    results = index.query("研究生獎助學金", top_k=3)
    assert results
    assert results[0]["id"] == "doc1"
    assert results[0]["score"] > 0

def test_query_no_overlap_returns_empty():
    index = BM25Index(_entries(["宿舍保證金規定", "社團活動辦法"]))
    assert index.query("cloud computing pricing", top_k=3) == []

def test_query_respects_top_k():
    # 查詢詞須只出現在部分文件（BM25 對出現在所有文件的詞 IDF 為負，視為無鑑別力）
    index = BM25Index(
        _entries(["獎學金甲組規定", "獎學金乙組規定", "宿舍網路", "社團活動", "請假規則"])
    )
    assert len(index.query("獎學金", top_k=2)) == 2

def test_query_empty_index_returns_empty():
    assert BM25Index([]).query("任何問題", top_k=3) == []

def test_query_invalid_top_k_raises():
    with pytest.raises(ValueError):
        BM25Index(_entries(["內容"])).query("內容", top_k=0)


# ---- rrf_fuse ----

def test_rrf_item_in_both_lists_ranks_first():
    vector = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    bm25 = [{"id": "d"}, {"id": "b"}]
    fused = rrf_fuse([vector, bm25], top_k=4)
    assert fused[0]["id"] == "b"  # 兩邊都出現，累加分數最高

def test_rrf_preserves_fields_from_first_list():
    vector = [{"id": "a", "distance": 0.3}]
    bm25 = [{"id": "a", "score": 9.9}]
    fused = rrf_fuse([vector, bm25], top_k=1)
    assert fused[0]["distance"] == 0.3  # 以先出現的向量結果為準
    assert "rrf_score" in fused[0]

def test_rrf_respects_top_k():
    lists = [[{"id": str(i)} for i in range(10)]]
    assert len(rrf_fuse(lists, top_k=3)) == 3

def test_rrf_invalid_top_k_raises():
    with pytest.raises(ValueError):
        rrf_fuse([[{"id": "a"}]], top_k=0)

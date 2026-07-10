"""reranker 模組測試：排序解析容錯與 LLM 失敗退回。"""

import pytest

from reranker import _parse_order, rerank_chunks


class FakeLLM:
    """回傳固定內容的假 LLM。"""

    def __init__(self, content: str):
        self.content_to_return = content
        self.invocations = 0

    def invoke(self, prompt: str):
        self.invocations += 1

        class _Response:
            content = self.content_to_return

        return _Response()


class ExplodingLLM:
    def invoke(self, prompt: str):
        raise RuntimeError("ollama down")


def _chunks(n: int) -> list[dict]:
    return [{"text": f"段落{i}"} for i in range(1, n + 1)]


# ---- _parse_order ----

def test_parse_order_clean_output():
    assert _parse_order("3,1,5,2,4", 5) == [3, 1, 5, 2, 4]

def test_parse_order_appends_missing_numbers_in_original_order():
    assert _parse_order("2,3", 4) == [2, 3, 1, 4]

def test_parse_order_ignores_out_of_range():
    assert _parse_order("7, 2", 3) == [2, 1, 3]

def test_parse_order_dedupes_keeping_first():
    assert _parse_order("2,2,1,2", 3) == [2, 1, 3]

def test_parse_order_tolerates_surrounding_text():
    assert _parse_order("排序結果為：3, 然後是 1，最後 2。", 3) == [3, 1, 2]

def test_parse_order_garbage_falls_back_to_identity():
    assert _parse_order("完全沒有數字", 3) == [1, 2, 3]


# ---- rerank_chunks ----

def test_rerank_reorders_by_llm_output():
    chunks = _chunks(3)
    result = rerank_chunks("問題", chunks, FakeLLM("2,3,1"), top_k=3)
    assert [c["text"] for c in result] == ["段落2", "段落3", "段落1"]

def test_rerank_truncates_to_top_k():
    chunks = _chunks(5)
    result = rerank_chunks("問題", chunks, FakeLLM("5,4,3,2,1"), top_k=2)
    assert [c["text"] for c in result] == ["段落5", "段落4"]

def test_rerank_falls_back_to_original_order_on_llm_error():
    chunks = _chunks(4)
    result = rerank_chunks("問題", chunks, ExplodingLLM(), top_k=3)
    assert [c["text"] for c in result] == ["段落1", "段落2", "段落3"]

def test_rerank_single_chunk_skips_llm():
    llm = FakeLLM("1")
    result = rerank_chunks("問題", _chunks(1), llm, top_k=3)
    assert len(result) == 1
    assert llm.invocations == 0

def test_rerank_empty_chunks_returns_empty():
    assert rerank_chunks("問題", [], FakeLLM("1"), top_k=3) == []

def test_rerank_invalid_top_k_raises():
    with pytest.raises(ValueError):
        rerank_chunks("問題", _chunks(2), FakeLLM("1,2"), top_k=0)

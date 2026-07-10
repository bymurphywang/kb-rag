"""vector_store 模組測試：chunk ID 生成的穩定性與唯一性。"""

from vector_store import ChromaVectorStore


def test_build_id_is_deterministic():
    id_a = ChromaVectorStore._build_id("法規.pdf", 1, 0, "內容文字")
    id_b = ChromaVectorStore._build_id("法規.pdf", 1, 0, "內容文字")
    assert id_a == id_b


def test_build_id_differs_by_text():
    id_a = ChromaVectorStore._build_id("法規.pdf", 1, 0, "內容甲")
    id_b = ChromaVectorStore._build_id("法規.pdf", 1, 0, "內容乙")
    assert id_a != id_b


def test_build_id_differs_by_position():
    id_a = ChromaVectorStore._build_id("法規.pdf", 1, 0, "內容")
    id_b = ChromaVectorStore._build_id("法規.pdf", 2, 0, "內容")
    id_c = ChromaVectorStore._build_id("法規.pdf", 1, 1, "內容")
    assert len({id_a, id_b, id_c}) == 3


def test_build_id_embeds_readable_prefix():
    chunk_id = ChromaVectorStore._build_id("法規.pdf", 3, 2, "內容")
    assert chunk_id.startswith("法規.pdf:3:2:")

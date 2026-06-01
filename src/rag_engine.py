"""RAG 問答核心：檢索 + 生成。"""

from __future__ import annotations

import re
import time
from typing import Any, TypedDict

from langchain_ollama import ChatOllama

from kb_rag.config import COLLECTION_NAME, LLM_MODEL_NAME, RETRIEVAL_TOP_K, VECTOR_DB_DIR
from vector_store import ChromaVectorStore


class RetrievedChunk(TypedDict):
    """檢索結果格式。"""

    rank: int
    source_id: int
    similarity: float | None
    text: str
    metadata: dict[str, Any]


class SourceItem(TypedDict):
    """來源清單格式。"""

    source_id: int
    source: str
    page: int | str
    extract_method: str


class AnswerResult(TypedDict):
    """對外回傳格式。"""

    answer: str
    sources: list[SourceItem]
    retrieved_chunks: list[RetrievedChunk]
    retrieval_time_sec: float
    generation_time_sec: float


def _distance_to_similarity(distance: float | None) -> float | None:
    if distance is None:
        return None
    return 1.0 / (1.0 + max(distance, 0.0))


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _extract_source_item(source_id: int, metadata: dict[str, Any]) -> SourceItem:
    page_raw = metadata.get("page", "unknown")
    page: int | str
    try:
        page = int(page_raw)
    except (TypeError, ValueError):
        page = str(page_raw)

    return SourceItem(
        source_id=source_id,
        source=str(metadata.get("source", "unknown.pdf")),
        page=page,
        extract_method=str(metadata.get("extract_method", "unknown")),
    )


class RAGEngine:
    """封裝 RAG 問答流程。"""

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        llm_model_name: str = LLM_MODEL_NAME,
    ) -> None:
        self.vector_store = ChromaVectorStore(
            persist_directory=VECTOR_DB_DIR,
            collection_name=collection_name,
        )
        self.llm = ChatOllama(model=llm_model_name)

    def retrieve(self, query: str, k: int = RETRIEVAL_TOP_K) -> list[RetrievedChunk]:
        """從 ChromaDB 取 top-k chunk。"""
        if not query.strip():
            raise ValueError("query 不可為空")
        if k <= 0:
            raise ValueError("k 必須 > 0")

        raw_results = self.vector_store.query(query_text=query, top_k=k)
        chunks: list[RetrievedChunk] = []

        for idx, item in enumerate(raw_results, start=1):
            metadata = dict(item.get("metadata", {}))
            chunks.append(
                RetrievedChunk(
                    rank=idx,
                    source_id=idx,  # 與 prompt 的 [來源 N] 對齊
                    similarity=_distance_to_similarity(item.get("distance")),
                    text=_normalize_text(str(item.get("text", ""))),
                    metadata=metadata,
                )
            )
        return chunks

    def generate(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        """根據檢索結果組 prompt，呼叫 LLM 生成答案。"""
        if not retrieved_chunks:
            return "無法在文件中找到相關資訊。"

        context_blocks: list[str] = []
        for chunk in retrieved_chunks:
            source_item = _extract_source_item(chunk["source_id"], chunk["metadata"])
            context_blocks.append(
                (
                    f"[來源 {source_item['source_id']}]\n"
                    f"檔名: {source_item['source']}\n"
                    f"頁碼: {source_item['page']}\n"
                    f"抽取方式: {source_item['extract_method']}\n"
                    f"內容: {chunk['text']}"
                )
            )

        context_text = "\n\n".join(context_blocks)
        prompt = f"""
你是企業知識庫問答助理。請嚴格遵守以下規則：
1. 只能根據我提供的 context 回答，不可使用外部知識或自行腦補。
2. 若 context 無法支持答案，請直接回答：「無法在文件中找到相關資訊」。
3. 回答中若有引用資訊，請使用 [來源 N] 標註（例如：[來源 1]）。
4. 請使用繁體中文，回答要精簡清楚。

問題：
{query}

Context：
{context_text}
""".strip()

        response = self.llm.invoke(prompt)
        return str(response.content).strip()

    def answer(self, query: str, k: int = RETRIEVAL_TOP_K) -> AnswerResult:
        """對外介面：先檢索，再生成，回傳答案與來源清單。"""
        retrieval_start = time.perf_counter()
        retrieved_chunks = self.retrieve(query=query, k=k)
        retrieval_time_sec = time.perf_counter() - retrieval_start

        generation_start = time.perf_counter()
        answer_text = self.generate(query=query, retrieved_chunks=retrieved_chunks)
        generation_time_sec = time.perf_counter() - generation_start

        source_map: dict[int, SourceItem] = {}
        for chunk in retrieved_chunks:
            source_id = int(chunk["source_id"])
            source_map[source_id] = _extract_source_item(source_id, chunk["metadata"])

        # 優先只保留答案中有引用到的來源；若模型未標註，則退回全部檢索來源
        cited_ids = [int(x) for x in re.findall(r"\[來源\s*(\d+)\]", answer_text)]
        unique_cited_ids = sorted(set(cited_ids))

        if unique_cited_ids:
            sources = [source_map[i] for i in unique_cited_ids if i in source_map]
        else:
            sources = [source_map[i] for i in sorted(source_map.keys())]

        return AnswerResult(
            answer=answer_text,
            sources=sources,
            retrieved_chunks=retrieved_chunks,
            retrieval_time_sec=retrieval_time_sec,
            generation_time_sec=generation_time_sec,
        )

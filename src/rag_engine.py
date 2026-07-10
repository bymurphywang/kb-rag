"""RAG 問答核心：檢索 + 生成（含多輪改寫與 streaming）。"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator, Sequence
from typing import Any, TypedDict

from langchain_ollama import ChatOllama

from bm25_index import BM25Index, rrf_fuse
from kb_rag.config import (
    COLLECTION_NAME,
    LLM_MODEL_NAME,
    OLLAMA_BASE_URL,
    RERANK_CANDIDATE_K,
    RERANK_ENABLED,
    RETRIEVAL_MIN_SIMILARITY,
    RETRIEVAL_MODE,
    RETRIEVAL_TOP_K,
    VECTOR_DB_DIR,
)
from reranker import rerank_chunks
from vector_store import ChromaVectorStore


# 找不到相關資訊時的統一回覆
NO_ANSWER_MESSAGE = "無法在文件中找到相關資訊。"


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
    condense_time_sec: float
    retrieval_time_sec: float
    rerank_time_sec: float
    generation_time_sec: float


# 多輪對話歷史：(role, content) 序列或 {"role","content"} dict 序列
HistoryItem = Sequence[str] | dict[str, str]


def _distance_to_similarity(distance: float | None) -> float | None:
    if distance is None:
        return None
    return 1.0 / (1.0 + max(distance, 0.0))


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def extract_cited_ids(answer_text: str) -> list[int]:
    """從答案中解析被引用的來源編號。

    模型常把多個來源寫在同一個括號（例如 [來源 1, 來源 4]），因此先抓出
    含「來源」的括號區塊，再從區塊內撈出所有數字，避免漏抓。
    """
    cited_ids: list[int] = []
    for block in re.findall(r"\[[^\]]*來源[^\]]*\]", answer_text):
        cited_ids.extend(int(n) for n in re.findall(r"\d+", block))
    return sorted(set(cited_ids))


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
        rerank_enabled: bool = RERANK_ENABLED,
        rerank_candidate_k: int = RERANK_CANDIDATE_K,
        min_similarity: float = RETRIEVAL_MIN_SIMILARITY,
        retrieval_mode: str = RETRIEVAL_MODE,
    ) -> None:
        if retrieval_mode not in ("vector", "hybrid"):
            raise ValueError(f"retrieval_mode 必須是 vector 或 hybrid：{retrieval_mode}")

        self.vector_store = ChromaVectorStore(
            persist_directory=VECTOR_DB_DIR,
            collection_name=collection_name,
        )
        # temperature=0：讓重排與生成盡量穩定、可重現，降低隨機亂編
        self.llm = ChatOllama(model=llm_model_name, temperature=0, base_url=OLLAMA_BASE_URL)
        self.rerank_enabled = rerank_enabled
        self.rerank_candidate_k = rerank_candidate_k
        self.min_similarity = min_similarity
        self.retrieval_mode = retrieval_mode

        # hybrid 模式：啟動時從向量庫既有內容重建 in-memory BM25 索引
        # （語料規模下毫秒級，不需另外持久化）
        self.bm25_index: BM25Index | None = None
        if retrieval_mode == "hybrid":
            self.bm25_index = BM25Index(self.vector_store.get_all_entries())

    @staticmethod
    def _best_similarity(chunks: list[RetrievedChunk]) -> float | None:
        """回傳候選中最高的相似度；若全部無分數則回 None（無法判斷時不擋）。"""
        sims = [c["similarity"] for c in chunks if c.get("similarity") is not None]
        return max(sims) if sims else None

    def _query_candidates(self, query: str, k: int) -> list[dict[str, Any]]:
        """依檢索模式取候選：純向量，或向量 + BM25 以 RRF 融合。

        融合時向量結果排在第一個清單，讓同一 chunk 保留向量的 distance
        欄位；BM25 獨有的 chunk 沒有 distance，相似度會是 None。
        """
        vector_results = [dict(r) for r in self.vector_store.query(query_text=query, top_k=k)]
        if self.retrieval_mode != "hybrid" or self.bm25_index is None:
            return vector_results

        bm25_results = [dict(r) for r in self.bm25_index.query(query_text=query, top_k=k)]
        return rrf_fuse([vector_results, bm25_results], top_k=k)

    def retrieve(self, query: str, k: int = RETRIEVAL_TOP_K) -> list[RetrievedChunk]:
        """從知識庫取 top-k chunk（依 retrieval_mode 決定檢索策略）。"""
        if not query.strip():
            raise ValueError("query 不可為空")
        if k <= 0:
            raise ValueError("k 必須 > 0")

        raw_results = self._query_candidates(query=query, k=k)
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

    def condense_query(self, history: Sequence[HistoryItem], question: str) -> str:
        """把多輪對話中的追問改寫成可獨立檢索的完整問題。

        沒有歷史時直接回傳原問題；LLM 改寫失敗也退回原問題，
        確保多輪功能故障時系統仍可用（退化成單輪）。
        """
        if not history:
            return question

        lines: list[str] = []
        for item in history:
            if isinstance(item, dict):
                role, content = item.get("role", ""), item.get("content", "")
            else:
                role, content = item[0], item[1]
            content = " ".join(str(content).split())
            if len(content) > 300:
                content = f"{content[:300]}..."
            label = "使用者" if role == "user" else "助理"
            lines.append(f"{label}：{content}")
        history_text = "\n".join(lines)

        prompt = f"""你是問題改寫助手。根據以下對話歷史，把使用者的最新問題改寫成一個不依賴上下文、可獨立理解的完整問題。
- 保留原問題的語言與意圖，補上歷史中被省略的主詞或對象
- 若最新問題本身已經獨立完整，直接原樣輸出
- 只輸出改寫後的問題，不要輸出任何其他文字

對話歷史：
{history_text}

最新問題：
{question}""".strip()

        try:
            response = self.llm.invoke(prompt)
            rewritten = str(response.content).strip().strip("「」\"'")
            return rewritten or question
        except Exception:
            return question

    def _build_prompt(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        """把問題與檢索片段組成含防幻覺規則的生成 prompt。"""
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
1. 只能根據以下 context 回答，不可使用外部知識，不可推測或自行腦補。
2. 機構名稱、學校、人名、日期、金額、百分比、名次、條號等具體資訊，只能照抄 context 中出現的文字；context 沒有提到的，一律不要寫出，更不可自行填入或改寫。
3. 若問題中提到的學校、機構或人名並未出現在 context 中，請明確指出「文件並非關於該對象」，並改用 context 中實際出現的名稱回答，切勿沿用問題中的名稱。
4. 若 context 無法支持答案，請直接回答：「無法在文件中找到相關資訊」，不要勉強作答。
5. 請盡量完整列出 context 中與問題相關的具體條件與數字（例如資格門檻、成績要求、金額、百分比、名次），不要只給概括描述。
6. 引用資訊時請使用 [來源 N] 標註；引用多筆時請逐一標註（例如 [來源 1][來源 3]）。
7. 請使用繁體中文，條理清楚、精簡，且不得超出 context 內容。

問題：
{query}

Context：
{context_text}
""".strip()
        return prompt

    def generate(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        """根據檢索結果組 prompt，呼叫 LLM 生成答案。"""
        if not retrieved_chunks:
            return NO_ANSWER_MESSAGE
        response = self.llm.invoke(self._build_prompt(query, retrieved_chunks))
        return str(response.content).strip()

    def _prepare_chunks(
        self,
        query: str,
        k: int,
        rerank: bool | None,
    ) -> tuple[list[RetrievedChunk], float, float, bool]:
        """檢索 + 相關度門檻 + 重排 + 重新編號（answer 與 answer_stream 共用）。

        Returns:
            (最終 chunks, 檢索耗時, 重排耗時, 是否被門檻擋下)
        """
        use_rerank = self.rerank_enabled if rerank is None else rerank

        # 啟用重排時先取較多候選，給重排器篩選空間；候選數至少要 >= k
        candidate_k = max(self.rerank_candidate_k, k) if use_rerank else k

        retrieval_start = time.perf_counter()
        retrieved_chunks = self.retrieve(query=query, k=candidate_k)
        retrieval_time_sec = time.perf_counter() - retrieval_start

        # 相關度門檻：最佳相似度太低代表知識庫沒有相關內容，直接拒答，
        # 不浪費重排與生成時間，也避免硬抓離題段落產生答非所問。
        best_similarity = self._best_similarity(retrieved_chunks)
        if (
            self.min_similarity > 0
            and best_similarity is not None
            and best_similarity < self.min_similarity
        ):
            return [], retrieval_time_sec, 0.0, True

        rerank_time_sec = 0.0
        if use_rerank and len(retrieved_chunks) > 1:
            rerank_start = time.perf_counter()
            retrieved_chunks = rerank_chunks(
                query=query,
                chunks=retrieved_chunks,  # type: ignore[arg-type]
                llm=self.llm,
                top_k=k,
            )
            rerank_time_sec = time.perf_counter() - rerank_start
        else:
            retrieved_chunks = retrieved_chunks[:k]

        # 重排後重新編號，使 rank 與 [來源 N] 對齊最終呈現順序
        for new_id, chunk in enumerate(retrieved_chunks, start=1):
            chunk["rank"] = new_id
            chunk["source_id"] = new_id

        return retrieved_chunks, retrieval_time_sec, rerank_time_sec, False

    @staticmethod
    def _resolve_sources(
        answer_text: str, retrieved_chunks: list[RetrievedChunk]
    ) -> list[SourceItem]:
        """優先只保留答案中有引用到的來源；若模型未標註，退回全部檢索來源。"""
        source_map: dict[int, SourceItem] = {}
        for chunk in retrieved_chunks:
            source_id = int(chunk["source_id"])
            source_map[source_id] = _extract_source_item(source_id, chunk["metadata"])

        unique_cited_ids = extract_cited_ids(answer_text)
        if unique_cited_ids:
            return [source_map[i] for i in unique_cited_ids if i in source_map]
        return [source_map[i] for i in sorted(source_map.keys())]

    def answer(
        self,
        query: str,
        k: int = RETRIEVAL_TOP_K,
        rerank: bool | None = None,
        history: Sequence[HistoryItem] | None = None,
    ) -> AnswerResult:
        """對外介面：（多輪時先改寫問題）檢索、重排、生成，回傳答案與來源。

        Args:
            query: 使用者問題
            k: 最終用於生成的段落數
            rerank: 是否啟用 LLM 重排；None 代表沿用建立 engine 時的預設值
            history: 多輪對話歷史；提供時會先把追問改寫成獨立問題再檢索
        """
        condense_start = time.perf_counter()
        standalone_query = self.condense_query(history or [], query)
        condense_time_sec = time.perf_counter() - condense_start if history else 0.0

        retrieved_chunks, retrieval_time_sec, rerank_time_sec, gated = self._prepare_chunks(
            query=standalone_query, k=k, rerank=rerank
        )

        if gated or not retrieved_chunks:
            return AnswerResult(
                answer=NO_ANSWER_MESSAGE,
                sources=[],
                retrieved_chunks=[],
                condense_time_sec=condense_time_sec,
                retrieval_time_sec=retrieval_time_sec,
                rerank_time_sec=rerank_time_sec,
                generation_time_sec=0.0,
            )

        generation_start = time.perf_counter()
        answer_text = self.generate(query=standalone_query, retrieved_chunks=retrieved_chunks)
        generation_time_sec = time.perf_counter() - generation_start

        return AnswerResult(
            answer=answer_text,
            sources=self._resolve_sources(answer_text, retrieved_chunks),
            retrieved_chunks=retrieved_chunks,
            condense_time_sec=condense_time_sec,
            retrieval_time_sec=retrieval_time_sec,
            rerank_time_sec=rerank_time_sec,
            generation_time_sec=generation_time_sec,
        )

    def answer_stream(
        self,
        query: str,
        k: int = RETRIEVAL_TOP_K,
        rerank: bool | None = None,
        history: Sequence[HistoryItem] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """streaming 版 answer：邊生成邊輸出，最後帶完整結果。

        Yields:
            {"type": "delta", "text": str}    生成中的文字增量
            {"type": "result", "result": AnswerResult}  最後一筆，含來源與耗時
        """
        condense_start = time.perf_counter()
        standalone_query = self.condense_query(history or [], query)
        condense_time_sec = time.perf_counter() - condense_start if history else 0.0

        retrieved_chunks, retrieval_time_sec, rerank_time_sec, gated = self._prepare_chunks(
            query=standalone_query, k=k, rerank=rerank
        )

        if gated or not retrieved_chunks:
            yield {"type": "delta", "text": NO_ANSWER_MESSAGE}
            yield {
                "type": "result",
                "result": AnswerResult(
                    answer=NO_ANSWER_MESSAGE,
                    sources=[],
                    retrieved_chunks=[],
                    condense_time_sec=condense_time_sec,
                    retrieval_time_sec=retrieval_time_sec,
                    rerank_time_sec=rerank_time_sec,
                    generation_time_sec=0.0,
                ),
            }
            return

        prompt = self._build_prompt(standalone_query, retrieved_chunks)
        generation_start = time.perf_counter()
        parts: list[str] = []
        for message_chunk in self.llm.stream(prompt):
            delta = str(message_chunk.content)
            if delta:
                parts.append(delta)
                yield {"type": "delta", "text": delta}
        generation_time_sec = time.perf_counter() - generation_start
        answer_text = "".join(parts).strip()

        yield {
            "type": "result",
            "result": AnswerResult(
                answer=answer_text,
                sources=self._resolve_sources(answer_text, retrieved_chunks),
                retrieved_chunks=retrieved_chunks,
                condense_time_sec=condense_time_sec,
                retrieval_time_sec=retrieval_time_sec,
                rerank_time_sec=rerank_time_sec,
                generation_time_sec=generation_time_sec,
            ),
        }

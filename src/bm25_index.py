"""BM25 稀疏檢索與 RRF 融合模組。

向量檢索擅長語意相近但字面不同的查詢；BM25 擅長專有名詞、金額、條號等
精確字面匹配。hybrid 檢索同時跑兩者，再以 Reciprocal Rank Fusion（RRF）
融合排名，兼顧兩種訊號。

中文斷詞刻意不用 jieba：其詞典以簡體為主，繁體詞彙的切分不穩定（例如
「獎學金」單獨出現切成一個詞、在句中卻切成「獎學/金甲」），會讓查詢與
文件的 token 對不上而漏召回。改採 CJK 字元 bigram（Lucene CJKAnalyzer
的做法）：切分完全確定性、不依賴詞典，對繁體法規語料更穩健；英數字則
維持整個單詞為一個 token。
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from rank_bm25 import BM25Okapi


class BM25Result(TypedDict):
    """BM25 查詢回傳格式（欄位對齊 vector_store.QueryResult，便於融合）。"""

    id: str
    text: str
    metadata: dict[str, Any]
    score: float


# 英數字整詞為一個 token；CJK 連續區段另行切 bigram
_SEGMENT_PATTERN = re.compile(r"[a-z0-9]+|[一-鿿]+")


def tokenize(text: str) -> list[str]:
    """中英混雜文字斷詞：英數字整詞、CJK 字元 bigram、忽略標點。"""
    tokens: list[str] = []
    for match in _SEGMENT_PATTERN.finditer(text.lower()):
        segment = match.group()
        if segment[0].isascii():
            tokens.append(segment)
        elif len(segment) == 1:
            tokens.append(segment)
        else:
            tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))
    return tokens


class BM25Index:
    """對一批 chunk 建立 in-memory BM25 索引。

    語料規模（數百至數千 chunk）下建索引只需毫秒級，因此直接在
    engine 啟動時從向量庫的既有內容重建，不另外持久化。
    """

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        """entries: 每筆需含 id / text / metadata。"""
        self.entries = entries
        corpus = [tokenize(str(entry["text"])) for entry in entries]
        # BM25Okapi 不接受全空語料；至少放一個 placeholder token 避免除零
        self._bm25 = BM25Okapi(corpus if any(corpus) else [["_"]])

    def query(self, query_text: str, top_k: int) -> list[BM25Result]:
        if top_k <= 0:
            raise ValueError("top_k 必須 > 0")
        if not self.entries:
            return []

        tokens = tokenize(query_text)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(self.entries)), key=lambda i: scores[i], reverse=True)

        results: list[BM25Result] = []
        for i in ranked[:top_k]:
            if scores[i] <= 0:
                break  # 分數 0 代表完全沒有詞面重疊，不值得納入
            entry = self.entries[i]
            results.append(
                BM25Result(
                    id=str(entry["id"]),
                    text=str(entry["text"]),
                    metadata=dict(entry.get("metadata", {})),
                    score=float(scores[i]),
                )
            )
        return results


def rrf_fuse(
    ranked_lists: list[list[dict[str, Any]]],
    top_k: int,
    k: int = 60,
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion：把多個排名清單融合成一個。

    每個項目的分數為 sum(1 / (k + rank))，rank 從 1 起算；同一 id 出現在
    多個清單會累加，因此同時被向量與 BM25 找到的 chunk 會被推前。

    Args:
        ranked_lists: 多個排名清單，項目需含 "id"
        top_k: 融合後保留的數量
        k: RRF 平滑常數（慣例值 60）

    Returns:
        融合後的項目清單。同一 id 以先出現的清單版本為準（保留其欄位，
        例如向量結果的 distance），並附加 "rrf_score"。
    """
    if top_k <= 0:
        raise ValueError("top_k 必須 > 0")

    scores: dict[str, float] = {}
    first_seen: dict[str, dict[str, Any]] = {}

    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            item_id = str(item["id"])
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
            if item_id not in first_seen:
                first_seen[item_id] = item

    fused_ids = sorted(scores, key=lambda item_id: scores[item_id], reverse=True)

    fused: list[dict[str, Any]] = []
    for item_id in fused_ids[:top_k]:
        item = dict(first_seen[item_id])
        item["rrf_score"] = scores[item_id]
        fused.append(item)
    return fused

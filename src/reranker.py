"""LLM 重排序模組：用 gemma3:4b 對檢索候選做相關度重排。

向量檢索回傳的 top-k 只看「語意距離」，有時最相關的段落不一定排在最前面。
這裡用既有的 LLM（gemma3:4b）做一次 listwise 重排：把候選段落一起交給模型，
請它依與問題的相關程度排序，再取前 top_k 段。
"""

from __future__ import annotations

import re
from typing import Any


def _preview(text: str, max_chars: int) -> str:
    """壓縮空白並截斷，控制送進 LLM 的 prompt 長度與延遲。"""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[:max_chars]}..."


def _parse_order(content: str, n: int) -> list[int]:
    """解析模型輸出的排序編號。

    容錯做法：抓出所有 1~n 範圍內的整數、去重保留先後順序；模型沒提到的編號
    則依原始順序補在後面，確保任何候選都不會因模型漏列而被丟掉。
    """
    seen: set[int] = set()
    order: list[int] = []
    for token in re.findall(r"\d+", content):
        idx = int(token)
        if 1 <= idx <= n and idx not in seen:
            seen.add(idx)
            order.append(idx)
    for i in range(1, n + 1):
        if i not in seen:
            order.append(i)
    return order


def rerank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    llm: Any,
    top_k: int,
    preview_chars: int = 300,
) -> list[dict[str, Any]]:
    """用 LLM 對候選 chunk 重排，回傳重排後的前 top_k 段。

    Args:
        query: 使用者問題
        chunks: 向量檢索回來的候選（每段為含 "text" 的 dict）
        llm: 可呼叫 `.invoke(prompt)` 的 LLM（此處為 gemma3:4b 的 ChatOllama）
        top_k: 重排後要保留的段落數
        preview_chars: 每段送進 LLM 的預覽字數上限

    Returns:
        重排後的 chunk list（長度為 min(top_k, len(chunks))）。
        若候選過少或 LLM 失敗，安全退回原始順序。
    """
    if top_k <= 0:
        raise ValueError("top_k 必須 > 0")
    if not chunks:
        return []
    # 只有一段（或更少）時無需重排
    if len(chunks) <= 1:
        return chunks[:top_k]

    blocks = [
        f"[{i}] {_preview(str(chunk.get('text', '')), preview_chars)}"
        for i, chunk in enumerate(chunks, start=1)
    ]
    candidates_text = "\n".join(blocks)

    prompt = f"""你是檢索結果排序助手。下面有一個使用者問題，以及 {len(chunks)} 段候選文件。
請依「每段內容與問題的相關程度」由高到低排序。最能直接回答問題的段落排最前面。

問題：
{query}

候選段落：
{candidates_text}

請只輸出排序後的段落編號，以逗號分隔（例如：3,1,5,2,4），不要輸出任何其他文字或說明。""".strip()

    try:
        response = llm.invoke(prompt)
        content = str(getattr(response, "content", response))
    except Exception:
        # LLM 重排失敗時不應讓整個問答中斷，退回原始向量排序
        return chunks[:top_k]

    order = _parse_order(content, len(chunks))
    reranked = [chunks[i - 1] for i in order]
    return reranked[:top_k]

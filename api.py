"""FastAPI 服務層：把 RAG 問答能力以 REST API 對外提供。

與 Streamlit UI（app.py）平行的另一個入口，共用同一個 RAGEngine。
啟動方式：
    uv run uvicorn api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from kb_rag.config import RETRIEVAL_TOP_K
from rag_engine import RAGEngine

_engine: RAGEngine | None = None


def get_engine() -> RAGEngine:
    assert _engine is not None, "engine 尚未初始化"
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """啟動時建立 engine（載入向量庫連線與 LLM 設定），關閉時無需清理。"""
    global _engine
    _engine = RAGEngine()
    yield


app = FastAPI(
    title="kb-rag API",
    description="校園法規知識庫問答（RAG）REST API",
    version="0.1.0",
    lifespan=lifespan,
)


class HistoryMessage(BaseModel):
    role: str = Field(description="user 或 assistant")
    content: str


class AskRequest(BaseModel):
    query: str = Field(min_length=1, description="使用者問題")
    top_k: int = Field(default=RETRIEVAL_TOP_K, ge=1, le=20, description="最終用於生成的片段數")
    rerank: bool | None = Field(default=None, description="是否啟用 LLM 重排；null 沿用預設")
    history: list[HistoryMessage] = Field(
        default_factory=list,
        description="多輪對話歷史（依時間序）；提供時會先把追問改寫成獨立問題再檢索",
    )


class SourceModel(BaseModel):
    source_id: int
    source: str
    page: int | str
    extract_method: str


class ChunkModel(BaseModel):
    rank: int
    source_id: int
    similarity: float | None
    text: str
    metadata: dict[str, Any]


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceModel]
    retrieved_chunks: list[ChunkModel]
    condense_time_sec: float
    retrieval_time_sec: float
    rerank_time_sec: float
    generation_time_sec: float


@app.get("/health")
def health() -> dict[str, Any]:
    """服務健康檢查：回報向量庫內的 chunk 數。"""
    engine = get_engine()
    return {"status": "ok", "indexed_chunks": engine.vector_store.count()}


def _history_pairs(request: AskRequest) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in request.history]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """問答：檢索（+門檻、重排）後生成含引用的答案；帶 history 即為多輪。"""
    engine = get_engine()
    try:
        result = engine.answer(
            query=request.query,
            k=request.top_k,
            rerank=request.rerank,
            history=_history_pairs(request),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return AskResponse(**result)


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """streaming 問答（Server-Sent Events）。

    事件格式：`data: {"type": "delta", "text": ...}` 逐段輸出生成文字，
    最後一筆 `data: {"type": "result", "result": {...}}` 含來源與耗時。
    """
    engine = get_engine()

    def event_stream():
        try:
            for event in engine.answer_stream(
                query=request.query,
                k=request.top_k,
                rerank=request.rerank,
                history=_history_pairs(request),
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except ValueError as exc:
            yield f'data: {json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False)}\n\n'

    return StreamingResponse(event_stream(), media_type="text/event-stream")

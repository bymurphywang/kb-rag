"""Streamlit 介面：多輪對話式 RAG 問答入口。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from kb_rag.config import (
    COLLECTION_NAME,
    PDF_DIR,
    RERANK_ENABLED,
    RETRIEVAL_MODE,
    RETRIEVAL_TOP_K,
)
from rag_engine import RAGEngine

# 多輪對話時，送給問題改寫的歷史輪數上限（一問一答算兩則）
MAX_HISTORY_MESSAGES = 6


@st.cache_resource
def get_engine(collection_name: str, retrieval_mode: str) -> RAGEngine:
    """快取 RAG engine，避免每次互動重建連線與 BM25 索引。"""
    return RAGEngine(collection_name=collection_name, retrieval_mode=retrieval_mode)


def list_pdf_files() -> list[Path]:
    return sorted(PDF_DIR.glob("*.pdf"))


def rebuild_index() -> tuple[bool, str]:
    """呼叫既有腳本重建索引。"""
    cmd = [
        sys.executable,
        (PROJECT_ROOT / "scripts" / "build_index.py").as_posix(),
        "--reset",
        "--collection-name",
        COLLECTION_NAME,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
    return result.returncode == 0, output.strip()


def render_sources(message: dict[str, Any]) -> None:
    """在助理訊息下方渲染可展開的來源區。"""
    sources = message.get("sources") or []
    chunks = message.get("retrieved_chunks") or []
    if not sources:
        return

    for source in sources:
        header = f"[來源 {source['source_id']}] {source['source']}（第 {source['page']} 頁）"
        with st.expander(header, expanded=False):
            st.caption(f"抽取方式：{source['extract_method']}")
            related = [c for c in chunks if c["source_id"] == source["source_id"]]
            if not related:
                st.write("（無對應片段）")
                continue
            for idx, chunk in enumerate(related, start=1):
                similarity = chunk.get("similarity")
                score_text = f"{similarity:.6f}" if similarity is not None else "BM25 命中"
                st.markdown(f"**片段 {idx}**（相似度：{score_text}）")
                st.write(chunk["text"])

    timings = message.get("timings")
    if timings:
        st.caption(
            f"檢索 {timings['retrieval']:.2f}s ｜ 重排 {timings['rerank']:.2f}s ｜ "
            f"生成 {timings['generation']:.2f}s"
        )


def main() -> None:
    st.set_page_config(page_title="校園法規知識庫", page_icon="📚", layout="wide")
    st.title("📚 校園法規知識庫問答（RAG）")

    with st.sidebar:
        st.header("設定")

        top_k = st.slider(
            "top-k（檢索筆數）",
            min_value=1,
            max_value=10,
            value=RETRIEVAL_TOP_K,
            step=1,
        )

        use_rerank = st.checkbox(
            "啟用 LLM 重排序（rerank）",
            value=RERANK_ENABLED,
            help="先檢索較多候選，再用 LLM 依相關度重排，取前 top-k 段。",
        )

        retrieval_mode = st.selectbox(
            "檢索模式",
            options=["hybrid", "vector"],
            index=0 if RETRIEVAL_MODE == "hybrid" else 1,
            help="hybrid = 向量 + BM25 關鍵字（RRF 融合）；vector = 純向量",
        )

        if st.button("清除對話", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.subheader("文件清單")
        pdf_files = list_pdf_files()
        if not pdf_files:
            st.info(f"目前 {PDF_DIR} 尚未放入 PDF。")
        else:
            for pdf in pdf_files:
                st.write(f"- {pdf.name}")

        if st.button("重建索引", use_container_width=True, type="primary"):
            with st.spinner("正在重建索引，請稍候..."):
                ok, output = rebuild_index()
            if ok:
                st.success("重建索引完成")
                # 重建後清除 engine cache，確保下一次查詢拿到最新索引與 BM25
                get_engine.clear()
            else:
                st.error("重建索引失敗")
            with st.expander("查看重建輸出", expanded=not ok):
                st.code(output or "(無輸出)", language="text")

    # 渲染歷史對話
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                render_sources(message)

    query = st.chat_input("輸入你的問題，例如：研究生獎助學金的申請資格與金額是什麼？")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    engine = get_engine(COLLECTION_NAME, retrieval_mode)

    # 多輪對話：把追問改寫成獨立問題再檢索（condense-question 策略）
    history = [
        (m["role"], m["content"])
        for m in st.session_state.messages[:-1][-MAX_HISTORY_MESSAGES:]
    ]

    with st.chat_message("assistant"):
        result_holder: dict[str, Any] = {}

        def _delta_stream():
            for event in engine.answer_stream(
                query=query, k=top_k, rerank=use_rerank, history=history
            ):
                if event["type"] == "delta":
                    yield event["text"]
                elif event["type"] == "result":
                    result_holder.update(event["result"])

        with st.spinner("檢索中..."):
            answer_text = st.write_stream(_delta_stream)

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": str(answer_text),
            "sources": result_holder.get("sources", []),
            "retrieved_chunks": result_holder.get("retrieved_chunks", []),
            "timings": {
                "retrieval": result_holder.get("retrieval_time_sec", 0.0),
                "rerank": result_holder.get("rerank_time_sec", 0.0),
                "generation": result_holder.get("generation_time_sec", 0.0),
            },
        }
        render_sources(assistant_message)

    st.session_state.messages.append(assistant_message)


if __name__ == "__main__":
    main()

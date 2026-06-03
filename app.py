"""Streamlit 介面：RAG 問答入口。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from kb_rag.config import COLLECTION_NAME, PDF_DIR, RETRIEVAL_TOP_K
from rag_engine import RAGEngine


@st.cache_resource
def get_engine(collection_name: str) -> RAGEngine:
    """快取 RAG engine，避免每次互動重建連線。"""
    return RAGEngine(collection_name=collection_name)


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


def main() -> None:
    st.set_page_config(page_title="企業知識庫幫手", page_icon="📚", layout="wide")
    st.title("📚 企業知識庫幫手（RAG）")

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
            value=True,
            help="先檢索較多候選，再用 gemma3:4b 依相關度重排，取前 top-k 段。",
        )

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
                # 重建後清除 engine cache，確保下一次查詢拿到最新索引
                get_engine.clear()
            else:
                st.error("重建索引失敗")
            with st.expander("查看重建輸出", expanded=not ok):
                st.code(output or "(無輸出)", language="text")

    st.subheader("問題輸入")
    query = st.text_area(
        "請輸入你的問題",
        placeholder="例如：這份作業的功能需求有哪些？",
        height=120,
    )

    if st.button("送出問題", use_container_width=True):
        if not query.strip():
            st.warning("請先輸入問題。")
            return

        engine = get_engine(COLLECTION_NAME)
        with st.spinner("檢索與生成中..."):
            result = engine.answer(query=query, k=top_k, rerank=use_rerank)

        st.subheader("回答")
        st.write(result["answer"])

        col1, col2, col3 = st.columns(3)
        col1.metric("檢索耗時", f"{result['retrieval_time_sec']:.3f} 秒")
        col2.metric("重排耗時", f"{result['rerank_time_sec']:.3f} 秒")
        col3.metric("生成耗時", f"{result['generation_time_sec']:.3f} 秒")

        st.subheader("來源區")
        if not result["sources"]:
            st.info("目前沒有可顯示的來源。")
        else:
            for source in result["sources"]:
                header = f"[來源 {source['source_id']}] {source['source']}（第 {source['page']} 頁）"
                with st.expander(header, expanded=False):
                    st.caption(f"抽取方式：{source['extract_method']}")
                    related_chunks = [
                        c for c in result["retrieved_chunks"] if c["source_id"] == source["source_id"]
                    ]
                    if not related_chunks:
                        st.write("（無對應片段）")
                        continue
                    for idx, chunk in enumerate(related_chunks, start=1):
                        similarity = chunk.get("similarity")
                        score_text = f"{similarity:.6f}" if similarity is not None else "N/A"
                        st.markdown(f"**片段 {idx}**（相似度：{score_text}）")
                        st.write(chunk["text"])


if __name__ == "__main__":
    main()

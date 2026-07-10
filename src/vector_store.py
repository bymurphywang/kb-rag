"""ChromaDB 向量儲存包裝模組。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, TypedDict

import chromadb
from langchain_ollama import OllamaEmbeddings
from tqdm import tqdm

from kb_rag.config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    OLLAMA_BASE_URL,
    VECTOR_DB_DIR,
)


class QueryResult(TypedDict):
    """查詢回傳格式。"""

    id: str
    text: str
    metadata: dict[str, Any]
    distance: float | None


class ChromaVectorStore:
    """封裝 ChromaDB：建立、寫入、查詢。"""

    def __init__(
        self,
        persist_directory: str | Path = VECTOR_DB_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(path=self.persist_directory.as_posix())
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.embedder = OllamaEmbeddings(model=embedding_model_name, base_url=OLLAMA_BASE_URL)

    def reset_collection(self) -> None:
        """刪除並重建 collection，避免重複資料。"""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            # 若 collection 尚不存在，忽略即可
            pass
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def count(self) -> int:
        return int(self.collection.count())

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> int:
        """將 chunk 寫入 ChromaDB。"""
        if not chunks:
            return 0
        if batch_size <= 0:
            raise ValueError("batch_size 必須 > 0")

        written = 0
        batch_starts = list(range(0, len(chunks), batch_size))

        iterator = (
            tqdm(batch_starts, desc="向量化與寫入", unit="batch")
            if show_progress
            else batch_starts
        )

        for start in iterator:
            batch = chunks[start : start + batch_size]

            documents = [str(item["text"]) for item in batch]
            metadatas: list[dict[str, Any]] = []
            ids: list[str] = []

            for item in batch:
                source = str(item.get("source", "unknown.pdf"))
                page = int(item.get("page", 0))
                chunk_index = int(item.get("chunk_index", 0))
                extract_method = str(item.get("extract_method", "unknown"))
                text = str(item.get("text", ""))
                ids.append(self._build_id(source, page, chunk_index, text))
                metadatas.append(
                    {
                        "source": source,
                        "page": page,
                        "chunk_index": chunk_index,
                        "extract_method": extract_method,
                    }
                )

            embeddings = self.embedder.embed_documents(documents)
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            written += len(batch)

        return written

    def get_all_entries(self, batch_size: int = 500) -> list[dict[str, Any]]:
        """分批撈出 collection 內所有 chunk（供建 BM25 索引等用途）。"""
        entries: list[dict[str, Any]] = []
        total = self.count()
        for offset in range(0, total, batch_size):
            batch = self.collection.get(
                offset=offset,
                limit=batch_size,
                include=["documents", "metadatas"],
            )
            ids = batch.get("ids") or []
            docs = batch.get("documents") or []
            metas = batch.get("metadatas") or []
            for i, doc_id in enumerate(ids):
                entries.append(
                    {
                        "id": str(doc_id),
                        "text": str(docs[i]) if i < len(docs) else "",
                        "metadata": dict(metas[i]) if i < len(metas) and metas[i] else {},
                    }
                )
        return entries

    def query(self, query_text: str, top_k: int = 5) -> list[QueryResult]:
        """語意查詢向量資料庫。"""
        if top_k <= 0:
            raise ValueError("top_k 必須 > 0")

        embedding = self.embedder.embed_query(query_text)
        raw = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[QueryResult] = []
        for i, doc_id in enumerate(ids):
            results.append(
                QueryResult(
                    id=str(doc_id),
                    text=str(docs[i]) if i < len(docs) else "",
                    metadata=dict(metas[i]) if i < len(metas) and metas[i] else {},
                    distance=float(distances[i]) if i < len(distances) else None,
                )
            )
        return results

    @staticmethod
    def _build_id(source: str, page: int, chunk_index: int, text: str) -> str:
        """以 metadata + text hash 生成穩定 ID。"""
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        return f"{source}:{page}:{chunk_index}:{digest}"

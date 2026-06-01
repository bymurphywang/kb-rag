"""專案集中設定檔。

將會影響整個 RAG 流程的重要參數統一放在這裡，避免散落在各模組。
"""

from pathlib import Path


# 專案根目錄（.../kb-rag）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# 路徑設定
DATA_DIR: Path = PROJECT_ROOT / "data"
PDF_DIR: Path = DATA_DIR / "pdfs"
VECTOR_DB_DIR: Path = DATA_DIR / "chroma"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

# 模型設定（Ollama）
LLM_MODEL_NAME: str = "gemma3:4b"
EMBEDDING_MODEL_NAME: str = "bge-m3"

# Chunking 設定（中英混雜文件建議）
CHUNK_SIZE: int = 600
CHUNK_OVERLAP: int = 120

# 向量資料庫設定
COLLECTION_NAME: str = "kb_rag_docs"

# 檢索設定
RETRIEVAL_TOP_K: int = 5

# PDF 抽取策略參數（後續實作會用到）
MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION: int = 40

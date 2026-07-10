"""專案集中設定檔。

將會影響整個 RAG 流程的重要參數統一放在這裡，避免散落在各模組。
"""

import os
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

# Ollama 服務位址；本機執行時留空（用預設 localhost），
# 容器部署時由環境變數覆寫（例如 http://ollama:11434）。
OLLAMA_BASE_URL: str | None = os.environ.get("OLLAMA_BASE_URL") or None

# Chunking 設定（中英混雜文件建議）
CHUNK_SIZE: int = 600
CHUNK_OVERLAP: int = 120

# 向量資料庫設定
COLLECTION_NAME: str = "kb_rag_docs"

# 檢索設定
RETRIEVAL_TOP_K: int = 5

# 檢索模式："vector"（純向量）或 "hybrid"（向量 + BM25 關鍵字，RRF 融合）。
# BM25 對條號、金額、專有名詞等字面匹配較強，與語意向量互補。
# 消融實驗（eval/RESULTS.md）：hybrid 排序品質與純向量相當，
# 且能救回相關度門檻誤殺的問題（誤拒率 15% -> 12.5%），故設為預設。
RETRIEVAL_MODE: str = "hybrid"

# 重排序（rerank）設定
# 先檢索較多候選，再用 LLM（gemma3:4b）依相關度重排，最後取 RETRIEVAL_TOP_K 段。
# 消融實驗（eval/RESULTS.md）：bge-m3 在本語料的排序已近乎飽和（hit@1 97.5%），
# 4B 模型的 listwise 重排反而把 hit@1 拉低到 67.5~75%、MRR 0.96 -> 0.78~0.84，
# 且平均多 3 秒延遲，故預設關閉；保留開關供更大模型或更難語料時評估。
RERANK_ENABLED: bool = False
RERANK_CANDIDATE_K: int = 10

# 檢索相關度門檻：最佳相似度低於此值時，直接回覆找不到，不進重排與生成。
# 依實測，切題問題最佳相似度約 0.63 以上、離題問題約 0.46~0.52，
# 0.55 落在兩者之間，可擋掉離題問題又不誤殺正常問題。設為 0 即停用此門檻。
RETRIEVAL_MIN_SIMILARITY: float = 0.55

# PDF 抽取策略參數（後續實作會用到）
MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION: int = 40

# kb-rag

企業知識庫問答系統（RAG），針對中英混雜 PDF 文件提供自然語言問答，並附可追溯的引用來源。本專案採**本地部署**（Ollama + ChromaDB）。

## 功能特色

- **混合 PDF 抽取**：先用 PyMuPDF 抽文字，文字過少的掃描頁才啟動 RapidOCR
- **語意切塊**：以 `RecursiveCharacterTextSplitter` 依中英文句子／段落邊界切塊，避免把完整語意從中間切斷
- **向量索引**：以 `bge-m3` 向量化，存入 ChromaDB 本地持久化
- **相關度門檻**：最佳相似度低於門檻時直接回覆「找不到」，不浪費重排與生成、也避免硬答離題問題
- **LLM 重排序（rerank）**：先檢索較多候選，再用 `gemma3:4b` 依相關度重排，把最相關片段排到前面
- **RAG 問答**：取重排後 top-k 片段，由 `gemma3:4b` 依 context 生成回答
- **穩定且防幻覺生成**：`temperature=0` 確保可重現，並以 prompt 規則限制只能依據 context、禁止杜撰專有名詞
- **引用來源**：答案以 `[來源 N]` 標註，對應檔名、頁碼與原文片段；可解析合併寫法（如 `[來源 1, 來源 4]`）
- **可觀測流程**：提供索引檢視、純檢索、端到端問答等 CLI 測試腳本（支援 `--no-rerank` 對照）
- **Streamlit 介面**：側欄設定 top-k、切換重排、重建索引；主畫面問答與來源展開

## 技術棧

| 類別 | 技術 |
|------|------|
| 語言 / 環境 | Python 3.12+、`uv` |
| LLM | `gemma3:4b`（Ollama） |
| Embedding | `bge-m3`（Ollama） |
| 向量資料庫 | ChromaDB（本地持久化） |
| PDF 抽取 | PyMuPDF |
| OCR | RapidOCR（`rapidocr-onnxruntime`） |
| RAG 框架 | LangChain + `langchain-ollama` |
| 介面 | Streamlit |

## 系統架構

```mermaid
flowchart LR
    A[PDF 文件<br/>data/pdfs] --> B[pdf_processor.py<br/>PyMuPDF 先抽字]
    B --> C{文字是否過少?}
    C -- 否 --> D[保留直接抽取文字]
    C -- 是 --> E[RapidOCR 補抽掃描頁]
    D --> F[chunker.py<br/>語意切塊 + metadata]
    E --> F
    F --> G[vector_store.py<br/>bge-m3 向量化]
    G --> H[(ChromaDB<br/>data/chroma)]

    I[使用者問題<br/>CLI / Streamlit] --> J[rag_engine.retrieve<br/>取 candidate_k 候選]
    J --> H
    H --> K[候選 chunks + 相似度]
    K --> T{最佳相似度<br/>≥ 門檻?}
    T -- 否 --> X[回覆「無法在文件中找到相關資訊」]
    T -- 是 --> R[reranker.py<br/>gemma3:4b 重排取 top-k]
    R --> L[rag_engine.generate<br/>prompt + 引用規則]
    L --> M[gemma3:4b<br/>Ollama]
    M --> N[答案 + 來源清單]
```

## 專案目錄結構

```text
kb-rag/
├─ app.py                    # Streamlit 主程式（UI 入口）
├─ data/
│  ├─ pdfs/                  # 放置 PDF 原始文件
│  ├─ chroma/                # ChromaDB 持久化資料（git 忽略內容）
│  └─ processed/             # 預留處理後資料
├─ scripts/
│  ├─ build_index.py         # 建立向量索引（完整流程）
│  ├─ test_pdf.py            # 測試單一 PDF 抽取
│  ├─ inspect_index.py       # 檢視索引內容
│  ├─ test_retrieval.py      # 純向量檢索測試
│  └─ test_rag.py            # 端到端 RAG 測試（CLI）
├─ src/
│  ├─ kb_rag/
│  │  └─ config.py           # 集中設定（路徑、模型、chunk、top-k、rerank、門檻）
│  ├─ pdf_processor.py       # PDF 混合抽取
│  ├─ chunker.py             # 文字切塊（語意邊界）
│  ├─ vector_store.py        # ChromaDB 封裝
│  ├─ reranker.py            # LLM 重排序（gemma3:4b）
│  └─ rag_engine.py          # RAG 檢索 + 門檻 + 重排 + 生成
├─ pyproject.toml
└─ README.md
```

## 環境需求

- macOS（建議 Apple Silicon）
- [uv](https://docs.astral.sh/uv/)（Python 套件與虛擬環境管理）
- [Ollama](https://ollama.com/)（本地執行 LLM 與 Embedding）

## 安裝與設定

### 1. 取得專案並建立虛擬環境

```shell
cd kb-rag
uv init
uv venv --python 3.12
```

### 2. 安裝依賴

專案依賴已寫入 `pyproject.toml`，建議直接同步安裝：

```shell
uv sync
```

若需手動新增套件，可參考：

```shell
uv add langchain langchain-community langchain-ollama   # RAG 框架
uv add chromadb                                         # 向量資料庫
uv add pymupdf rapidocr-onnxruntime                     # PDF 抽取 + OCR
uv add streamlit                                        # 網頁介面
```

### 3. 下載 Ollama 模型

```shell
ollama pull gemma3:4b
ollama pull bge-m3
```

確認 Ollama 服務已啟動：

```shell
ollama list
```

### 4. 放置 PDF 文件

將提供的 PDF 放入：

```text
data/pdfs/
```

> `data/pdfs/*.pdf` 與 `data/chroma/` 內容預設不會提交到 Git（見 `.gitignore`）。

## 設定說明

所有核心參數集中在 `src/kb_rag/config.py`：

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `PDF_DIR` | `data/pdfs` | PDF 來源目錄 |
| `VECTOR_DB_DIR` | `data/chroma` | ChromaDB 儲存路徑 |
| `LLM_MODEL_NAME` | `gemma3:4b` | 生成模型 |
| `EMBEDDING_MODEL_NAME` | `bge-m3` | 向量化模型 |
| `CHUNK_SIZE` | `600` | 每塊字元數 |
| `CHUNK_OVERLAP` | `120` | 相鄰 chunk 重疊 |
| `COLLECTION_NAME` | `kb_rag_docs` | Chroma collection 名稱 |
| `RETRIEVAL_TOP_K` | `5` | 重排後最終用於生成的片段數 |
| `RERANK_ENABLED` | `True` | 是否啟用 LLM 重排序 |
| `RERANK_CANDIDATE_K` | `10` | 重排前先檢索的候選數 |
| `RETRIEVAL_MIN_SIMILARITY` | `0.55` | 相關度門檻；最佳相似度低於此值直接拒答（設 0 停用） |
| `MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION` | `40` | 低於此字數才觸發 OCR |

## 使用流程

建議依下列順序操作：**先小量測試 PDF → 建索引 → 檢索測試 → RAG 問答 → Streamlit 展示**。

### Step 1：測試 PDF 抽取（建議先做）

先用 1～2 份 PDF 確認抽取品質，再處理全部文件。

```shell
uv run scripts/test_pdf.py data/pdfs/你的檔名.pdf
```

可調整 OCR 觸發門檻：

```shell
uv run scripts/test_pdf.py data/pdfs/你的檔名.pdf --min-text-length 40
```

### Step 2：建立向量索引

讀取 `data/pdfs/` 下所有 PDF，執行：抽取 → chunk → 向量化 → 寫入 ChromaDB。

```shell
uv run scripts/build_index.py --reset
```

常用參數：

```shell
uv run scripts/build_index.py \
  --pdf-dir data/pdfs \
  --chunk-size 600 \
  --chunk-overlap 120 \
  --batch-size 32 \
  --collection-name kb_rag_docs \
  --reset
```

完成後會顯示：處理檔案數、chunk 數、寫入向量數、ChromaDB 路徑。

### Step 3：檢視索引內容

```shell
uv run scripts/inspect_index.py
```

指定 collection：

```shell
uv run scripts/inspect_index.py --collection-name kb_rag_docs
```

### Step 4：測試向量檢索（不呼叫 LLM）

```shell
uv run scripts/test_retrieval.py --query "你的問題" --top-k 5
```

### Step 5：測試完整 RAG（CLI）

```shell
uv run scripts/test_rag.py --query "你的問題" --top-k 5
```

加 `--no-rerank` 可關閉重排序、對照效果：

```shell
uv run scripts/test_rag.py --query "你的問題" --no-rerank
```

會輸出：答案、引用來源、檢索片段、檢索/重排/生成耗時。

### Step 6：啟動 Streamlit 介面

```shell
uv run streamlit run app.py
```

介面功能：

- **側邊欄**：PDF 清單、`top-k` 滑桿、啟用 LLM 重排序勾選、重建索引按鈕
- **主畫面**：問題輸入、回答、可展開來源區（含相似度與原文片段）
- **效能指標**：檢索耗時、重排耗時、生成耗時

> `app.py` 僅負責 UI；問答邏輯一律呼叫 `src/rag_engine.py`。

## 模組說明

| 模組 | 職責 |
|------|------|
| `pdf_processor.py` | PDF 混合抽取（PyMuPDF + OCR fallback） |
| `chunker.py` | 頁面文字語意切塊，保留 `source/page/extract_method` |
| `vector_store.py` | ChromaDB 建立、寫入、查詢 |
| `reranker.py` | 用 `gemma3:4b` 對候選做 listwise 重排序 |
| `rag_engine.py` | `retrieve` / `generate` / `answer`，含相關度門檻與重排整合 |
| `app.py` | Streamlit UI，呼叫 `RAGEngine` |

## 技術亮點

1. **混合抽取策略**：文字頁不走 OCR，掃描頁才 OCR，兼顧效率與覆蓋率。
2. **語意切塊**：依句子／段落邊界切塊，提升檢索片段的語意完整性。
3. **LLM 重排序**：用同一個 `gemma3:4b` 重排候選，不引入額外模型即提升相關片段排序。
4. **相關度門檻**：離題問題直接拒答，降低答非所問與幻覺。
5. **穩定 + 防幻覺**：`temperature=0` 可重現，prompt 規則限制只依 context、禁止杜撰專有名詞。
6. **可追溯引用**：`[來源 N]` + 檔名/頁碼/原文片段，並支援合併引用解析。
7. **模組化設計**：抽取、索引、檢索、重排、生成、UI 分層，便於測試與維護。
8. **本地部署**：資料與模型皆在本地，具隱私與可控性優勢。

## 限制與未來改進

- **模型能力上限**：`gemma3:4b` 對複雜推理與長文整合有限，回答的組織與完整性會打折，可評估更大模型。
- **錯誤前提問題**：若使用者問題中夾帶錯誤的學校／機構名稱，小模型可能沿用該名稱作答（已加 prompt 規則緩解，但 4B 模型無法完全避免）。
- **OCR 品質**：表格、公式、複雜版面仍可能失真，可引入版面分析工具。
- **檢索策略**：已加入 LLM 重排序；後續可再評估 hybrid search（BM25 + 向量）進一步提升精準度。
- **相關度門檻為靜態值**：`0.55` 依目前文件實測校準，若更換文件主題需重新校準。
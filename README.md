# kb-rag — 校園法規知識庫問答系統（RAG）

[![CI](https://github.com/bymurphywang/kb-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/bymurphywang/kb-rag/actions/workflows/ci.yml)

[English version](README.en.md)

針對中英混雜 PDF 法規文件的本地部署 RAG 問答系統：**hybrid 檢索（向量 + BM25）**、**多輪對話**、**streaming 回答**、**可追溯引用**、**離題拒答**，並以 **52 題評估集與 LLM-as-judge 消融實驗**量化每一個設計決策。全部推論皆在本機（Ollama + ChromaDB），資料不出門。

示範語料為東吳大學 15 份學生事務法規（獎學金、宿舍、社團、請假辦法等公開文件，含 1 份英文文件）；語料可替換，評估集與門檻需隨語料重新校準。

![多輪對話 demo](assets/demo-multiturn.png)

## 量化評估與消融實驗

**RAG 專案最常見的問題是「怎麼知道它答得好不好」。** 本專案自建 52 題評估集（40 題可回答 + 12 題語料中無答案的陷阱題），對五種配置做消融實驗，答案品質由與生成模型不同的較大模型（gemma4:e4b）擔任評審：

| 設定 | hit@5 | hit@1 | MRR | 誤拒率 | 拒答正確率 | 答案品質(0-2) | 重排(s) | 生成(s) |
|---|---|---|---|---|---|---|---|---|
| baseline（純向量） | 100.0% | 97.5% | 0.99 | 12.5% | 66.7% | 1.50 | — | 4.83 |
| + 相關度門檻 | 97.5% | 95.0% | 0.96 | 15.0% | 75.0% | 1.45 | — | 4.27 |
| + LLM 重排序 | 95.0% | **67.5%** | 0.78 | 12.5% | 75.0% | 1.45 | 3.05 | 4.09 |
| + hybrid 檢索 | 97.5% | 95.0% | 0.96 | **12.5%** | 75.0% | 1.40 | — | 4.31 |
| hybrid + 重排序 | 97.5% | 75.0% | 0.84 | 12.5% | 83.3% | 1.38 | 3.11 | 4.27 |

（指標定義見 [eval/RESULTS.md](eval/RESULTS.md)；重現方式見下方「重現評估」）

實驗直接推翻了兩個直覺假設，並決定了目前的預設值：

1. **LLM 重排序是負優化，預設關閉。** bge-m3 在本語料的排序已近乎飽和（hit@1 = 97.5%），4B 模型的 listwise 重排反而把 hit@1 拉低到 67.5～75%、MRR 從 0.96 掉到 0.78～0.84，答案品質無提升，還平均多 3 秒延遲。
2. **相關度門檻值得付出代價，預設開啟。** 陷阱題拒答正確率 66.7% → 75%（其餘靠 prompt 規則擋下），代價是誤拒率 +2.5 個百分點。
3. **hybrid 檢索補回門檻的誤殺，設為預設。** BM25 的字面匹配把門檻誤擋的問題救回來（誤拒率 15% → 12.5%），排序品質與純向量相當，額外延遲近乎零。

## 功能特色

- **混合 PDF 抽取**：PyMuPDF 直接抽字，字數不足的掃描頁才觸發 RapidOCR（lazy 載入，全文字 PDF 零 OCR 成本）
- **語意切塊**：`RecursiveCharacterTextSplitter` 沿中英文句讀邊界切塊；chunk 不跨頁，引用頁碼精準可追溯
- **Hybrid 檢索**：bge-m3 向量 + BM25 關鍵字，RRF 融合。中文斷詞採 CJK 字元 bigram（Lucene CJKAnalyzer 策略）而非 jieba——繁體詞彙在 jieba 的切分不穩定，會讓查詢與文件 token 對不上
- **相關度門檻**：最佳相似度低於門檻直接拒答，不浪費生成、不硬答離題問題
- **多輪對話**：condense-question 策略——先用 LLM 把追問改寫成獨立問題再檢索；改寫失敗自動退化為單輪，功能故障不影響可用性
- **Streaming 回答**：引擎層以 generator 輸出增量，Streamlit 與 API（SSE）皆為即時逐字顯示
- **可追溯引用**：答案以 `[來源 N]` 標註，對應檔名、頁碼與原文片段；只顯示答案實際引用的來源，模型編造的來源編號會被過濾
- **雙介面**：Streamlit 聊天 UI 與 FastAPI REST API（`/ask`、`/ask/stream`）共用同一個引擎
- **工程品質**：56 個 pytest 單元測試 + GitHub Actions CI + Docker Compose 一鍵部署

## 系統架構

```mermaid
flowchart TB
    subgraph 建立索引
        A[PDF 文件] --> B{PyMuPDF 抽字<br/>字數足夠?}
        B -- 是 --> D[chunker 語意切塊]
        B -- 否 --> C[RapidOCR] --> D
        D --> E[bge-m3 向量化] --> F[(ChromaDB)]
        F -. 啟動時載入 .-> G[BM25 索引<br/>CJK bigram]
    end

    subgraph 問答流程
        Q[使用者問題] --> H{有對話歷史?}
        H -- 有 --> I[LLM 改寫成獨立問題]
        H -- 無 --> J
        I --> J[向量檢索 + BM25 檢索]
        F --> J
        G --> J
        J --> K[RRF 融合]
        K --> T{最佳相似度 ≥ 門檻?}
        T -- 否 --> X[回覆「找不到」]
        T -- 是 --> R[可選: LLM 重排]
        R --> L[防幻覺 prompt + gemma3:4b]
        L --> M[streaming 答案 + 引用來源]
    end
```

## 快速開始

### 本機執行

需求：macOS/Linux、[uv](https://docs.astral.sh/uv/)、[Ollama](https://ollama.com/)

```shell
# 1. 安裝依賴與模型
uv sync
ollama pull gemma3:4b && ollama pull bge-m3

# 2. 放入 PDF 並建立索引
#    （data/pdfs/ 放入你的 PDF；示範語料為東吳大學公開法規）
uv run scripts/build_index.py --reset

# 3a. 啟動聊天介面
uv run streamlit run app.py

# 3b. 或啟動 REST API（文件在 http://localhost:8000/docs）
uv run uvicorn api:app --port 8000
```

### Docker Compose

```shell
docker compose up -d --build
docker compose exec ollama ollama pull gemma3:4b
docker compose exec ollama ollama pull bge-m3
docker compose exec api uv run --no-sync scripts/build_index.py --reset
# UI: http://localhost:8501    API: http://localhost:8000/docs
```

### API 範例

```shell
# 單輪問答
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "研究生教學助學金的時薪是多少？"}'

# 多輪（帶對話歷史，追問會先被改寫成獨立問題）
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "那博士生呢？", "history": [
        {"role": "user", "content": "碩士生教學助學金時薪多少？"},
        {"role": "assistant", "content": "碩士生每小時 250 元 [來源 1]。"}]}'

# Streaming（Server-Sent Events）
curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \
  -d '{"query": "心理調適假一學期最多幾天？"}'
```

## 重現評估

```shell
# 跑一種配置（結果存 eval/results/<name>.json）
uv run eval/run_eval.py --name hybrid --no-rerank --retrieval-mode hybrid

# LLM-as-judge 評分（用 gemma4:e4b，與生成模型不同）
uv run eval/judge.py --all

# 彙總成 Markdown 消融表
uv run eval/summarize.py --output eval/RESULTS.md
```

評估集在 `eval/questions.jsonl`：每題標注預期來源文件與參考答案要點；陷阱題標注不可回答的原因。更換語料時需重寫評估集並重新校準相關度門檻。

## 專案結構

```text
kb-rag/
├─ app.py                    # Streamlit 聊天 UI（streaming + 多輪）
├─ api.py                    # FastAPI REST API（/ask、/ask/stream SSE）
├─ src/
│  ├─ kb_rag/config.py       # 集中設定（模型、chunk、門檻、檢索模式）
│  ├─ pdf_processor.py       # PDF 混合抽取（PyMuPDF + OCR lazy fallback）
│  ├─ chunker.py             # 語意切塊（不跨頁，保留 metadata）
│  ├─ vector_store.py        # ChromaDB 封裝（穩定 ID + upsert）
│  ├─ bm25_index.py          # BM25 + CJK bigram 斷詞 + RRF 融合
│  ├─ reranker.py            # LLM listwise 重排（預設關閉，見實驗）
│  └─ rag_engine.py          # 核心：改寫/檢索/門檻/生成/引用解析/streaming
├─ eval/
│  ├─ questions.jsonl        # 52 題評估集（40 可答 + 12 陷阱）
│  ├─ run_eval.py            # 跑單一配置，輸出逐題結果與指標
│  ├─ judge.py               # LLM-as-judge 答案品質評分
│  ├─ summarize.py           # 彙總消融實驗表
│  └─ RESULTS.md             # 最新實驗結果
├─ scripts/                  # 建索引、檢視索引、單元 CLI 測試工具
├─ tests/                    # 56 個 pytest 單元測試
├─ .github/workflows/ci.yml  # CI：每次 push 跑測試
├─ Dockerfile / docker-compose.yml
└─ README.md / README.en.md
```

## 設定說明

核心參數集中在 `src/kb_rag/config.py`，預設值皆有消融實驗或實測依據：

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `LLM_MODEL_NAME` | `gemma3:4b` | 生成／改寫模型（Ollama） |
| `EMBEDDING_MODEL_NAME` | `bge-m3` | 向量化模型 |
| `OLLAMA_BASE_URL` | 環境變數 | 容器部署時指向 Ollama 服務 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `600` / `120` | 切塊長度與重疊 |
| `RETRIEVAL_TOP_K` | `5` | 最終送入生成的片段數 |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid`（向量+BM25）或 `vector`；依消融實驗設為 hybrid |
| `RERANK_ENABLED` | `False` | LLM 重排序；實驗證實在本語料為負優化，預設關閉 |
| `RETRIEVAL_MIN_SIMILARITY` | `0.55` | 相關度門檻；依切題（≥0.63）與離題（0.46~0.52）問題實測校準 |

## 測試

```shell
uv run pytest tests/ -v
```

涵蓋：切塊尺寸與跨頁隔離、重排輸出容錯解析與失敗退回、BM25 斷詞與 RRF 融合、引用編號解析、PDF 直接抽取路徑、chunk ID 穩定性。CI 於每次 push 自動執行。

## 設計決策與取捨

- **CJK bigram 而非 jieba**：jieba 詞典以簡體為主，繁體「獎學金」單獨出現切成一個詞、在句中卻切成「獎學／金甲」，查詢與文件 token 對不上會系統性漏召回。字元 bigram 切分確定性、不依賴詞典，代價是索引 token 較多——在本語料規模下可忽略。
- **重排序預設關閉但保留開關**：這是實驗數據的直接結論（見上表）。語料變難、或改用更大的重排模型時，開關與評估管線都是現成的。
- **拒答走雙保險**：檢索層門檻（擋明顯離題）+ prompt 規則（擋語意相近但無答案），兩層在消融實驗中各自貢獻可量測的拒答正確率。
- **chunk 不跨頁**：檢索片段可能因此被頁界截斷，換來的是引用頁碼絕對精準——對法規問答，可驗證性比片段完整性優先。
- **`temperature=0`**：問答與評估都要求可重現；評估集的結果穩定性依賴此設定。

## 限制與未來改進

- **超短跨語言查詢會被門檻誤擋**：如「婚假最多幾天？」對英文版請假規則的向量相似度低於門檻（完整問法「學生請婚假最多幾天？」則正常）。可評估 query expansion 或依查詢長度調整門檻。
- **小模型引用編號偶爾失真**：gemma3:4b 會寫出不存在的 `[來源 6]`；引用過濾層會擋掉不存在的編號，但無法還原它真正想引用哪段。
- **門檻為靜態值**：`0.55` 依本語料校準，換語料需用評估集重新校準（工具已備）。
- **評估規模**：52 題、單次執行；指標差異在 ±2.5% 內應視為噪音。擴大評估集與多次取平均是下一步。
- **語料規模**：55 chunks 下 BM25 全量重建與 in-memory 索引皆為毫秒級；語料上萬 chunk 時需改持久化索引與 ANN 參數調校。

# kb-rag — Campus Regulations Q&A System (RAG)

[![CI](https://github.com/bymurphywang/kb-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/bymurphywang/kb-rag/actions/workflows/ci.yml)

[中文版](README.md)

A fully local RAG question-answering system for mixed Chinese/English PDF regulations: **hybrid retrieval (dense + BM25)**, **multi-turn chat**, **streaming answers**, **traceable citations**, **off-topic refusal** — with every design decision quantified by a **52-question eval set and LLM-as-judge ablation study**. All inference runs locally (Ollama + ChromaDB); no data leaves the machine.

The demo corpus is 15 public student-affairs regulations from Soochow University (scholarships, dormitory, clubs, leave policies; one document in English). The corpus is swappable — the eval set and similarity threshold should be recalibrated per corpus.

![Multi-turn demo](assets/demo-multiturn.png)

## Evaluation & Ablation Study

**The most common gap in RAG projects is answering "how do you know it works?"** This project ships a 52-question eval set (40 answerable + 12 trap questions with no answer in the corpus) and runs ablations over five configurations. Answer quality is scored by a *different, larger* model (gemma4:e4b) acting as judge:

| Config | hit@5 | hit@1 | MRR | False-reject | Trap-reject | Quality (0-2) | Rerank (s) | Gen (s) |
|---|---|---|---|---|---|---|---|---|
| baseline (dense only) | 100.0% | 97.5% | 0.99 | 12.5% | 66.7% | 1.50 | — | 4.83 |
| + similarity threshold | 97.5% | 95.0% | 0.96 | 15.0% | 75.0% | 1.45 | — | 4.27 |
| + LLM rerank | 95.0% | **67.5%** | 0.78 | 12.5% | 75.0% | 1.45 | 3.05 | 4.09 |
| + hybrid retrieval | 97.5% | 95.0% | 0.96 | **12.5%** | 75.0% | 1.40 | — | 4.31 |
| hybrid + rerank | 97.5% | 75.0% | 0.84 | 12.5% | 83.3% | 1.38 | 3.11 | 4.27 |

(Metric definitions in [eval/RESULTS.md](eval/RESULTS.md); reproduction steps below.)

The experiments overturned two intuitive assumptions and set the current defaults:

1. **LLM reranking is a net negative here — disabled by default.** bge-m3's ranking is already near-saturated on this corpus (hit@1 = 97.5%); a 4B listwise reranker drags hit@1 down to 67.5–75% and MRR from 0.96 to 0.78–0.84, with no quality gain and +3s latency.
2. **The similarity threshold earns its cost — enabled by default.** Trap-question rejection improves 66.7% → 75% for a 2.5pp increase in false rejections.
3. **Hybrid retrieval recovers the threshold's false kills — now the default.** BM25's lexical matching rescues questions the gate wrongly blocked (false-reject 15% → 12.5%) at near-zero added latency.

## Features

- **Hybrid PDF extraction**: PyMuPDF first; RapidOCR only for text-poor scanned pages (lazily initialized — zero OCR cost for text PDFs)
- **Semantic chunking** along Chinese/English sentence boundaries; chunks never cross pages, so cited page numbers are exact
- **Hybrid retrieval**: bge-m3 dense vectors + BM25, fused with Reciprocal Rank Fusion. Chinese tokenization uses CJK character bigrams (the Lucene CJKAnalyzer approach) instead of jieba — jieba's simplified-Chinese-centric dictionary segments Traditional Chinese inconsistently, causing systematic recall misses
- **Similarity threshold**: refuses outright when the best similarity is below a calibrated cutoff
- **Multi-turn chat** via condense-question: follow-ups are rewritten into standalone queries before retrieval; on rewrite failure the system degrades gracefully to single-turn
- **Streaming** at the engine level (generator events), surfaced in both Streamlit and the API (SSE)
- **Traceable citations**: answers cite `[Source N]` mapped to filename/page/snippet; hallucinated source numbers are filtered out
- **Two interfaces** sharing one engine: Streamlit chat UI and FastAPI REST API (`/ask`, `/ask/stream`)
- **Engineering hygiene**: 56 pytest unit tests, GitHub Actions CI, Docker Compose deployment

## Quick Start

### Local

Requirements: macOS/Linux, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/)

```shell
uv sync
ollama pull gemma3:4b && ollama pull bge-m3

# Put PDFs under data/pdfs/, then:
uv run scripts/build_index.py --reset

uv run streamlit run app.py            # chat UI
uv run uvicorn api:app --port 8000     # REST API (docs at /docs)
```

### Docker Compose

```shell
docker compose up -d --build
docker compose exec ollama ollama pull gemma3:4b
docker compose exec ollama ollama pull bge-m3
docker compose exec api uv run --no-sync scripts/build_index.py --reset
# UI: http://localhost:8501    API: http://localhost:8000/docs
```

### API Examples

```shell
# Single turn
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "What is the hourly rate for graduate teaching assistantships?"}'

# Multi-turn (history triggers standalone-question rewriting)
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "And for PhD students?", "history": [
        {"role": "user", "content": "TA hourly rate for master students?"},
        {"role": "assistant", "content": "NT$250/hour [Source 1]."}]}'

# Streaming (Server-Sent Events)
curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \
  -d '{"query": "How many days of psychological adjustment leave per semester?"}'
```

## Reproducing the Evaluation

```shell
uv run eval/run_eval.py --name hybrid --no-rerank --retrieval-mode hybrid
uv run eval/judge.py --all          # LLM-as-judge with gemma4:e4b
uv run eval/summarize.py --output eval/RESULTS.md
```

`eval/questions.jsonl` annotates each question with expected source documents and reference keypoints; trap questions note why they are unanswerable.

## Design Decisions & Trade-offs

- **CJK bigrams over jieba**: deterministic, dictionary-free segmentation for Traditional Chinese; slightly larger token count is negligible at this corpus size.
- **Rerank off by default, switch retained**: a direct conclusion from the ablation table. If the corpus gets harder or a larger reranker becomes available, the switch and the eval pipeline are ready.
- **Two-layer refusal**: retrieval-level threshold (blocks clearly off-topic queries) + prompt rules (blocks semantically-close-but-unanswerable ones); each layer contributes measurably in the ablations.
- **Page-bounded chunks**: fragments may be cut at page borders, in exchange for exact, verifiable page citations — for regulations, verifiability wins.
- **`temperature=0`** everywhere: reproducible answers and stable eval results.

## Limitations & Future Work

- **Very short cross-lingual queries can be falsely gated** (e.g. a terse Chinese query against the English leave-policy document); query expansion or length-aware thresholds are candidates.
- **Small-model citation drift**: gemma3:4b occasionally invents a `[Source 6]`; the citation filter drops nonexistent IDs but cannot recover the intended one.
- **Static threshold** (0.55) is corpus-calibrated; recalibrate with the eval tooling when swapping corpora.
- **Eval scale**: 52 questions, single run — differences within ±2.5% should be read as noise.
- **Corpus scale**: in-memory BM25 rebuilds in milliseconds at 55 chunks; tens of thousands of chunks would need a persistent index and ANN tuning.

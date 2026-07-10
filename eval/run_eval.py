"""評估腳本：對整份評估集跑指定設定的 RAG 流程，輸出逐題結果與彙總指標。

指標定義：
- hit@k        ：可回答題中，最終送入生成的 top-k 片段有命中預期來源文件的比例
- 誤拒率        ：可回答題被系統拒答（相關度門檻或模型自行拒答）的比例
- 拒答正確率    ：陷阱題（語料中無答案）被正確拒答的比例
- 各階段延遲    ：檢索 / 重排 / 生成 平均秒數

用法：
    uv run eval/run_eval.py --name baseline --no-rerank --no-threshold
    uv run eval/run_eval.py --name threshold --no-rerank
    uv run eval/run_eval.py --name rerank
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from kb_rag.config import RETRIEVAL_MIN_SIMILARITY, RETRIEVAL_TOP_K
from rag_engine import NO_ANSWER_MESSAGE, RAGEngine

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="執行 RAG 評估")
    parser.add_argument("--name", type=str, required=True, help="此設定的名稱（作為輸出檔名）")
    parser.add_argument("--questions", type=str, default=QUESTIONS_PATH.as_posix())
    parser.add_argument("--top-k", type=int, default=RETRIEVAL_TOP_K)
    parser.add_argument("--no-rerank", action="store_true", help="關閉 LLM 重排序")
    parser.add_argument("--no-threshold", action="store_true", help="關閉相關度門檻")
    parser.add_argument("--retrieval-mode", type=str, default=None,
                        help="檢索模式覆寫（vector/hybrid），預設沿用 config")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def _load_questions(path: str | Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def _is_rejection(answer: str) -> bool:
    """系統拒答（門檻擋下）或模型依 prompt 規則拒答，都視為拒答。"""
    return "無法在文件中找到" in answer


def _is_hit(result: dict[str, Any], expected_sources: list[str]) -> bool:
    """最終 top-k 片段中，任一片段來自預期來源文件即算命中。"""
    expected = set(expected_sources)
    for chunk in result["retrieved_chunks"]:
        if str(chunk["metadata"].get("source", "")) in expected:
            return True
    return False


def main() -> None:
    args = _parse_args()

    engine_kwargs: dict[str, Any] = {
        "rerank_enabled": not args.no_rerank,
        "min_similarity": 0.0 if args.no_threshold else RETRIEVAL_MIN_SIMILARITY,
    }
    if args.retrieval_mode is not None:
        engine_kwargs["retrieval_mode"] = args.retrieval_mode
    engine = RAGEngine(**engine_kwargs)

    questions = _load_questions(args.questions)
    records: list[dict[str, Any]] = []
    run_start = time.perf_counter()

    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] {q['id']} {q['question'][:40]}", flush=True)
        try:
            result = engine.answer(query=q["question"], k=args.top_k)
        except Exception as exc:  # 單題失敗不中斷整體評估
            print(f"  !! 失敗：{exc}", flush=True)
            records.append({"id": q["id"], "type": q["type"], "error": str(exc)})
            continue

        rejected = _is_rejection(result["answer"])
        record: dict[str, Any] = {
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "answer": result["answer"],
            "rejected": rejected,
            "retrieved_sources": [
                {
                    "source": str(c["metadata"].get("source", "")),
                    "page": c["metadata"].get("page"),
                    "similarity": c["similarity"],
                }
                for c in result["retrieved_chunks"]
            ],
            "retrieval_time_sec": result["retrieval_time_sec"],
            "rerank_time_sec": result["rerank_time_sec"],
            "generation_time_sec": result["generation_time_sec"],
        }
        if q["type"] == "answerable":
            record["expected_sources"] = q["expected_sources"]
            record["answer_keypoints"] = q["answer_keypoints"]
            record["hit"] = _is_hit(result, q["expected_sources"])
        records.append(record)

    total_time = time.perf_counter() - run_start

    answerable = [r for r in records if r["type"] == "answerable" and "error" not in r]
    traps = [r for r in records if r["type"] == "unanswerable" and "error" not in r]
    errors = [r for r in records if "error" in r]

    summary = {
        "config": {
            "name": args.name,
            "top_k": args.top_k,
            "rerank": not args.no_rerank,
            "threshold": None if args.no_threshold else RETRIEVAL_MIN_SIMILARITY,
            "retrieval_mode": args.retrieval_mode or "default",
        },
        "n_answerable": len(answerable),
        "n_trap": len(traps),
        "n_error": len(errors),
        "hit_rate": (
            sum(1 for r in answerable if r["hit"]) / len(answerable) if answerable else None
        ),
        "false_rejection_rate": (
            sum(1 for r in answerable if r["rejected"]) / len(answerable)
            if answerable
            else None
        ),
        "trap_rejection_rate": (
            sum(1 for r in traps if r["rejected"]) / len(traps) if traps else None
        ),
        "avg_retrieval_sec": (
            sum(r["retrieval_time_sec"] for r in answerable + traps) / (len(answerable) + len(traps))
            if answerable + traps
            else None
        ),
        "avg_rerank_sec": (
            sum(r["rerank_time_sec"] for r in answerable + traps) / (len(answerable) + len(traps))
            if answerable + traps
            else None
        ),
        "avg_generation_sec": (
            sum(r["generation_time_sec"] for r in answerable + traps) / (len(answerable) + len(traps))
            if answerable + traps
            else None
        ),
        "total_wall_sec": total_time,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output) if args.output else RESULTS_DIR / f"{args.name}.json"
    output_path.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== 評估完成 ===")
    for key in ("hit_rate", "false_rejection_rate", "trap_rejection_rate"):
        value = summary[key]
        print(f"{key}: {value:.3f}" if value is not None else f"{key}: N/A")
    print(f"結果已存：{output_path}")


if __name__ == "__main__":
    main()

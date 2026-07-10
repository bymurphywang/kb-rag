"""LLM-as-judge：用與生成模型不同的較大模型，對可回答題的答案品質評分。

評分標準（0-2）：
- 2：涵蓋參考要點的關鍵資訊，且沒有與要點矛盾的錯誤內容
- 1：部分正確，但遺漏重要要點或含少量錯誤
- 0：錯誤、答非所問，或在有答案的情況下拒答

輸出兩個彙總值：
- judge_avg_all      ：所有可回答題平均（被拒答的題以 0 分計，反映整體有效性）
- judge_avg_answered ：僅計有作答的題（反映「有答時答得多好」）

用法：
    uv run eval/judge.py --results eval/results/rerank.json
    uv run eval/judge.py --all   # 對 eval/results/ 下所有結果檔評分
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from langchain_ollama import ChatOllama

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
JUDGE_MODEL = "gemma4:e4b"  # 刻意採用與生成（gemma3:4b）不同、且較大的模型當評審


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-as-judge 答案品質評分")
    parser.add_argument("--results", type=str, nargs="*", default=[], help="結果 JSON 路徑")
    parser.add_argument("--all", action="store_true", help="評分 eval/results/ 下所有結果檔")
    parser.add_argument("--model", type=str, default=JUDGE_MODEL)
    parser.add_argument("--force", action="store_true", help="已有分數也重新評")
    return parser.parse_args()


def _judge_prompt(question: str, keypoints: list[str], answer: str) -> str:
    keypoint_text = "\n".join(f"- {kp}" for kp in keypoints)
    return f"""你是嚴格的評分者，負責評估知識庫問答系統的答案品質。

問題：
{question}

參考答案要點（正確答案應涵蓋的關鍵資訊）：
{keypoint_text}

待評答案：
{answer}

評分標準：
2 = 涵蓋參考要點的關鍵資訊，且沒有與要點矛盾的錯誤內容（可以有額外的正確補充）
1 = 部分正確，但遺漏重要要點，或含有少量錯誤
0 = 錯誤、答非所問、或聲稱找不到資訊

請只輸出一個數字（0、1 或 2），不要輸出任何其他文字。""".strip()


def _parse_score(content: str) -> int | None:
    m = re.search(r"[012]", content)
    return int(m.group()) if m else None


def judge_file(path: Path, llm: ChatOllama, force: bool) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data["records"]
    answerable = [r for r in records if r.get("type") == "answerable" and "error" not in r]

    for i, record in enumerate(answerable, start=1):
        if record.get("judge_score") is not None and not force:
            continue
        if record["rejected"]:
            # 有答案卻拒答：直接 0 分，不需請 judge
            record["judge_score"] = 0
            record["judge_note"] = "rejected"
            continue
        prompt = _judge_prompt(record["question"], record["answer_keypoints"], record["answer"])
        print(f"[{path.stem}] judging {i}/{len(answerable)} {record['id']}", flush=True)
        try:
            response = llm.invoke(prompt)
            score = _parse_score(str(response.content))
        except Exception as exc:
            print(f"  !! judge 失敗：{exc}", flush=True)
            score = None
        record["judge_score"] = score

    scored = [r for r in answerable if r.get("judge_score") is not None]
    answered = [r for r in scored if not r["rejected"]]
    data["summary"]["judge_model"] = llm.model
    data["summary"]["judge_avg_all"] = (
        sum(r["judge_score"] for r in scored) / len(scored) if scored else None
    )
    data["summary"]["judge_avg_answered"] = (
        sum(r["judge_score"] for r in answered) / len(answered) if answered else None
    )

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{path.stem}] judge_avg_all={data['summary']['judge_avg_all']:.3f} "
        f"judge_avg_answered={data['summary']['judge_avg_answered']:.3f}",
        flush=True,
    )


def main() -> None:
    args = _parse_args()
    paths = [Path(p) for p in args.results]
    if args.all:
        paths = sorted(RESULTS_DIR.glob("*.json"))
    if not paths:
        raise SystemExit("請用 --results 指定結果檔，或用 --all")

    llm = ChatOllama(model=args.model, temperature=0)
    for path in paths:
        judge_file(path, llm, force=args.force)


if __name__ == "__main__":
    main()

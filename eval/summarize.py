"""彙總 eval/results/ 下所有評估結果，輸出 Markdown 消融實驗表。

用法：
    uv run eval/summarize.py                # 印到 stdout
    uv run eval/summarize.py --output eval/RESULTS.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"

# 表格中設定的顯示順序（未列入的排最後，依檔名）
PREFERRED_ORDER = ["baseline", "threshold", "rerank", "hybrid", "hybrid-rerank"]


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "—"


def _fmt_sec(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "—"


def _fmt_score(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "—"


def _sort_key(name: str) -> tuple[int, str]:
    try:
        return (PREFERRED_ORDER.index(name), name)
    except ValueError:
        return (len(PREFERRED_ORDER), name)


def _rank_metrics(records: list[dict]) -> tuple[float | None, float | None]:
    """從逐題結果計算 hit@1 與 MRR（首個命中預期來源片段的排名倒數平均）。

    小語料下文件級 hit@5 容易飽和，hit@1 / MRR 才能區分排序品質，
    也是重排序（rerank）價值的直接證據。被拒答的題 MRR 以 0 計。
    """
    answerable = [r for r in records if r.get("type") == "answerable" and "error" not in r]
    if not answerable:
        return None, None

    hits_at_1 = 0
    reciprocal_ranks: list[float] = []
    for record in answerable:
        expected = set(record.get("expected_sources", []))
        rr = 0.0
        for rank, item in enumerate(record.get("retrieved_sources", []), start=1):
            if item.get("source") in expected:
                rr = 1.0 / rank
                if rank == 1:
                    hits_at_1 += 1
                break
        reciprocal_ranks.append(rr)

    return hits_at_1 / len(answerable), sum(reciprocal_ranks) / len(reciprocal_ranks)


def main() -> None:
    parser = argparse.ArgumentParser(description="彙總評估結果為 Markdown 表格")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    summaries = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        summary = data["summary"]
        summary["hit_at_1"], summary["mrr"] = _rank_metrics(data["records"])
        summaries.append(summary)
    if not summaries:
        raise SystemExit(f"{RESULTS_DIR} 下沒有結果檔，請先執行 run_eval.py")

    summaries.sort(key=lambda s: _sort_key(s["config"]["name"]))

    n_ans = summaries[0]["n_answerable"]
    n_trap = summaries[0]["n_trap"]

    lines = [
        f"評估集：{n_ans} 題可回答 + {n_trap} 題陷阱題（語料中無答案，正確行為是拒答）",
        "",
        "| 設定 | hit@5 | hit@1 | MRR | 誤拒率 | 拒答正確率 | 答案品質(0-2) | 檢索(s) | 重排(s) | 生成(s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        cfg = s["config"]
        lines.append(
            "| {name} | {hit} | {hit1} | {mrr} | {fr} | {tr} | {judge} | {ret} | {rr} | {gen} |".format(
                name=cfg["name"],
                hit=_fmt_pct(s.get("hit_rate")),
                hit1=_fmt_pct(s.get("hit_at_1")),
                mrr=_fmt_score(s.get("mrr")),
                fr=_fmt_pct(s.get("false_rejection_rate")),
                tr=_fmt_pct(s.get("trap_rejection_rate")),
                judge=_fmt_score(s.get("judge_avg_all")),
                ret=_fmt_sec(s.get("avg_retrieval_sec")),
                rr=_fmt_sec(s.get("avg_rerank_sec")),
                gen=_fmt_sec(s.get("avg_generation_sec")),
            )
        )

    lines += [
        "",
        "指標定義：",
        "- **hit@5**：可回答題中，最終送入生成的 top-5 片段命中預期來源文件的比例（越高越好）",
        "- **hit@1 / MRR**：排名第一的片段命中預期來源的比例／首個命中片段排名倒數的平均；衡量排序品質，重排序的價值直接反映在這兩項",
        "- **誤拒率**：可回答題被拒答的比例（越低越好）",
        "- **拒答正確率**：陷阱題被正確拒答的比例（越高越好）",
        "- **答案品質**：LLM-as-judge（{judge}）依參考要點評 0-2 分之平均，拒答的可回答題以 0 分計".format(
            judge=summaries[0].get("judge_model", "未評分")
        ),
    ]

    table = "\n".join(lines)
    if args.output:
        Path(args.output).write_text(table + "\n", encoding="utf-8")
        print(f"已寫入 {args.output}")
    else:
        print(table)


if __name__ == "__main__":
    main()

"""測試單一 PDF 的抽取結果。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

from kb_rag.config import MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION, PDF_DIR
from pdf_processor import extract_pdf_pages


def _preview(text: str, max_chars: int = 200) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[:max_chars]}..."


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="測試單一 PDF 的混合抽取策略")
    parser.add_argument(
        "pdf_path",
        type=str,
        help="PDF 檔案路徑（可用相對或絕對路徑）",
    )
    parser.add_argument(
        "--min-text-length",
        type=int,
        default=MIN_TEXT_LENGTH_FOR_DIRECT_EXTRACTION,
        help="直接文字抽取最小長度門檻，低於此值才跑 OCR",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.pdf_path)
    if not input_path.is_absolute():
        input_path = (PROJECT_ROOT / input_path).resolve()

    if not input_path.exists():
        candidate = (PDF_DIR / args.pdf_path).resolve()
        if candidate.exists():
            input_path = candidate
        else:
            raise FileNotFoundError(
                f"找不到指定檔案：{args.pdf_path}\n"
                f"你可以試試：python scripts/test_pdf.py data/pdfs/你的檔名.pdf"
            )

    pages = extract_pdf_pages(
        pdf_path=input_path,
        min_text_length=args.min_text_length,
    )

    print(f"檔案：{input_path.name}")
    print(f"總頁數：{len(pages)}")
    print("-" * 80)
    for page_info in pages:
        print(
            f"Page {page_info['page']:>3} | method={page_info['extract_method']:<8} "
            f"| preview={_preview(page_info['text'])}"
        )


if __name__ == "__main__":
    main()

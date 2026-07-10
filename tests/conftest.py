"""pytest 共用設定：把 src/ 加入匯入路徑（與 scripts/ 的作法一致）。"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if SRC_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SRC_DIR.as_posix())

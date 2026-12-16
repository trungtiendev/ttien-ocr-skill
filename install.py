"""Root installer launcher for ttien-ocr-skill."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "ttien-ocr-skill" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import setup_env  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(setup_env.main(default_data_dir=REPO_ROOT))

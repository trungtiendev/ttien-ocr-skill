#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OCR_SCRIPT="$ROOT/skills/ttien-ocr-skill/scripts/ocr.py"

if command -v python3 >/dev/null 2>&1; then
  exec python3 "$OCR_SCRIPT" update "$@"
elif command -v python >/dev/null 2>&1; then
  exec python "$OCR_SCRIPT" update "$@"
else
  echo "Error: Python >= 3.10 is required." >&2
  exit 1
fi

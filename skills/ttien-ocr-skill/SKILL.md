---
name: ttien-ocr-skill
description: >-
  Run local offline OCR on PDFs and images (scans, complex tables, LaTeX math,
  forms with checkboxes, handwriting, Vietnamese and 90+ languages) into structured
  Markdown, HTML, and JSON layout chunks using Chandra OCR 2 and local llama.cpp
  GGUF models, optionally export structured Word (.docx) documents via the bundled
  docx skill, and manage or switch HuggingFace quantization levels.
---

# ttien-ocr-skill (Local Chandra OCR 2 + HuggingFace GGUF)

Converts PDFs and images (`png`, `jpg`, `webp`, `tiff`, `bmp`, `avif`) locally using `chandra-ocr` backed by `llama-server` and quantized Chandra OCR 2 GGUF models downloaded from HuggingFace (`prithivMLmods/chandra-ocr-2-GGUF`), with integrated structured Word (`.docx`) generation via the bundled `docx` skill (`<skill_dir>/docx/DOCX_SKILL.md`).

Resolve `<skill_dir>` to the directory containing this `SKILL.md`, and run commands with `python "<skill_dir>/scripts/ocr.py" ...` (uses only Python stdlib and auto-starts/manages the local `llama-server`).

## 0. Mandatory Interactive Prompt: Structured Word (.docx) Export

Whenever a user uses `ttien-ocr-skill` to OCR a document or folder:

1. **Check whether the user already specified `.docx` preference** (e.g., explicitly asked to create a `.docx` file or explicitly asked for Markdown/HTML/JSON only).
2. **If NOT already stated, ALWAYS ask the user first** in their language before or when starting OCR:
   - Vietnamese example: *"Bạn có muốn tôi tạo thêm file Word (`.docx`) trình bày có cấu trúc từ kết quả OCR này không?"*
   - English example: *"Would you like me to also generate a structured Word (`.docx`) file from this OCR output?"*
   - For large `batch` folders, also clarify whether they want per-file `.docx` files, a single consolidated summary `.docx`, or Markdown/OCR output only first.
3. **If the user says No:** run OCR normally (`run` or `batch`) and return the OCR output without generating `.docx`.
4. **If the user says Yes (or requested `.docx` upfront):**
   1. Run OCR with `python "<skill_dir>/scripts/ocr.py" ...` (prefer saving to an output directory without `--no-images` when diagrams, stamps, or figures should be embedded into the `.docx`).
   2. **Read `<skill_dir>/docx/DOCX_SKILL.md` in full** and follow every `docx-js` rule and gotcha:
      - A4 page size by default (or US Letter if appropriate).
      - Dual table widths (`columnWidths` on table + `width` on every cell, both in `WidthType.DXA`).
      - Table shading using `ShadingType.CLEAR` (never `SOLID`).
      - Proper `numbering` bullets (never literal `•`), `ImageRun` with explicit `type`, `PageBreak` inside `Paragraph`, no `\n` inside runs (use separate `Paragraph`s).
      - Explicit heading styles (`title`, `heading1`, `heading2`, ...) with `font`, `before`/`after` spacing, and `keepNext: true`; `PositionalTab` for dot-leaders/right alignment.
      - Clean Vietnamese Unicode font (`Times New Roman` or `Arial`) with appropriate headers/footers and page numbers.
   3. Execute the generated Node.js `docx-js` script with:
      ```bash
      python "<skill_dir>/scripts/ocr.py" docx-run <build_docx.js>
      ```
   4. Validate OOXML schema conformance and strip ZIP directory entries (mandatory):
      ```bash
      python "<skill_dir>/scripts/ocr.py" docx-check <output.docx>
      ```
      Confirm it reports `All validations PASSED!`.
   5. If LibreOffice (`soffice`) and `pdftoppm` are installed, optionally render `<output.docx>` to PDF and JPG pages to visually inspect layout; if unavailable, the `docx-check` XSD validation pass is still mandatory.

## 1. Run OCR

```bash
# Stream Markdown directly to stdout (best for reading documents inside an agent)
python "<skill_dir>/scripts/ocr.py" run document.pdf --stdout

# Save Markdown, HTML, layout chunks (<stem>_chunks.json), metadata, and cropped images
python "<skill_dir>/scripts/ocr.py" run document.pdf ./ocr_output

# Specific 1-indexed PDF pages (NOTE: page-range is 1-indexed, e.g. "1-5,7")
python "<skill_dir>/scripts/ocr.py" run document.pdf ./ocr_output --page-range "1-5,7"

# Recursively process a folder of PDFs/images
python "<skill_dir>/scripts/ocr.py" run ./scans ./ocr_output --recursive

# Free GPU VRAM immediately after OCR finishes
python "<skill_dir>/scripts/ocr.py" run document.pdf --stdout --stop-after
```

Common `run` flags:
- `--no-images` / `--no-html` / `--no-chunks`
- `--include-headers-footers`
- `--paginate-output`
- `--reasoning on` (for very hard layouts/handwriting; slower)
- `--quant Q5_K_M` (temporarily use/download a specific quantization)

### Batch Mode (Large Folders / Thousands of Files)
Use `batch` instead of `run --recursive` when processing large nested archives (it preserves the subfolder tree so identical filenames in different folders never overwrite each other, resumes automatically across interruptions, restarts `llama-server` if unhealthy, and defaults to `--max-workers 1 --batch-size 4`):

```bash
# Preview file count without running OCR
python "<skill_dir>/scripts/ocr.py" batch ./archive ./ocr_output --dry-run

# Test first 10 files, lightweight Markdown-only output
python "<skill_dir>/scripts/ocr.py" batch ./archive ./ocr_output --limit 10 --no-images --no-html --no-chunks

# Full resumable batch (Ctrl+C safe; re-running skips completed files)
python "<skill_dir>/scripts/ocr.py" batch ./archive ./ocr_output --no-images --stop-after

# Retry only failed paths recorded in <output_dir>/_batch_failed.txt
python "<skill_dir>/scripts/ocr.py" batch ./archive ./ocr_output --retry-failed
```

Batch tracking files written in `<output_dir>`:
- `_batch_manifest.jsonl`: Per-file status, duration, and output path log
- `_batch_failed.txt`: Relative paths of failed files for `--retry-failed`

## 2. Manage Quantizations

```bash
# Show detected GPU/RAM and available GGUF quantizations
python "<skill_dir>/scripts/ocr.py" models

# Download and switch active quantization (e.g. Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0)
python "<skill_dir>/scripts/ocr.py" switch Q5_K_M --restart

# Pre-download a quantization without switching
python "<skill_dir>/scripts/ocr.py" download Q8_0
```

See [references/quantizations.md](./references/quantizations.md) for the full 14-quantization size and VRAM/RAM table.

## 3. Server, Updates & Environment Health

```bash
# Verify config, binaries, model files, and endpoint health
python "<skill_dir>/scripts/ocr.py" doctor

# Update skill code + refresh AI agent links (add --upgrade-deps / --upgrade-llama / --all)
python "<skill_dir>/scripts/ocr.py" update
python "<skill_dir>/scripts/ocr.py" update --all

# Manage background llama-server manually
python "<skill_dir>/scripts/ocr.py" server status
python "<skill_dir>/scripts/ocr.py" server start
python "<skill_dir>/scripts/ocr.py" server stop
```

### First-Time Machine Setup
If `doctor` reports missing config, `chandra`, `llama-server`, or GGUF files on a new machine, run:

```bash
python "<skill_dir>/scripts/setup_env.py" --quant auto
```

## 4. Output Structure

When an output directory is given, each input file creates `<output_dir>/<stem>/`:
- `<stem>.md`: Extracted Markdown
- `<stem>.html`: Layout-preserving HTML
- `<stem>_chunks.json`: Per-page layout blocks with bounding boxes and labels
- `<stem>_metadata.json`: Page counts, token counts, and block summaries
- Cropped figures/diagrams as image files (unless `--no-images`)

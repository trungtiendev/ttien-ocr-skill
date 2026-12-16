# Chandra OCR 2 GGUF Quantization Guide

Source repository: `prithivMLmods/chandra-ocr-2-GGUF` (HuggingFace).
Every GGUF run requires both a **model weight file** and a **multimodal projector (`mmproj`)** file.

## Multimodal Projectors (`mmproj`)

| Key | Filename | Size | Notes |
|---|---|---|---|
| `f16` | `chandra-ocr-2.mmproj-f16.gguf` | 0.63 GB | Recommended default — preserves full visual sharpness for small text & tables |
| `bf16` | `chandra-ocr-2.mmproj-bf16.gguf` | 0.63 GB | Equivalent to `f16` on BF16-capable GPUs |
| `q8_0` | `chandra-ocr-2.mmproj-q8_0.gguf` | 0.34 GB | Saves ~300 MB VRAM for 4–6 GB GPUs |

## All 14 Model Quantizations

| Quant | File Size | Default MMProj | Min VRAM (GPU) | Min RAM (CPU) | Default Ctx | Recommended Hardware |
|---|---:|---|---:|---:|---:|---|
| `Q2_K` | 1.98 GB | `q8_0` | 3.5 GB | 6 GB | 16384 | Ultra-lightweight fallback; minor quality loss on dense tables |
| `Q3_K_S` | 2.18 GB | `q8_0` | 4.0 GB | 6 GB | 16384 | 4 GB VRAM GPUs / 8 GB RAM laptops |
| `Q3_K_M` | 2.36 GB | `q8_0` | 4.0 GB | 8 GB | 16384 | **Best 4 GB VRAM / 8 GB CPU choice** |
| `Q3_K_L` | 2.51 GB | `q8_0` | 4.5 GB | 8 GB | 16384 | 4.5–5 GB VRAM GPUs |
| `Q4_0` | 2.70 GB | `f16` | 5.5 GB | 8 GB | 32768 | Fast CPU dequantization |
| `Q4_K_S` | 2.72 GB | `f16` | 5.5 GB | 8 GB | 32768 | 6 GB VRAM GPUs (slightly lighter than `Q4_K_M`) |
| `Q4_K_M` | 2.86 GB | `f16` | 6.0 GB | 8 GB | 32768 | **Default balanced pick** (6–8 GB VRAM or >= 12 GB CPU RAM) |
| `Q5_K_S` | 3.19 GB | `f16` | 7.0 GB | 10 GB | 32768 | High accuracy for tables and dense text |
| `Q5_0` | 3.19 GB | `f16` | 7.0 GB | 10 GB | 32768 | 8 GB VRAM GPUs |
| `Q5_K_M` | 3.27 GB | `f16` | 7.5 GB | 12 GB | 32768 | **Best 8 GB VRAM choice** (handwriting & LaTeX math) |
| `Q6_K` | 3.71 GB | `f16` | 9.0 GB | 12 GB | 32768 | **Best 10–12 GB VRAM choice** (near-original quality) |
| `Q8_0` | 4.80 GB | `f16` | 12.0 GB | 16 GB | 32768 | **Near-lossless** (>= 16 GB VRAM or Apple Silicon >= 24 GB) |
| `BF16` | 9.03 GB | `bf16` | 16.0 GB | 24 GB | 32768 | Full precision (BF16 GPUs >= 16–24 GB VRAM) |
| `F16` | 9.03 GB | `f16` | 16.0 GB | 24 GB | 32768 | Full precision (>= 16–24 GB VRAM) |

## Quick Switch Commands

```bash
python scripts/ocr.py models --all
python scripts/ocr.py switch Q5_K_M --restart
python scripts/ocr.py switch Q3_K_M --mmproj q8_0 --restart
```

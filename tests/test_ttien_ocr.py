"""Unit tests for ttien-ocr-skill (no network or GPU required)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "skills" / "ttien-ocr-skill" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import catalog  # noqa: E402
import ocr  # noqa: E402


def test_quant_catalog_and_mmproj_completeness():
    assert len(catalog.QUANT_CATALOG) == 14
    assert set(catalog.MMPROJ_FILES.keys()) == {"f16", "bf16", "q8_0"}

    for qname, info in catalog.QUANT_CATALOG.items():
        assert info["filename"] == f"chandra-ocr-2.{qname}.gguf"
        assert info["default_mmproj"] in catalog.MMPROJ_FILES
        assert info["size_gb"] > 1.0
        assert info["recommended_ctx"] in (16384, 32768)

    assert catalog.normalize_quant("q4_k_m") == "Q4_K_M"
    assert catalog.normalize_quant("  bf16 ") == "BF16"
    assert catalog.normalize_mmproj("Q8_0") == "q8_0"

    with pytest.raises(ValueError, match="Unsupported quantization"):
        catalog.normalize_quant("Q9_ULTRA")
    with pytest.raises(ValueError, match="Unsupported mmproj"):
        catalog.normalize_mmproj("fp32")


@pytest.mark.parametrize(
    ("vram_gb", "ram_gb", "apple", "expected"),
    [
        (24.0, 32.0, False, ("Q8_0", "f16", 99, 32768)),
        (16.0, 32.0, False, ("Q8_0", "f16", 99, 32768)),
        (12.0, 16.0, False, ("Q6_K", "f16", 99, 32768)),
        (8.0, 16.0, False, ("Q5_K_M", "f16", 99, 32768)),
        (6.0, 16.0, False, ("Q4_K_M", "f16", 99, 32768)),
        (4.0, 16.0, False, ("Q3_K_M", "q8_0", 99, 16384)),
        (2.0, 16.0, False, ("Q4_K_M", "f16", 0, 16384)),
        (None, 16.0, False, ("Q4_K_M", "f16", 0, 16384)),
        (None, 8.0, False, ("Q3_K_M", "q8_0", 0, 16384)),
        (None, 32.0, True, ("Q8_0", "f16", 99, 32768)),
        (None, 16.0, True, ("Q6_K", "f16", 99, 32768)),
    ],
)
def test_recommend_quant_tiers(vram_gb, ram_gb, apple, expected):
    assert catalog.recommend_quant(vram_gb, ram_gb, is_apple_silicon=apple) == expected


SAMPLE_B13358_ASSETS = [
    {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://ex/cudart12.zip"},
    {"name": "cudart-llama-bin-win-cuda-13.5-x64.zip", "browser_download_url": "https://ex/cudart13.zip"},
    {"name": "llama-b13358-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://ex/win-cuda12.zip"},
    {"name": "llama-b13358-bin-win-cuda-13.5-x64.zip", "browser_download_url": "https://ex/win-cuda13.zip"},
    {"name": "llama-b13358-bin-win-vulkan-x64.zip", "browser_download_url": "https://ex/win-vulkan.zip"},
    {"name": "llama-b13358-bin-win-cpu-x64.zip", "browser_download_url": "https://ex/win-cpu.zip"},
    {"name": "llama-b13358-bin-macos-arm64.tar.gz", "browser_download_url": "https://ex/macos-arm64.tar.gz"},
    {"name": "cudart-llama-b13358-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://ex/ubuntu-cudart128.tar.gz"},
    {"name": "llama-b13358-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://ex/ubuntu-cuda128.tar.gz"},
    {"name": "llama-b13358-bin-ubuntu-cuda-13.5-x64.tar.gz", "browser_download_url": "https://ex/ubuntu-cuda135.tar.gz"},
    {"name": "llama-b13358-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://ex/ubuntu-vulkan.tar.gz"},
    {"name": "llama-b13358-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://ex/ubuntu-cpu.tar.gz"},
]


def test_select_llama_assets_windows_cuda_versions():
    # Driver CUDA 13.5 -> picks cuda-13.5 + cudart-13.5
    picked_135 = catalog.select_llama_assets(
        SAMPLE_B13358_ASSETS, "windows", "x64", "cuda", cuda_version=(13, 5)
    )
    assert [a["name"] for a in picked_135] == [
        "llama-b13358-bin-win-cuda-13.5-x64.zip",
        "cudart-llama-bin-win-cuda-13.5-x64.zip",
    ]

    # Driver CUDA 12.6 -> must pick 12.4, NOT incompatible 13.5
    picked_126 = catalog.select_llama_assets(
        SAMPLE_B13358_ASSETS, "windows", "x64", "cuda", cuda_version=(12, 6)
    )
    assert [a["name"] for a in picked_126] == [
        "llama-b13358-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]


def test_select_llama_assets_other_platforms():
    win_vulkan = catalog.select_llama_assets(SAMPLE_B13358_ASSETS, "windows", "x64", "vulkan")
    assert [a["name"] for a in win_vulkan] == ["llama-b13358-bin-win-vulkan-x64.zip"]

    win_cpu = catalog.select_llama_assets(SAMPLE_B13358_ASSETS, "windows", "x64", "cpu")
    assert [a["name"] for a in win_cpu] == ["llama-b13358-bin-win-cpu-x64.zip"]

    mac = catalog.select_llama_assets(SAMPLE_B13358_ASSETS, "darwin", "arm64", "metal")
    assert [a["name"] for a in mac] == ["llama-b13358-bin-macos-arm64.tar.gz"]

    linux_cuda = catalog.select_llama_assets(
        SAMPLE_B13358_ASSETS, "linux", "x64", "cuda", cuda_version=(12, 8)
    )
    assert [a["name"] for a in linux_cuda] == [
        "llama-b13358-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b13358-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]

    linux_vulkan = catalog.select_llama_assets(SAMPLE_B13358_ASSETS, "linux", "x64", "vulkan")
    assert [a["name"] for a in linux_vulkan] == ["llama-b13358-bin-ubuntu-vulkan-x64.tar.gz"]

    linux_cpu = catalog.select_llama_assets(SAMPLE_B13358_ASSETS, "linux", "x64", "cpu")
    assert [a["name"] for a in linux_cpu] == ["llama-b13358-bin-ubuntu-x64.tar.gz"]


def test_config_roundtrip_and_env_override(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.env"
    values = {
        "TTIEN_OCR_DATA_DIR": "C:/Program Files/ttien ocr",
        "TTIEN_OCR_QUANT": "Q4_K_M",
        "TTIEN_OCR_PORT": "8081",
        "VLLM_API_BASE": "http://127.0.0.1:8081/v1",
    }
    catalog.save_config(values, config_path=cfg_file)
    loaded = catalog.load_config(config_path=cfg_file)
    assert loaded["TTIEN_OCR_DATA_DIR"] == "C:/Program Files/ttien ocr"
    assert loaded["TTIEN_OCR_QUANT"] == "Q4_K_M"

    monkeypatch.setenv("TTIEN_OCR_QUANT", "Q8_0")
    overridden = catalog.load_config(config_path=cfg_file)
    assert overridden["TTIEN_OCR_QUANT"] == "Q8_0"


def test_ocr_cli_parsing_and_command_builder(tmp_path):
    sample_file = tmp_path / "doc.pdf"
    sample_file.write_bytes(b"%PDF-1.4")

    # Implicit path shortcut expands to 'run'
    pre = ocr.preprocess_argv([str(sample_file), "--stdout"])
    assert pre[0] == "run"

    parser = ocr.build_parser()
    ns_run = parser.parse_args(["run", str(sample_file), "./out", "--page-range", "1-3,5", "--no-images", "-r"])
    assert ns_run.command == "run"
    assert ns_run.page_range == "1-3,5"
    assert ns_run.no_images is True
    assert ns_run.recursive is True

    cmd = ocr.build_chandra_command(
        chandra_bin="/venv/bin/chandra",
        input_path=sample_file,
        output_path="./out",
        port=8081,
        page_range="1-3,5",
        recursive=True,
        no_images=True,
    )
    assert cmd[:4] == ["/venv/bin/chandra", str(sample_file), "./out", "--method"]
    assert "vllm" in cmd
    assert "--vllm-api-base" in cmd
    assert "http://127.0.0.1:8081/v1" in cmd
    assert "--page-range" in cmd
    assert "--no-images" in cmd
    assert "--recursive" in cmd

    assert parser.parse_args(["models", "--all"]).all is True
    assert parser.parse_args(["switch", "Q5_K_M", "--restart"]).restart is True
    assert parser.parse_args(["server", "status"]).server_action == "status"
    assert parser.parse_args(["doctor"]).command == "doctor"

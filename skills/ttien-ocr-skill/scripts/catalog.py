"""Quantization catalog, hardware detection, asset selection, and config helpers.

This module uses ONLY Python standard library so `skills/ttien-ocr-skill/scripts/`
remains completely self-contained when distributed via `npx skills add` or cloned.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_HF_REPO = "prithivMLmods/chandra-ocr-2-GGUF"
DEFAULT_PORT = 8081
DEFAULT_MODEL_ALIAS = "chandra"

MMPROJ_FILES: dict[str, dict[str, Any]] = {
    "f16": {
        "filename": "chandra-ocr-2.mmproj-f16.gguf",
        "size_gb": 0.63,
        "notes": "Khuyên dùng — giữ độ nét ảnh tốt nhất",
    },
    "bf16": {
        "filename": "chandra-ocr-2.mmproj-bf16.gguf",
        "size_gb": 0.63,
        "notes": "Tương đương f16 trên GPU hỗ trợ BF16",
    },
    "q8_0": {
        "filename": "chandra-ocr-2.mmproj-q8_0.gguf",
        "size_gb": 0.34,
        "notes": "Nhẹ hơn ~300 MB cho GPU VRAM thấp (4-6 GB)",
    },
}

QUANT_CATALOG: dict[str, dict[str, Any]] = {
    "Q2_K": {
        "filename": "chandra-ocr-2.Q2_K.gguf",
        "size_gb": 1.98,
        "default_mmproj": "q8_0",
        "min_vram_gb": 3.5,
        "min_ram_gb": 6.0,
        "recommended_ctx": 16384,
        "tier": "ultra-light",
        "notes": "Siêu nhẹ cho máy yếu; chất lượng OCR giảm ở chữ nhỏ/bảng phức tạp",
    },
    "Q3_K_S": {
        "filename": "chandra-ocr-2.Q3_K_S.gguf",
        "size_gb": 2.18,
        "default_mmproj": "q8_0",
        "min_vram_gb": 4.0,
        "min_ram_gb": 6.0,
        "recommended_ctx": 16384,
        "tier": "light",
        "notes": "Nhẹ, phù hợp GPU 4 GB hoặc máy RAM 6-8 GB",
    },
    "Q3_K_M": {
        "filename": "chandra-ocr-2.Q3_K_M.gguf",
        "size_gb": 2.36,
        "default_mmproj": "q8_0",
        "min_vram_gb": 4.0,
        "min_ram_gb": 8.0,
        "recommended_ctx": 16384,
        "tier": "light",
        "notes": "Tốt cho GPU 4 GB VRAM hoặc chạy CPU trên máy RAM 8 GB",
    },
    "Q3_K_L": {
        "filename": "chandra-ocr-2.Q3_K_L.gguf",
        "size_gb": 2.51,
        "default_mmproj": "q8_0",
        "min_vram_gb": 4.5,
        "min_ram_gb": 8.0,
        "recommended_ctx": 16384,
        "tier": "light",
        "notes": "Nhỉnh hơn Q3_K_M một chút, hợp GPU 4.5-5 GB",
    },
    "Q4_0": {
        "filename": "chandra-ocr-2.Q4_0.gguf",
        "size_gb": 2.70,
        "default_mmproj": "f16",
        "min_vram_gb": 5.5,
        "min_ram_gb": 8.0,
        "recommended_ctx": 32768,
        "tier": "balanced",
        "notes": "4-bit cơ bản, giải nén nhanh trên CPU",
    },
    "Q4_K_S": {
        "filename": "chandra-ocr-2.Q4_K_S.gguf",
        "size_gb": 2.72,
        "default_mmproj": "f16",
        "min_vram_gb": 5.5,
        "min_ram_gb": 8.0,
        "recommended_ctx": 32768,
        "tier": "balanced",
        "notes": "Cân bằng tốt cho GPU 6 GB VRAM (nhẹ hơn Q4_K_M ~140 MB)",
    },
    "Q4_K_M": {
        "filename": "chandra-ocr-2.Q4_K_M.gguf",
        "size_gb": 2.86,
        "default_mmproj": "f16",
        "min_vram_gb": 6.0,
        "min_ram_gb": 8.0,
        "recommended_ctx": 32768,
        "tier": "recommended",
        "notes": "Khuyên dùng mặc định cho GPU 6-8 GB VRAM hoặc CPU RAM >= 12 GB",
    },
    "Q5_K_S": {
        "filename": "chandra-ocr-2.Q5_K_S.gguf",
        "size_gb": 3.19,
        "default_mmproj": "f16",
        "min_vram_gb": 7.0,
        "min_ram_gb": 10.0,
        "recommended_ctx": 32768,
        "tier": "high",
        "notes": "Độ chính xác cao cho bảng biểu và chữ nhỏ",
    },
    "Q5_0": {
        "filename": "chandra-ocr-2.Q5_0.gguf",
        "size_gb": 3.19,
        "default_mmproj": "f16",
        "min_vram_gb": 7.0,
        "min_ram_gb": 10.0,
        "recommended_ctx": 32768,
        "tier": "high",
        "notes": "5-bit cơ bản, phù hợp GPU 8 GB VRAM",
    },
    "Q5_K_M": {
        "filename": "chandra-ocr-2.Q5_K_M.gguf",
        "size_gb": 3.27,
        "default_mmproj": "f16",
        "min_vram_gb": 7.5,
        "min_ram_gb": 12.0,
        "recommended_ctx": 32768,
        "tier": "high",
        "notes": "Rất nét với chữ viết tay, công thức toán; khuyên dùng cho GPU 8 GB",
    },
    "Q6_K": {
        "filename": "chandra-ocr-2.Q6_K.gguf",
        "size_gb": 3.71,
        "default_mmproj": "f16",
        "min_vram_gb": 9.0,
        "min_ram_gb": 12.0,
        "recommended_ctx": 32768,
        "tier": "very-high",
        "notes": "Chất lượng gần như gốc, phù hợp GPU 10-12 GB VRAM",
    },
    "Q8_0": {
        "filename": "chandra-ocr-2.Q8_0.gguf",
        "size_gb": 4.80,
        "default_mmproj": "f16",
        "min_vram_gb": 12.0,
        "min_ram_gb": 16.0,
        "recommended_ctx": 32768,
        "tier": "near-lossless",
        "notes": "Gần như không suy hao (near-lossless), hợp GPU >= 16 GB / Mac >= 24 GB",
    },
    "BF16": {
        "filename": "chandra-ocr-2.BF16.gguf",
        "size_gb": 9.03,
        "default_mmproj": "bf16",
        "min_vram_gb": 16.0,
        "min_ram_gb": 24.0,
        "recommended_ctx": 32768,
        "tier": "full",
        "notes": "Bản gốc BF16 chưa nén, cần GPU >= 16-24 GB VRAM",
    },
    "F16": {
        "filename": "chandra-ocr-2.F16.gguf",
        "size_gb": 9.03,
        "default_mmproj": "f16",
        "min_vram_gb": 16.0,
        "min_ram_gb": 24.0,
        "recommended_ctx": 32768,
        "tier": "full",
        "notes": "Bản gốc FP16 chưa nén, cần GPU >= 16-24 GB VRAM",
    },
}

FEATURED_QUANTS = ["Q2_K", "Q3_K_M", "Q4_K_S", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"]

_QUANT_LOOKUP = {k.upper(): k for k in QUANT_CATALOG}
_MMPROJ_LOOKUP = {k.lower(): k for k in MMPROJ_FILES}


def normalize_quant(name: str) -> str:
    """Validate and normalize a quantization identifier (case-insensitive)."""
    cleaned = name.strip().upper()
    if cleaned not in _QUANT_LOOKUP:
        valid = ", ".join(QUANT_CATALOG.keys())
        raise ValueError(f"Unsupported quantization '{name}'. Valid options: {valid}")
    return _QUANT_LOOKUP[cleaned]


def normalize_mmproj(name: str) -> str:
    """Validate and normalize an mmproj precision identifier (case-insensitive)."""
    cleaned = name.strip().lower()
    if cleaned not in _MMPROJ_LOOKUP:
        valid = ", ".join(MMPROJ_FILES.keys())
        raise ValueError(f"Unsupported mmproj '{name}'. Valid options: {valid}")
    return _MMPROJ_LOOKUP[cleaned]


def detect_ram_gb() -> float:
    """Detect total system physical RAM in GiB (cross-platform)."""
    sys_name = platform.system().lower()
    try:
        if sys_name == "windows":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(stat.ullTotalPhys / (1024**3), 1)
        elif sys_name == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5)
            return round(int(out.strip()) / (1024**3), 1)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 1)
    except Exception:
        pass
    return 8.0


def parse_cuda_version_from_smi(smi_banner: str) -> tuple[int, int] | None:
    """Parse CUDA driver version from nvidia-smi banner output."""
    m = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)", smi_banner)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return None


def detect_nvidia_gpu() -> dict[str, Any] | None:
    """Detect primary NVIDIA GPU name, VRAM (GiB), and driver CUDA version via nvidia-smi."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None

    try:
        query_out = subprocess.check_output(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        lines = [line.strip() for line in query_out.splitlines() if line.strip()]
        if not lines:
            return None
        parts = [p.strip() for p in lines[0].split(",")]
        gpu_name = parts[0] if parts else "NVIDIA GPU"
        vram_mb = float(parts[1]) if len(parts) > 1 else 0.0
        vram_gb = round(vram_mb / 1024.0, 1)
    except Exception:
        return None

    cuda_version: tuple[int, int] | None = None
    try:
        smi_banner = subprocess.check_output(
            [nvidia_smi],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        cuda_version = parse_cuda_version_from_smi(smi_banner)
    except Exception:
        pass

    return {
        "name": gpu_name,
        "vram_gb": vram_gb,
        "cuda_version": cuda_version,
    }


def recommend_quant(
    vram_gb: float | None,
    ram_gb: float,
    is_apple_silicon: bool = False,
) -> tuple[str, str, int, int]:
    """Recommend (quant, mmproj, ngl, ctx) given hardware memory."""
    effective_vram = vram_gb
    if effective_vram is None and is_apple_silicon:
        effective_vram = ram_gb * 0.7

    if effective_vram is not None and effective_vram > 0:
        if effective_vram >= 16.0:
            return ("Q8_0", "f16", 99, 32768)
        if effective_vram >= 10.0:
            return ("Q6_K", "f16", 99, 32768)
        if effective_vram >= 7.5:
            return ("Q5_K_M", "f16", 99, 32768)
        if effective_vram >= 5.5:
            return ("Q4_K_M", "f16", 99, 32768)
        if effective_vram >= 3.8:
            return ("Q3_K_M", "q8_0", 99, 16384)
        # GPU with < 3.8 GB VRAM: fall back to CPU offload
        if ram_gb >= 12.0:
            return ("Q4_K_M", "f16", 0, 16384)
        return ("Q3_K_M", "q8_0", 0, 16384)

    if ram_gb >= 12.0:
        return ("Q4_K_M", "f16", 0, 16384)
    return ("Q3_K_M", "q8_0", 0, 16384)


def _normalize_os_arch() -> tuple[str, str]:
    sys_name = platform.system().lower()
    if sys_name.startswith("win"):
        os_name = "windows"
    elif sys_name == "darwin":
        os_name = "darwin"
    else:
        os_name = "linux"

    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        arch = "x64"
    return os_name, arch


def detect_hardware() -> dict[str, Any]:
    """Detect OS, CPU arch, RAM, GPU, and compute recommended settings."""
    os_name, arch = _normalize_os_arch()
    ram_gb = detect_ram_gb()
    nvidia = detect_nvidia_gpu()

    is_apple_silicon = os_name == "darwin" and arch == "arm64"

    if nvidia is not None:
        gpu_vendor = "nvidia"
        gpu_name = nvidia["name"]
        vram_gb = nvidia["vram_gb"]
        cuda_version = nvidia["cuda_version"]
        recommended_backend = "cuda"
    elif is_apple_silicon:
        gpu_vendor = "apple"
        gpu_name = "Apple Silicon (Metal Unified Memory)"
        vram_gb = None
        cuda_version = None
        recommended_backend = "metal"
    else:
        gpu_vendor = "other"
        gpu_name = "CPU"
        vram_gb = None
        cuda_version = None
        recommended_backend = "cpu"

    rec_quant, rec_mmproj, rec_ngl, rec_ctx = recommend_quant(
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        is_apple_silicon=is_apple_silicon,
    )

    # If NVIDIA GPU has < 3.8 GB VRAM, recommend CPU backend unless user overrides
    if nvidia is not None and rec_ngl == 0:
        recommended_backend = "cpu"

    return {
        "os": os_name,
        "arch": arch,
        "ram_gb": ram_gb,
        "gpu_vendor": gpu_vendor,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cuda_version": cuda_version,
        "recommended_backend": recommended_backend,
        "recommended_quant": rec_quant,
        "recommended_mmproj": rec_mmproj,
        "recommended_ngl": rec_ngl,
        "recommended_ctx": rec_ctx,
    }


def _pick_cuda_asset(
    assets: list[dict[str, Any]],
    main_pattern: re.Pattern[str],
    cudart_prefix: str,
    arch: str,
    cuda_version: tuple[int, int] | None,
) -> list[dict[str, Any]]:
    candidates: list[tuple[tuple[int, int], dict[str, Any]]] = []
    for asset in assets:
        name = asset.get("name", "")
        m = main_pattern.match(name)
        if m:
            ver = (int(m.group(1)), int(m.group(2)))
            candidates.append((ver, asset))

    if not candidates:
        return []

    if cuda_version is not None:
        compatible = [c for c in candidates if c[0] <= cuda_version]
        if compatible:
            chosen_ver, chosen_main = max(compatible, key=lambda item: item[0])
        else:
            chosen_ver, chosen_main = min(candidates, key=lambda item: item[0])
    else:
        chosen_ver, chosen_main = min(candidates, key=lambda item: item[0])

    selected = [chosen_main]
    ver_str = f"{chosen_ver[0]}.{chosen_ver[1]}"
    cudart_re = re.compile(
        rf"^{re.escape(cudart_prefix)}{re.escape(ver_str)}-{re.escape(arch)}\.(zip|tar\.gz)$"
    )
    for asset in assets:
        if cudart_re.match(asset.get("name", "")):
            selected.append(asset)
            break
    return selected


def select_llama_assets(
    assets: list[dict[str, Any]],
    os_name: str,
    arch: str,
    backend: str,
    cuda_version: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Select matching ggml-org/llama.cpp release binary archives for the host."""
    os_norm = os_name.lower()
    arch_norm = arch.lower()
    backend_norm = backend.lower()

    selected: list[dict[str, Any]] = []

    if os_norm == "darwin":
        pat = re.compile(rf"^llama-b\d+-bin-macos-{re.escape(arch_norm)}\.tar\.gz$")
        selected = [a for a in assets if pat.match(a.get("name", ""))]
    elif os_norm == "windows":
        if backend_norm == "cuda":
            main_pat = re.compile(
                rf"^llama-b\d+-bin-win-cuda-(\d+)\.(\d+)-{re.escape(arch_norm)}\.zip$"
            )
            selected = _pick_cuda_asset(
                assets,
                main_pat,
                "cudart-llama-bin-win-cuda-",
                arch_norm,
                cuda_version,
            )
        elif backend_norm == "vulkan":
            pat = re.compile(rf"^llama-b\d+-bin-win-vulkan-{re.escape(arch_norm)}\.zip$")
            selected = [a for a in assets if pat.match(a.get("name", ""))]
        else:
            pat = re.compile(rf"^llama-b\d+-bin-win-cpu-{re.escape(arch_norm)}\.zip$")
            selected = [a for a in assets if pat.match(a.get("name", ""))]
    elif os_norm == "linux":
        if backend_norm == "cuda":
            main_pat = re.compile(
                rf"^llama-b\d+-bin-ubuntu-cuda-(\d+)\.(\d+)-{re.escape(arch_norm)}\.tar\.gz$"
            )
            selected = _pick_cuda_asset(
                assets,
                main_pat,
                "",
                arch_norm,
                cuda_version,
            )
            # Linux cudart archives include build tag: cudart-llama-b13358-bin-ubuntu-cuda-12.8-x64.tar.gz
            if selected:
                m = main_pat.match(selected[0]["name"])
                if m:
                    ver_str = f"{m.group(1)}.{m.group(2)}"
                    linux_cudart_re = re.compile(
                        rf"^cudart-llama-b\d+-bin-ubuntu-cuda-{re.escape(ver_str)}-{re.escape(arch_norm)}\.tar\.gz$"
                    )
                    for asset in assets:
                        if linux_cudart_re.match(asset.get("name", "")):
                            selected.append(asset)
                            break
        elif backend_norm == "vulkan":
            pat = re.compile(rf"^llama-b\d+-bin-ubuntu-vulkan-{re.escape(arch_norm)}\.tar\.gz$")
            selected = [a for a in assets if pat.match(a.get("name", ""))]
        else:
            pat = re.compile(rf"^llama-b\d+-bin-ubuntu-{re.escape(arch_norm)}\.tar\.gz$")
            selected = [a for a in assets if pat.match(a.get("name", ""))]

    if not selected:
        os_hint = "win-" if os_norm == "windows" else ("macos-" if os_norm == "darwin" else "ubuntu-")
        avail = [a.get("name", "") for a in assets if os_hint in a.get("name", "")]
        raise RuntimeError(
            f"No matching llama.cpp release asset for os={os_norm}, arch={arch_norm}, "
            f"backend={backend_norm}. Available {os_hint}* assets: {avail}"
        )

    return selected


def get_config_path() -> Path:
    """Return path to the ttien-ocr config.env file."""
    override = os.environ.get("TTIEN_OCR_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "ttien-ocr" / "config.env"


def _strip_outer_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        return val[1:-1]
    return val


def load_config(config_path: Path | None = None) -> dict[str, str]:
    """Load config.env and overlay explicit TTIEN_OCR_* / VLLM_* env vars."""
    path = config_path or get_config_path()
    data: dict[str, str] = {}

    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = _strip_outer_quotes(val.strip())
            if key:
                data[key] = val

    for env_key, env_val in os.environ.items():
        if env_key.startswith("TTIEN_OCR_") or env_key.startswith("VLLM_"):
            data[env_key] = env_val

    return data


def _format_env_value(val: str) -> str:
    if any(ch in val for ch in (" ", "\t", "#")):
        escaped = val.replace('"', '\\"')
        return f'"{escaped}"'
    return val


def save_config(values: dict[str, str], config_path: Path | None = None) -> Path:
    """Persist configuration dictionary cleanly to config.env."""
    path = config_path or get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    ordered_groups = [
        ("Paths & Runtime", [
            "TTIEN_OCR_DATA_DIR",
            "TTIEN_OCR_CHANDRA_BIN",
            "TTIEN_OCR_VENV_PYTHON",
            "TTIEN_OCR_LLAMA_SERVER",
            "TTIEN_OCR_MODELS_DIR",
        ]),
        ("Active Model & Quantization", [
            "TTIEN_OCR_HF_REPO",
            "TTIEN_OCR_QUANT",
            "TTIEN_OCR_MMPROJ",
            "TTIEN_OCR_MODEL_PATH",
            "TTIEN_OCR_MMPROJ_PATH",
        ]),
        ("Server Settings", [
            "TTIEN_OCR_PORT",
            "TTIEN_OCR_CTX",
            "TTIEN_OCR_NGL",
            "TTIEN_OCR_REASONING",
        ]),
        ("Chandra OpenAI/vLLM Compatibility", [
            "VLLM_API_BASE",
            "VLLM_MODEL_NAME",
            "VLLM_API_KEY",
        ]),
    ]

    lines = [
        "# ttien-ocr-skill local configuration",
        "# Managed by setup_env.py and ocr.py",
        "",
    ]

    written_keys: set[str] = set()
    for heading, keys in ordered_groups:
        group_lines = []
        for k in keys:
            if k in values and values[k] != "":
                group_lines.append(f"{k}={_format_env_value(str(values[k]))}")
                written_keys.add(k)
        if group_lines:
            lines.append(f"# {heading}")
            lines.extend(group_lines)
            lines.append("")

    extra_keys = sorted(k for k in values if k not in written_keys and values[k] != "")
    if extra_keys:
        lines.append("# Extra")
        for k in extra_keys:
            lines.append(f"{k}={_format_env_value(str(values[k]))}")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def find_llama_server(llama_dir: Path) -> Path | None:
    """Locate llama-server executable inside llama_dir (including nested folders)."""
    if not llama_dir.exists():
        return None
    exe_name = "llama-server.exe" if platform.system().lower() == "windows" else "llama-server"
    direct = llama_dir / exe_name
    if direct.is_file():
        return direct
    for candidate in sorted(llama_dir.rglob(exe_name)):
        if candidate.is_file():
            return candidate
    return None

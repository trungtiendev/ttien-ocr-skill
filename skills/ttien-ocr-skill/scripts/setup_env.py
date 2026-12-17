"""Cross-platform installer, llama.cpp fetcher, HuggingFace GGUF downloader, and agent skill linker."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import catalog  # noqa: E402

VENV_PACKAGES = [
    "chandra-ocr>=0.3.0",
    "huggingface-hub>=0.25.0",
    "defusedxml>=0.7.1",
    "lxml>=5.0.0",
]


def configure_utf8_stdio() -> None:
    """Ensure stdout/stderr never crash on Unicode/Vietnamese output on Windows."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def is_windows() -> bool:
    return platform.system().lower().startswith("win")


def get_venv_python(venv_dir: Path) -> Path:
    if is_windows():
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def get_venv_chandra(venv_dir: Path) -> Path:
    if is_windows():
        return venv_dir / "Scripts" / "chandra.exe"
    return venv_dir / "bin" / "chandra"


def print_hardware_summary(hw: dict[str, Any]) -> None:
    cuda_str = (
        f"CUDA {hw['cuda_version'][0]}.{hw['cuda_version'][1]}"
        if hw.get("cuda_version")
        else "N/A"
    )
    vram_str = f"{hw['vram_gb']} GB VRAM" if hw.get("vram_gb") is not None else "Shared/None"
    print("== Hardware Detected ==")
    print(f"  OS / Arch : {hw['os']} / {hw['arch']}")
    print(f"  RAM       : {hw['ram_gb']} GB")
    print(f"  GPU       : {hw['gpu_name']} ({vram_str}, {cuda_str})")
    print(
        f"  Suggested : backend={hw['recommended_backend']}, "
        f"quant={hw['recommended_quant']} (mmproj={hw['recommended_mmproj']}), "
        f"ngl={hw['recommended_ngl']}, ctx={hw['recommended_ctx']}"
    )


def print_quant_table(
    hw: dict[str, Any],
    show_all: bool = True,
    active_quant: str | None = None,
    models_dir: Path | None = None,
) -> None:
    keys = list(catalog.QUANT_CATALOG.keys()) if show_all else catalog.FEATURED_QUANTS
    rec = hw["recommended_quant"]

    print("\n== Chandra OCR 2 GGUF Quantizations ==")
    header = f"  {'#':>2}  {'Quant':<8} {'Model':>7} {'MMProj':<8} {'Min VRAM':>9} {'Min RAM':>8}  {'Status':<22} Notes"
    print(header)
    print("  " + "-" * (len(header) + 18))

    for idx, q in enumerate(keys, 1):
        info = catalog.QUANT_CATALOG[q]
        mm_key = info["default_mmproj"]
        tags: list[str] = []
        if active_quant and q == active_quant:
            tags.append("ACTIVE")
        if q == rec:
            tags.append("recommended")
        if models_dir is not None:
            model_file = models_dir / info["filename"]
            if model_file.is_file() and model_file.stat().st_size > 100 * 1024 * 1024:
                tags.append("downloaded")
        status_str = "[" + ", ".join(tags) + "]" if tags else "[remote]"
        print(
            f"  {idx:>2}  {q:<8} {info['size_gb']:>5.2f}GB {mm_key:<8} "
            f"{info['min_vram_gb']:>6.1f} GB {info['min_ram_gb']:>5.0f} GB  "
            f"{status_str:<22} {info['notes']}"
        )


def choose_quant_interactive(
    hw: dict[str, Any],
    models_dir: Path | None = None,
) -> tuple[str, str]:
    """Prompt user interactively to choose a quantization and mmproj."""
    print_quant_table(hw, show_all=False, models_dir=models_dir)
    rec_quant = hw["recommended_quant"]
    print("\nGõ số thứ tự, tên quant (vd: Q4_K_M, Q5_K_M, Q8_0), 'all' để xem tất cả 14 bản,")
    print(f"hoặc nhấn Enter để dùng bản khuyên dùng [{rec_quant}]:")

    while True:
        try:
            raw = input("Chọn bản lượng tử hóa > ").strip()
        except EOFError:
            raw = ""
        if not raw:
            chosen_quant = rec_quant
            break
        if raw.lower() == "all":
            print_quant_table(hw, show_all=True, models_dir=models_dir)
            continue
        if raw.isdigit():
            idx = int(raw)
            pool = catalog.FEATURED_QUANTS
            if 1 <= idx <= len(pool):
                chosen_quant = pool[idx - 1]
                break
            all_pool = list(catalog.QUANT_CATALOG.keys())
            if 1 <= idx <= len(all_pool):
                chosen_quant = all_pool[idx - 1]
                break
            print(f"Số không hợp lệ (1-{len(all_pool)}). Thử lại.")
            continue
        try:
            chosen_quant = catalog.normalize_quant(raw)
            break
        except ValueError as exc:
            print(exc)

    default_mm = catalog.QUANT_CATALOG[chosen_quant]["default_mmproj"]
    return chosen_quant, default_mm


def _install_venv_packages(venv_python: Path, pkgs: list[str], upgrade: bool = False) -> None:
    """Install or upgrade packages inside an existing virtual environment."""
    if not pkgs:
        return
    uv_bin = shutil.which("uv")
    cmd_args = ["install", *(["--upgrade"] if upgrade else [])]
    if uv_bin:
        subprocess.run(
            [uv_bin, "pip", *cmd_args, "--python", str(venv_python), *pkgs],
            check=True,
        )
    else:
        if not upgrade:
            subprocess.run(
                [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
                check=True,
            )
        subprocess.run(
            [str(venv_python), "-m", "pip", *cmd_args, *pkgs],
            check=True,
        )


def ensure_venv_and_chandra(data_dir: Path) -> tuple[Path, Path]:
    """Create .venv inside data_dir and install chandra-ocr + supporting packages."""
    venv_dir = data_dir / ".venv"
    venv_python = get_venv_python(venv_dir)
    chandra_bin = get_venv_chandra(venv_dir)

    uv_bin = shutil.which("uv")
    if not venv_python.exists():
        print(f"[1/4] Creating Python virtual environment at {venv_dir} ...")
        if uv_bin:
            res = subprocess.run([uv_bin, "venv", "--python", "3.12", str(venv_dir)], check=False)
            if res.returncode != 0:
                subprocess.run([uv_bin, "venv", str(venv_dir)], check=True)
        else:
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    else:
        print(f"[1/4] Reusing existing virtual environment at {venv_dir}")

    if not chandra_bin.exists():
        print("      Installing chandra-ocr, huggingface-hub, defusedxml, and lxml ...")
        _install_venv_packages(venv_python, VENV_PACKAGES, upgrade=False)
    else:
        # Ensure supporting packages (huggingface-hub, defusedxml, lxml) are available
        probe = subprocess.run(
            [
                str(venv_python),
                "-c",
                (
                    "import importlib.util as u; "
                    "mods = {'huggingface_hub': 'huggingface-hub>=0.25.0', "
                    "'defusedxml': 'defusedxml>=0.7.1', 'lxml': 'lxml>=5.0.0'}; "
                    "missing = [pkg for mod, pkg in mods.items() if u.find_spec(mod) is None]; "
                    "print('\\n'.join(missing))"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        missing_pkgs = [line.strip() for line in probe.stdout.splitlines() if line.strip()]
        if probe.returncode != 0:
            missing_pkgs = ["huggingface-hub>=0.25.0", "defusedxml>=0.7.1", "lxml>=5.0.0"]
        if missing_pkgs:
            print(f"      Installing missing venv dependencies: {', '.join(missing_pkgs)} ...")
            _install_venv_packages(venv_python, missing_pkgs, upgrade=False)

    if not chandra_bin.exists():
        raise RuntimeError(f"Expected chandra executable not found at {chandra_bin}")

    return venv_python, chandra_bin


def upgrade_venv_deps(venv_python: Path) -> None:
    """Upgrade chandra-ocr and supporting packages inside an existing virtual environment."""
    if not venv_python.exists():
        raise FileNotFoundError(f"Virtual environment python not found: {venv_python}")
    print(f"Upgrading Python packages ({', '.join(VENV_PACKAGES)}) in {venv_python.parent.parent} ...")
    _install_venv_packages(venv_python, VENV_PACKAGES, upgrade=True)


def _github_request(url: str) -> Any:
    headers = {
        "User-Agent": "ttien-ocr-skill/1.0",
        "Accept": "application/vnd.github+json",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_llama_release(build_tag: str | None = None) -> dict[str, Any]:
    """Fetch a ggml-org/llama.cpp release with binary assets (tag bXXXX)."""
    if build_tag:
        url = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{build_tag}"
        rel = _github_request(url)
        if not rel.get("assets"):
            raise RuntimeError(f"llama.cpp release {build_tag} has no binary assets.")
        return rel

    releases = _github_request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
    )
    for rel in releases:
        tag = str(rel.get("tag_name", ""))
        if re.match(r"^b\d+$", tag) and rel.get("assets"):
            return rel
    raise RuntimeError("Could not find a recent llama.cpp bXXXX release with binary assets.")


def download_url_resumable(url: str, dest_path: Path, label: str | None = None) -> Path:
    """Download URL to dest_path with HTTP Range resume and progress output."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    existing = part_path.stat().st_size if part_path.exists() else 0

    headers = {"User-Agent": "ttien-ocr-skill/1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token.strip()}"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as err:
        if err.code == 416 and existing > 0:
            part_path.replace(dest_path)
            return dest_path
        raise

    status = getattr(resp, "status", 200)
    mode = "ab" if status == 206 and existing > 0 else "wb"
    if mode == "wb":
        existing = 0

    content_len = resp.headers.get("Content-Length")
    total = (int(content_len) + existing) if content_len and content_len.isdigit() else None
    name = label or dest_path.name
    downloaded = existing
    last_print = -1

    with resp, open(part_path, mode) as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = int(downloaded * 100 / total)
                if pct != last_print and (pct % 5 == 0 or pct == 100):
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    print(f"\r      {name}: {pct:3d}% ({mb_done:.1f}/{mb_tot:.1f} MB)", end="", flush=True)
                    last_print = pct
            else:
                mb_done = downloaded / (1024 * 1024)
                print(f"\r      {name}: {mb_done:.1f} MB", end="", flush=True)
    print()
    part_path.replace(dest_path)
    return dest_path


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir)
    else:
        raise RuntimeError(f"Unsupported archive format: {archive_path.name}")


def ensure_llama_server(
    data_dir: Path,
    hw: dict[str, Any],
    backend: str = "auto",
    build_tag: str | None = None,
    reuse_llama_dir: Path | None = None,
    force_download: bool = False,
) -> Path:
    """Ensure llama-server binary is available, downloading from GitHub if needed."""
    if reuse_llama_dir is not None:
        server = catalog.find_llama_server(reuse_llama_dir)
        if not server:
            raise FileNotFoundError(
                f"llama-server executable not found inside --reuse-llama-dir: {reuse_llama_dir}"
            )
        print(f"[2/4] Reusing llama-server at {server}")
        return server

    llama_dir = data_dir / "tools" / "llama.cpp"
    existing = catalog.find_llama_server(llama_dir)
    if existing and not build_tag and not force_download:
        print(f"[2/4] Reusing installed llama-server at {existing}")
        return existing

    resolved_backend = hw["recommended_backend"] if backend == "auto" else backend.lower()
    print(f"[2/4] Downloading llama.cpp ({resolved_backend} backend) ...")
    release = fetch_llama_release(build_tag)
    tag_name = release["tag_name"]
    assets = catalog.select_llama_assets(
        release["assets"],
        os_name=hw["os"],
        arch=hw["arch"],
        backend=resolved_backend,
        cuda_version=hw.get("cuda_version"),
    )

    llama_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ttien_llama_") as tmp:
        tmp_dir = Path(tmp)
        for asset in assets:
            archive_file = tmp_dir / asset["name"]
            download_url_resumable(asset["browser_download_url"], archive_file, label=asset["name"])
            print(f"      Extracting {asset['name']} ...")
            _extract_archive(archive_file, llama_dir)

    server = catalog.find_llama_server(llama_dir)
    if not server:
        raise RuntimeError(f"Extracted llama.cpp {tag_name}, but llama-server executable was not found in {llama_dir}")

    if not is_windows():
        mode = server.stat().st_mode
        server.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    (llama_dir / "BUILD.txt").write_text(f"{tag_name}\n", encoding="utf-8")
    print(f"      llama-server ready ({tag_name}): {server}")
    return server


def download_hf_file(
    repo_id: str,
    filename: str,
    models_dir: Path,
    venv_python: Path | None = None,
) -> Path:
    """Download a single GGUF file from HuggingFace into models_dir (with caching & resume)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / filename
    if target.is_file() and target.stat().st_size > 100 * 1024 * 1024:
        size_gb = target.stat().st_size / (1024**3)
        print(f"      [cached] {filename} ({size_gb:.2f} GB)")
        return target

    if venv_python and venv_python.exists():
        code = (
            "from huggingface_hub import hf_hub_download; "
            "import sys; "
            "p = hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], local_dir=sys.argv[3]); "
            "print(p)"
        )
        res = subprocess.run(
            [str(venv_python), "-c", code, repo_id, filename, str(models_dir)],
            check=False,
        )
        if res.returncode == 0 and target.is_file():
            return target
        print("      huggingface_hub download failed or incomplete, falling back to HTTP resume...")

    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{hf_endpoint}/{repo_id}/resolve/main/{filename}"
    return download_url_resumable(url, target, label=filename)


def download_model_files(
    repo_id: str,
    quant: str,
    mmproj: str,
    models_dir: Path,
    venv_python: Path | None = None,
) -> tuple[Path, Path]:
    """Download both the quantized GGUF model and its mmproj file."""
    q_norm = catalog.normalize_quant(quant)
    m_norm = catalog.normalize_mmproj(mmproj)
    model_filename = catalog.QUANT_CATALOG[q_norm]["filename"]
    mmproj_filename = catalog.MMPROJ_FILES[m_norm]["filename"]

    model_path = download_hf_file(repo_id, model_filename, models_dir, venv_python=venv_python)
    mmproj_path = download_hf_file(repo_id, mmproj_filename, models_dir, venv_python=venv_python)
    return model_path, mmproj_path


def get_agent_skill_targets() -> dict[str, Path]:
    home = Path.home()
    return {
        "antigravity": home / ".agents" / "skills" / "ttien-ocr-skill",
        "claude": home / ".claude" / "skills" / "ttien-ocr-skill",
        "codex": home / ".codex" / "skills" / "ttien-ocr-skill",
        "opencode": home / ".config" / "opencode" / "skills" / "ttien-ocr-skill",
    }


def _is_link_or_junction(path: Path) -> bool:
    if os.path.islink(path):
        return True
    is_junc = getattr(path, "is_junction", None)
    if callable(is_junc):
        try:
            return bool(is_junc())
        except OSError:
            return False
    return False


def _remove_existing_link_or_skill(dst: Path) -> None:
    if _is_link_or_junction(dst):
        if is_windows():
            if os.path.islink(dst):
                dst.unlink()
            else:
                # rmdir removes an NTFS junction without deleting target files
                os.rmdir(dst)
        else:
            dst.unlink()
        return

    if dst.exists():
        # Only replace automatically if it's clearly a previously copied ttien-ocr-skill
        skill_md = dst / "SKILL.md"
        if skill_md.is_file() and "name: ttien-ocr-skill" in skill_md.read_text(encoding="utf-8", errors="ignore"):
            shutil.rmtree(dst)
        else:
            raise RuntimeError(
                f"Existing non-link directory conflicts at {dst}. Please move or remove it manually."
            )


def link_or_copy_skill(src: Path, dst: Path) -> str:
    """Link src skill directory to dst (junction on Windows, symlink on POSIX, copy fallback)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or _is_link_or_junction(dst):
        try:
            if dst.resolve() == src.resolve():
                return "already-linked"
        except OSError:
            pass
        _remove_existing_link_or_skill(dst)

    if is_windows():
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(dst), str(src)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return "junction"
        shutil.copytree(src, dst)
        return "copied"

    try:
        os.symlink(src, dst, target_is_directory=True)
        return "symlink"
    except OSError:
        shutil.copytree(src, dst)
        return "copied"


def install_skills_for_agents(
    agents_spec: str,
    src: Path | None = None,
) -> dict[str, str]:
    """Install ttien-ocr-skill for selected AI agents."""
    spec = agents_spec.strip().lower()
    if spec in ("none", "skip", ""):
        return {}

    all_targets = get_agent_skill_targets()
    if spec == "all":
        selected = list(all_targets.keys())
    else:
        selected = [a.strip() for a in spec.split(",") if a.strip()]
        unknown = [a for a in selected if a not in all_targets]
        if unknown:
            raise ValueError(
                f"Unknown agent(s): {', '.join(unknown)}. Valid: {', '.join(all_targets.keys())}, all, none"
            )

    skill_src = (src or SCRIPT_DIR.parent).resolve()
    results: dict[str, str] = {}
    for agent in selected:
        dst = all_targets[agent]
        status = link_or_copy_skill(skill_src, dst)
        results[agent] = f"{status} -> {dst}"
    return results


def ensure_docx_js(data_dir: Path, upgrade: bool = False) -> Path | None:
    """Install or upgrade the npm `docx` package inside data_dir/tools/docx-js."""
    docx_dir = data_dir / "tools" / "docx-js"
    node_modules = docx_dir / "node_modules"
    marker = node_modules / "docx" / "package.json"
    if marker.is_file() and not upgrade:
        return node_modules

    npm_bin = (shutil.which("npm.cmd") if is_windows() else None) or shutil.which("npm")
    if not npm_bin:
        print(
            "[ttien-ocr] Warning: npm not found. Node.js/npm is required for structured .docx generation.",
            file=sys.stderr,
        )
        return None

    docx_dir.mkdir(parents=True, exist_ok=True)
    pkg_json = docx_dir / "package.json"
    if not pkg_json.is_file():
        pkg_json.write_text('{"name": "ttien-ocr-docx-runtime", "private": true}\n', encoding="utf-8")

    pkg_spec = "docx@latest" if upgrade else "docx"
    print(f"      Installing/updating npm package `{pkg_spec}` in {docx_dir} ...")
    subprocess.run(
        [npm_bin, "install", "--no-audit", "--no-fund", pkg_spec],
        cwd=str(docx_dir),
        check=True,
    )
    if not marker.is_file():
        raise RuntimeError(f"npm install succeeded but {marker} was not created.")
    return node_modules


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="setup_env.py",
        description="Install ttien-ocr-skill locally, download llama.cpp and Chandra OCR 2 GGUF models.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory for .venv, tools/llama.cpp, models, and logs (default: ~/.ttien-ocr).",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default=None,
        help="GGUF quantization (e.g. Q4_K_M, Q5_K_M, Q8_0, Q3_K_M, F16) or 'auto'.",
    )
    parser.add_argument(
        "--mmproj",
        type=str,
        default="auto",
        help="Multimodal projector precision: auto, f16, bf16, or q8_0 (default: auto).",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=catalog.DEFAULT_HF_REPO,
        help=f"HuggingFace GGUF repo (default: {catalog.DEFAULT_HF_REPO}).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "cuda", "vulkan", "metal", "cpu"],
        default="auto",
        help="llama.cpp backend (default: auto).",
    )
    parser.add_argument(
        "--llama-build",
        type=str,
        default=None,
        help="Optional llama.cpp release tag pin (e.g. b13358).",
    )
    parser.add_argument("--port", type=int, default=catalog.DEFAULT_PORT, help="Local server port (default: 8081).")
    parser.add_argument("--ctx", type=int, default=None, help="Context size override.")
    parser.add_argument("--ngl", type=int, default=None, help="GPU layers (-ngl) override.")
    parser.add_argument(
        "--agents",
        type=str,
        default="all",
        help="Comma-separated agents to link: antigravity,claude,codex,opencode or 'all'/'none' (default: all).",
    )
    parser.add_argument("--reuse-llama-dir", type=Path, default=None, help="Reuse an existing llama.cpp directory.")
    parser.add_argument("--reuse-model-dir", type=Path, default=None, help="Reuse/store GGUF files in an existing directory.")
    parser.add_argument("--list-quants", action="store_true", help="Show hardware summary + quantization table and exit.")
    parser.add_argument("--skip-venv", action="store_true", help="Skip creating .venv and installing chandra-ocr.")
    parser.add_argument("--skip-llama", action="store_true", help="Skip downloading llama.cpp.")
    parser.add_argument("--skip-model", action="store_true", help="Skip downloading GGUF model files.")
    parser.add_argument("--skip-docx", action="store_true", help="Skip installing npm docx package for Word export.")
    parser.add_argument("--skip-skill", action="store_true", help="Skip linking skill into AI agent directories.")
    parser.add_argument("-y", "--non-interactive", action="store_true", help="Do not prompt; pick auto recommendations.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, default_data_dir: Path | None = None) -> int:
    configure_utf8_stdio()
    args = parse_args(argv)

    hw = detect_and_print_hw = catalog.detect_hardware()
    data_dir = (args.data_dir or default_data_dir or (Path.home() / ".ttien-ocr")).expanduser().resolve()
    models_dir = (args.reuse_model_dir.expanduser().resolve() if args.reuse_model_dir else (data_dir / "models"))

    if args.list_quants:
        print_hardware_summary(hw)
        print_quant_table(hw, show_all=True, models_dir=models_dir)
        return 0

    print_hardware_summary(hw)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Resolve quantization & mmproj
    if args.quant is None:
        if args.non_interactive or not sys.stdin.isatty():
            chosen_quant = hw["recommended_quant"]
            chosen_mmproj = hw["recommended_mmproj"]
        else:
            chosen_quant, chosen_mmproj = choose_quant_interactive(hw, models_dir=models_dir)
    elif args.quant.strip().lower() == "auto":
        chosen_quant = hw["recommended_quant"]
        chosen_mmproj = hw["recommended_mmproj"]
    else:
        chosen_quant = catalog.normalize_quant(args.quant)
        chosen_mmproj = catalog.QUANT_CATALOG[chosen_quant]["default_mmproj"]

    if args.mmproj.strip().lower() != "auto":
        chosen_mmproj = catalog.normalize_mmproj(args.mmproj)

    ctx = args.ctx if args.ctx is not None else catalog.QUANT_CATALOG[chosen_quant]["recommended_ctx"]
    ngl = args.ngl if args.ngl is not None else hw["recommended_ngl"]

    print(f"\nSelected config: quant={chosen_quant}, mmproj={chosen_mmproj}, ngl={ngl}, ctx={ctx}")
    print(f"Data directory : {data_dir}")
    print(f"Models dir     : {models_dir}\n")

    existing_cfg = catalog.load_config()

    # Step 1: venv + chandra-ocr
    if args.skip_venv:
        venv_python = Path(existing_cfg.get("TTIEN_OCR_VENV_PYTHON", get_venv_python(data_dir / ".venv")))
        chandra_bin = Path(existing_cfg.get("TTIEN_OCR_CHANDRA_BIN", get_venv_chandra(data_dir / ".venv")))
    else:
        venv_python, chandra_bin = ensure_venv_and_chandra(data_dir)

    # Step 2: llama-server
    if args.skip_llama:
        llama_server = Path(
            existing_cfg.get("TTIEN_OCR_LLAMA_SERVER", str(data_dir / "tools" / "llama.cpp" / ("llama-server.exe" if is_windows() else "llama-server")))
        )
    else:
        llama_server = ensure_llama_server(
            data_dir=data_dir,
            hw=hw,
            backend=args.backend,
            build_tag=args.llama_build,
            reuse_llama_dir=args.reuse_llama_dir.expanduser().resolve() if args.reuse_llama_dir else None,
        )

    # Step 3: GGUF model + mmproj
    if args.skip_model:
        model_path = models_dir / catalog.QUANT_CATALOG[chosen_quant]["filename"]
        mmproj_path = models_dir / catalog.MMPROJ_FILES[chosen_mmproj]["filename"]
    else:
        print(f"[3/4] Checking/downloading {chosen_quant} + mmproj-{chosen_mmproj} from {args.repo} ...")
        model_path, mmproj_path = download_model_files(
            repo_id=args.repo,
            quant=chosen_quant,
            mmproj=chosen_mmproj,
            models_dir=models_dir,
            venv_python=venv_python,
        )

    # Step 3b: Optional npm docx runtime for structured Word export
    docx_node_modules: Path | None = None
    if args.skip_docx:
        prev_nm = existing_cfg.get("TTIEN_OCR_DOCX_NODE_MODULES", "").strip()
        if prev_nm:
            docx_node_modules = Path(prev_nm)
    else:
        try:
            docx_node_modules = ensure_docx_js(data_dir)
        except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
            print(
                f"[ttien-ocr] Warning: could not install npm docx runtime ({exc}). "
                "OCR setup continues; .docx export can retry installation later via `ocr.py docx-run`.",
                file=sys.stderr,
            )

    # Step 4: Save config + link skill
    cfg_values = {
        "TTIEN_OCR_DATA_DIR": str(data_dir),
        "TTIEN_OCR_CHANDRA_BIN": str(chandra_bin),
        "TTIEN_OCR_VENV_PYTHON": str(venv_python),
        "TTIEN_OCR_LLAMA_SERVER": str(llama_server),
        "TTIEN_OCR_MODELS_DIR": str(models_dir),
        "TTIEN_OCR_HF_REPO": args.repo,
        "TTIEN_OCR_QUANT": chosen_quant,
        "TTIEN_OCR_MMPROJ": chosen_mmproj,
        "TTIEN_OCR_MODEL_PATH": str(model_path),
        "TTIEN_OCR_MMPROJ_PATH": str(mmproj_path),
        "TTIEN_OCR_PORT": str(args.port),
        "TTIEN_OCR_CTX": str(ctx),
        "TTIEN_OCR_NGL": str(ngl),
        "TTIEN_OCR_REASONING": "off",
        "VLLM_API_BASE": f"http://127.0.0.1:{args.port}/v1",
        "VLLM_MODEL_NAME": catalog.DEFAULT_MODEL_ALIAS,
        "VLLM_API_KEY": "EMPTY",
    }
    if docx_node_modules is not None:
        cfg_values["TTIEN_OCR_DOCX_NODE_MODULES"] = str(docx_node_modules)
    cfg_path = catalog.save_config(cfg_values)
    print(f"[4/4] Saved config to {cfg_path}")

    if not args.skip_skill:
        linked = install_skills_for_agents(args.agents)
        for agent, detail in linked.items():
            print(f"      Linked skill [{agent}]: {detail}")

    ocr_script = SCRIPT_DIR / "ocr.py"
    print("\nSetup complete! Quick test:")
    print(f'  "{venv_python}" "{ocr_script}" doctor')
    print(f'  "{venv_python}" "{ocr_script}" run <file.pdf|image.png> --stdout')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
import setup_env  # noqa: E402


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


def test_parse_cuda_version_from_smi():
    classic = "| NVIDIA-SMI 560.94   Driver Version: 560.94   CUDA Version: 12.6 |"
    umd = "| NVIDIA-SMI 617.42   KMD Version: 617.42   CUDA UMD Version: 13.4 |"
    assert catalog.parse_cuda_version_from_smi(classic) == (12, 6)
    assert catalog.parse_cuda_version_from_smi(umd) == (13, 4)
    assert catalog.parse_cuda_version_from_smi("no cuda here") is None


def test_discover_batch_files(tmp_path):
    (tmp_path / ".hidden_dir").mkdir()
    (tmp_path / ".hidden_dir" / "secret.pdf").write_bytes(b"pdf")
    (tmp_path / ".dotfile.png").write_bytes(b"png")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / "b_root.JPG").write_bytes(b"jpg")
    (tmp_path / "Chùa A").mkdir()
    (tmp_path / "Chùa A" / "hồ sơ.pdf").write_bytes(b"pdf")
    (tmp_path / "Chùa B").mkdir()
    (tmp_path / "Chùa B" / "01.png").write_bytes(b"png")

    rec = ocr.discover_batch_files(tmp_path, recursive=True)
    assert [p.relative_to(tmp_path).as_posix() for p in rec] == [
        "Chùa A/hồ sơ.pdf",
        "Chùa B/01.png",
        "b_root.JPG",
    ]

    non_rec = ocr.discover_batch_files(tmp_path, recursive=False)
    assert [p.relative_to(tmp_path).as_posix() for p in non_rec] == ["b_root.JPG"]


def test_find_stem_collisions_and_resolve_batch_output_target(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    f1 = in_dir / "chua_a" / "hoso.pdf"
    f2 = in_dir / "chua_b" / "hoso.pdf"
    f3 = in_dir / "chua_a" / "hoso.jpg"
    for f in (f1, f2, f3):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")

    files = [f1, f2, f3]
    collisions = ocr.find_stem_collisions(in_dir, files)
    assert (Path("chua_a"), "hoso") in collisions
    assert (Path("chua_b"), "hoso") not in collisions

    p1, md1, _ = ocr.resolve_batch_output_target(in_dir, f1, out_dir, collisions)
    p2, md2, _ = ocr.resolve_batch_output_target(in_dir, f2, out_dir, collisions)
    p3, md3, _ = ocr.resolve_batch_output_target(in_dir, f3, out_dir, collisions)

    assert len({p1, p2, p3}) == 3
    assert len({md1, md2, md3}) == 3
    assert md1 == out_dir / "chua_a" / "hoso_pdf" / "hoso" / "hoso.md"
    assert md3 == out_dir / "chua_a" / "hoso_jpg" / "hoso" / "hoso.md"
    assert md2 == out_dir / "chua_b" / "hoso" / "hoso.md"


def test_is_file_completed(tmp_path):
    md = tmp_path / "doc.md"
    meta = tmp_path / "doc_metadata.json"
    assert ocr.is_file_completed(md, meta) is False
    md.write_text("# hello", encoding="utf-8")
    assert ocr.is_file_completed(md, meta) is False
    meta.write_text("{}", encoding="utf-8")
    assert ocr.is_file_completed(md, meta) is True


def test_batch_parser_defaults_and_flags():
    parser = ocr.build_parser()
    ns = parser.parse_args(["batch", "./in", "./out"])
    assert ns.command == "batch"
    assert ns.batch_size == 4
    assert ns.max_workers == 1
    assert ns.file_timeout == 1800
    assert ns.file_retries == 1
    assert ns.no_recursive is False
    assert ns.overwrite is False
    assert ns.retry_failed is False
    assert ns.dry_run is False

    ns2 = parser.parse_args([
        "batch", "./in", "./out", "--no-recursive", "--overwrite", "--retry-failed",
        "--limit", "10", "--dry-run", "--no-images", "--no-html", "--no-chunks", "--stop-after",
    ])
    assert ns2.no_recursive is True
    assert ns2.overwrite is True
    assert ns2.retry_failed is True
    assert ns2.limit == 10
    assert ns2.dry_run is True
    assert ns2.no_images is True
    assert ns2.no_html is True
    assert ns2.no_chunks is True
    assert ns2.stop_after is True


def test_cmd_batch_resume_limit_and_retry_failed(tmp_path, monkeypatch):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    f_a = in_dir / "Chùa A" / "hoso.pdf"
    f_b = in_dir / "Chùa B" / "hoso.pdf"
    f_c = in_dir / "Chùa C" / "bad.png"
    for f in (f_a, f_b, f_c):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"data")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name in ("chandra.exe", "llama-server.exe", "m.gguf", "mm.gguf"):
        (fake_bin / name).write_bytes(b"x")

    cfg_path = tmp_path / "config.env"
    catalog.save_config(
        {
            "TTIEN_OCR_DATA_DIR": str(tmp_path),
            "TTIEN_OCR_CHANDRA_BIN": str(fake_bin / "chandra.exe"),
            "TTIEN_OCR_LLAMA_SERVER": str(fake_bin / "llama-server.exe"),
            "TTIEN_OCR_MODELS_DIR": str(fake_bin),
            "TTIEN_OCR_MODEL_PATH": str(fake_bin / "m.gguf"),
            "TTIEN_OCR_MMPROJ_PATH": str(fake_bin / "mm.gguf"),
            "TTIEN_OCR_QUANT": "Q4_K_M",
            "TTIEN_OCR_MMPROJ": "f16",
            "TTIEN_OCR_PORT": "8081",
            "TTIEN_OCR_CTX": "32768",
            "TTIEN_OCR_NGL": "99",
        },
        config_path=cfg_path,
    )
    monkeypatch.setenv("TTIEN_OCR_CONFIG", str(cfg_path))

    monkeypatch.setattr(ocr, "ensure_server_running", lambda **kwargs: {"pid": 999})
    monkeypatch.setattr(ocr, "check_server_health", lambda port, timeout=2.0: True)
    monkeypatch.setattr(ocr, "stop_llama_server", lambda cfg, quiet_stdout=False: True)

    fail_bad_png = True
    called_inputs: list[str] = []

    class FakeRes:
        def __init__(self, returncode, stderr=""):
            self.returncode = returncode
            self.stdout = ""
            self.stderr = stderr

    def fake_run(cmd, **kwargs):
        inp = Path(cmd[1])
        out_parent = Path(cmd[2])
        called_inputs.append(inp.name)
        if fail_bad_png and inp.name == "bad.png":
            return FakeRes(1, "simulated ocr error")
        stem = inp.stem
        target_dir = out_parent / stem
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / f"{stem}.md").write_text("ok", encoding="utf-8")
        (target_dir / f"{stem}_metadata.json").write_text("{}", encoding="utf-8")
        return FakeRes(0)

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)

    # 1) --limit 1 processes only Chùa A/hoso.pdf
    rc1 = ocr.main(["batch", str(in_dir), str(out_dir), "--limit", "1", "--file-retries", "0"])
    assert rc1 == 0
    assert called_inputs == ["hoso.pdf"]
    assert (out_dir / "Chùa A" / "hoso" / "hoso.md").is_file()

    # 2) Second run skips Chùa A/hoso.pdf, runs Chùa B/hoso.pdf (ok) and Chùa C/bad.png (fails)
    called_inputs.clear()
    rc2 = ocr.main(["batch", str(in_dir), str(out_dir), "--file-retries", "0"])
    assert rc2 == 2
    assert called_inputs == ["hoso.pdf", "bad.png"]
    assert (out_dir / "Chùa B" / "hoso" / "hoso.md").is_file()
    failed_txt = out_dir / "_batch_failed.txt"
    assert failed_txt.read_text(encoding="utf-8").strip() == "Chùa C/bad.png"
    manifest_lines = (out_dir / "_batch_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest_lines) == 3

    # 3) --retry-failed retries ONLY Chùa C/bad.png and clears _batch_failed.txt
    called_inputs.clear()
    fail_bad_png = False
    rc3 = ocr.main(["batch", str(in_dir), str(out_dir), "--retry-failed", "--file-retries", "0"])
    assert rc3 == 0
    assert called_inputs == ["bad.png"]
    assert (out_dir / "Chùa C" / "bad" / "bad.md").is_file()
    assert not failed_txt.exists()


def test_find_git_repo_root(tmp_path):
    repo = tmp_path / "repo"
    nested = repo / "skills" / "ttien-ocr-skill" / "scripts"
    nested.mkdir(parents=True)
    (repo / ".git").mkdir()

    assert ocr.find_git_repo_root(nested) == repo.resolve()

    other = tmp_path / "other"
    other.mkdir()
    assert ocr.find_git_repo_root(other, fallback_dir=repo) == repo.resolve()
    assert ocr.find_git_repo_root(other) is None


def test_update_parser_defaults_and_flags():
    parser = ocr.build_parser()
    ns = parser.parse_args(["update"])
    assert ns.command == "update"
    assert ns.no_pull is False
    assert ns.upgrade_deps is False
    assert ns.upgrade_llama is False
    assert ns.all is False
    assert ns.backend == "auto"
    assert ns.agents == "all"

    ns2 = parser.parse_args([
        "update", "--no-pull", "--upgrade-deps", "--upgrade-llama", "--all",
        "--llama-build", "b13361", "--backend", "cuda", "--agents", "claude,codex",
    ])
    assert ns2.no_pull is True
    assert ns2.upgrade_deps is True
    assert ns2.upgrade_llama is True
    assert ns2.all is True
    assert ns2.llama_build == "b13361"
    assert ns2.backend == "cuda"
    assert ns2.agents == "claude,codex"


def test_cmd_update_flow(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    skill_src = repo / "skills" / "ttien-ocr-skill"
    skill_src.mkdir(parents=True)
    (skill_src / "SKILL.md").write_text("---\nname: ttien-ocr-skill\n---\n", encoding="utf-8")
    (repo / ".git").mkdir()

    venv_py = repo / ".venv" / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_bytes(b"py")

    cfg_path = tmp_path / "config.env"
    catalog.save_config(
        {
            "TTIEN_OCR_DATA_DIR": str(repo),
            "TTIEN_OCR_VENV_PYTHON": str(venv_py),
            "TTIEN_OCR_LLAMA_SERVER": str(repo / "tools" / "llama.cpp" / "llama-server.exe"),
        },
        config_path=cfg_path,
    )
    monkeypatch.setenv("TTIEN_OCR_CONFIG", str(cfg_path))
    monkeypatch.setattr(ocr, "find_git_repo_root", lambda start, fallback_dir=None: repo)
    monkeypatch.setattr(ocr.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "git" else None)

    git_calls: list[list[str]] = []

    class FakeProc:
        def __init__(self, rc=0, stdout=""):
            self.returncode = rc
            self.stdout = stdout
            self.stderr = ""

    def fake_run(cmd, **kwargs):
        git_calls.append(list(cmd))
        if "rev-parse" in cmd:
            return FakeProc(0, "abc1234\n")
        return FakeProc(0, "")

    deps_calls: list[Path] = []
    docx_calls: list[tuple[Path, bool]] = []
    llama_calls: list[dict] = []
    stop_calls: list[dict] = []
    link_calls: list[tuple[str, Path | None]] = []

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    monkeypatch.setattr(setup_env, "upgrade_venv_deps", lambda py: deps_calls.append(py))
    monkeypatch.setattr(
        setup_env,
        "ensure_docx_js",
        lambda d, upgrade=False: docx_calls.append((d, upgrade)) or (repo / "tools" / "docx-js" / "node_modules"),
    )
    monkeypatch.setattr(
        setup_env,
        "ensure_llama_server",
        lambda **kwargs: llama_calls.append(kwargs) or (repo / "tools" / "llama.cpp" / "new-server.exe"),
    )
    monkeypatch.setattr(ocr, "stop_llama_server", lambda cfg: stop_calls.append(cfg) or True)
    monkeypatch.setattr(
        setup_env,
        "install_skills_for_agents",
        lambda agents_spec, src=None: link_calls.append((agents_spec, src)) or {"antigravity": "junction"},
    )

    # 1) Default update: git pull + link refresh only
    assert ocr.main(["update"]) == 0
    assert any("pull" in c and "--ff-only" in c for c in git_calls)
    assert deps_calls == []
    assert llama_calls == []
    assert stop_calls == []
    assert link_calls == [("all", skill_src.resolve())]

    # 2) update --no-pull --all: skips git pull, upgrades deps, stops server, forces llama download, saves config
    git_calls.clear()
    link_calls.clear()
    assert ocr.main(["update", "--no-pull", "--all", "--agents", "claude"]) == 0
    assert git_calls == []
    assert deps_calls == [venv_py]
    assert docx_calls == [(repo, True)]
    assert len(stop_calls) == 1
    assert len(llama_calls) == 1
    assert llama_calls[0]["force_download"] is True
    assert link_calls == [("claude", skill_src.resolve())]
    updated_cfg = catalog.load_config(config_path=cfg_path)
    assert updated_cfg["TTIEN_OCR_LLAMA_SERVER"].endswith("new-server.exe")


def test_bundled_docx_skill_files():
    skill_dir = SCRIPTS_DIR.parent
    docx_dir = skill_dir / "docx"
    assert not (docx_dir / "SKILL.md").exists()
    for rel in (
        "DOCX_SKILL.md",
        "LICENSE.txt",
        "scripts/office/validate.py",
        "scripts/office/soffice.py",
        "scripts/merge_runs.py",
        "scripts/comment.py",
        "scripts/accept_changes.py",
    ):
        assert (docx_dir / rel).is_file(), f"Missing bundled docx file: {rel}"


def test_skill_md_has_interactive_docx_prompt():
    skill_md = (SCRIPTS_DIR.parent / "SKILL.md").read_text(encoding="utf-8")
    assert "docx/DOCX_SKILL.md" in skill_md
    assert "docx-run" in skill_md
    assert "docx-check" in skill_md
    assert ".docx" in skill_md
    assert "ask" in skill_md.lower() or "hỏi" in skill_md.lower()


def test_parse_docx_subcommands():
    parser = ocr.build_parser()
    args_run = parser.parse_args(["docx-run", "build.js", "--out", "a.docx"])
    assert args_run.command == "docx-run"
    assert args_run.script_path == "build.js"
    assert args_run.script_args == ["--out", "a.docx"]

    args_chk = parser.parse_args(["docx-check", "out.docx", "--no-repair", "-v"])
    assert args_chk.command == "docx-check"
    assert args_chk.docx_path == "out.docx"
    assert args_chk.no_repair is True
    assert args_chk.verbose is True


def test_cmd_docx_run_sets_node_path(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    nm = data_dir / "tools" / "docx-js" / "node_modules"
    marker = nm / "docx" / "package.json"
    marker.parent.mkdir(parents=True)
    marker.write_text('{"name": "docx", "version": "9.0.0"}', encoding="utf-8")

    js_script = tmp_path / "build.js"
    js_script.write_text("console.log('ok');", encoding="utf-8")

    cfg_path = tmp_path / "config.env"
    catalog.save_config(
        {
            "TTIEN_OCR_DATA_DIR": str(data_dir),
            "TTIEN_OCR_DOCX_NODE_MODULES": str(nm),
        },
        config_path=cfg_path,
    )
    monkeypatch.setenv("TTIEN_OCR_CONFIG", str(cfg_path))
    monkeypatch.setenv("NODE_PATH", "/custom/lib")
    monkeypatch.setattr(ocr.shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None)

    recorded: dict = {}

    class FakeProc:
        returncode = 0

    def fake_run(cmd, env=None, check=False):
        recorded["cmd"] = list(cmd)
        recorded["env"] = dict(env or {})
        return FakeProc()

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    rc = ocr.main(["docx-run", str(js_script), "--out", "res.docx"])
    assert rc == 0
    assert recorded["cmd"] == ["/usr/bin/node", str(js_script.resolve()), "--out", "res.docx"]
    node_path_parts = recorded["env"]["NODE_PATH"].split(ocr.os.pathsep)
    assert node_path_parts[0] == str(nm.resolve())
    assert "/custom/lib" in node_path_parts


def test_cmd_docx_check_invokes_validator(tmp_path, monkeypatch):
    docx_file = tmp_path / "sample.docx"
    docx_file.write_bytes(b"PK\x03\x04")

    venv_py = tmp_path / "venv_python.exe"
    venv_py.write_bytes(b"py")

    cfg_path = tmp_path / "config.env"
    catalog.save_config(
        {
            "TTIEN_OCR_DATA_DIR": str(tmp_path),
            "TTIEN_OCR_VENV_PYTHON": str(venv_py),
        },
        config_path=cfg_path,
    )
    monkeypatch.setenv("TTIEN_OCR_CONFIG", str(cfg_path))

    calls: list[list[str]] = []

    class FakeProc:
        returncode = 0

    def fake_run(cmd, env=None, check=False):
        calls.append(list(cmd))
        return FakeProc()

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)

    validate_py = str((SCRIPTS_DIR.parent / "docx" / "scripts" / "office" / "validate.py").resolve())

    assert ocr.main(["docx-check", str(docx_file)]) == 0
    assert calls[0][:3] == [str(venv_py), validate_py, str(docx_file.resolve())]
    assert "--auto-repair" in calls[0]

    assert ocr.main(["docx-check", str(docx_file), "--no-repair", "-v"]) == 0
    assert "--auto-repair" not in calls[1]
    assert "--verbose" in calls[1]


def test_ensure_docx_js_cached_and_missing_npm(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    nm = data_dir / "tools" / "docx-js" / "node_modules"
    marker = nm / "docx" / "package.json"
    marker.parent.mkdir(parents=True)
    marker.write_text('{"name": "docx"}', encoding="utf-8")

    # Cached marker returns immediately without invoking npm
    monkeypatch.setattr(setup_env.shutil, "which", lambda _name: None)
    assert setup_env.ensure_docx_js(data_dir) == nm

    # Missing npm returns None cleanly instead of raising
    marker.unlink()
    assert setup_env.ensure_docx_js(data_dir) is None

"""Cross-platform CLI wrapper for Chandra OCR 2 using local llama.cpp GGUF models."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import catalog  # noqa: E402
import setup_env  # noqa: E402

SUBCOMMANDS = {
    "run",
    "batch",
    "models",
    "download",
    "switch",
    "server",
    "doctor",
    "update",
    "docx-run",
    "docx-check",
}

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".tiff",
    ".tif",
    ".bmp",
    ".avif",
}


def _state_file(data_dir: Path) -> Path:
    return data_dir / "llama-server.state.json"


def _log_file(data_dir: Path) -> Path:
    return data_dir / "llama-server.log"


def _read_state(data_dir: Path) -> dict[str, Any] | None:
    path = _state_file(data_dir)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_state(data_dir: Path, state: dict[str, Any]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    _state_file(data_dir).write_text(json.dumps(state, indent=2), encoding="utf-8")


def _clear_state(data_dir: Path) -> None:
    path = _state_file(data_dir)
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if setup_env.is_windows():
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in res.stdout and "No tasks are running" not in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _kill_pid(pid: int) -> bool:
    if not _is_pid_running(pid):
        return False
    if setup_env.is_windows():
        res = subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return res.returncode == 0
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            if not _is_pid_running(pid):
                return True
            time.sleep(0.25)
        os.kill(pid, signal.SIGKILL)
        return True
    except OSError:
        return False


def check_server_health(port: int, timeout: float = 2.0) -> bool:
    base = f"http://127.0.0.1:{port}"
    for path in ("/health", "/v1/models"):
        try:
            req = urllib.request.Request(f"{base}{path}")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


def _tail_log(log_path: Path, lines: int = 30) -> str:
    if not log_path.is_file():
        return "(no log file)"
    try:
        all_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(all_lines[-lines:])
    except Exception as exc:
        return f"(unable to read log: {exc})"


def _require_configured(cfg: dict[str, str]) -> None:
    missing: list[str] = []
    for key in ("TTIEN_OCR_CHANDRA_BIN", "TTIEN_OCR_LLAMA_SERVER", "TTIEN_OCR_MODEL_PATH", "TTIEN_OCR_MMPROJ_PATH"):
        val = cfg.get(key, "").strip()
        if not val or not Path(val).exists():
            missing.append(f"{key}={val or '<unset>'}")
    if missing:
        setup_script = SCRIPT_DIR / "setup_env.py"
        raise RuntimeError(
            "ttien-ocr-skill is not fully configured or files are missing:\n"
            + "\n".join(f"  - {m}" for m in missing)
            + f"\nRun setup first:\n  python \"{setup_script}\""
        )


def start_llama_server(
    cfg: dict[str, str],
    model_path: Path,
    mmproj_path: Path,
    quant: str,
    mmproj: str,
    ctx: int,
    ngl: int,
    reasoning: str,
    port: int,
    quiet_stdout: bool = False,
) -> dict[str, Any]:
    """Start llama-server in the background and wait until /health is ready."""
    log_stream = sys.stderr if quiet_stdout else sys.stdout
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))
    data_dir.mkdir(parents=True, exist_ok=True)
    llama_server = Path(cfg["TTIEN_OCR_LLAMA_SERVER"])
    log_path = _log_file(data_dir)

    cmd = [
        str(llama_server),
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "-c", str(ctx),
        "-ngl", str(ngl),
        "--jinja",
        "--reasoning", reasoning,
        "--image-min-tokens", "1024",
        "--alias", catalog.DEFAULT_MODEL_ALIAS,
        "--port", str(port),
        "--host", "127.0.0.1",
    ]

    print(
        f"[ttien-ocr] Starting llama-server ({quant}, mmproj={mmproj}, ngl={ngl}, ctx={ctx}) on 127.0.0.1:{port} ...",
        file=log_stream,
        flush=True,
    )

    popen_kwargs: dict[str, Any] = {
        "cwd": str(llama_server.parent),
        "stdin": subprocess.DEVNULL,
    }
    if setup_env.is_windows():
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_NO_WINDOW = 0x08000000
        popen_kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    else:
        popen_kwargs["start_new_session"] = True

    with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, **popen_kwargs)

    deadline = time.monotonic() + 240.0
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = _tail_log(log_path, 30)
            raise RuntimeError(
                f"llama-server exited unexpectedly with code {rc}.\n"
                f"Log ({log_path}):\n{tail}"
            )
        if check_server_health(port, timeout=2.0):
            state = {
                "pid": proc.pid,
                "port": port,
                "quant": quant,
                "mmproj": mmproj,
                "model_path": str(model_path),
                "mmproj_path": str(mmproj_path),
                "ctx": ctx,
                "ngl": ngl,
                "reasoning": reasoning,
                "started_at": time.time(),
            }
            _write_state(data_dir, state)
            print(f"[ttien-ocr] llama-server READY (PID {proc.pid})", file=log_stream, flush=True)
            return state
        time.sleep(1.5)

    _kill_pid(proc.pid)
    tail = _tail_log(log_path, 30)
    raise RuntimeError(
        f"llama-server did not become ready on port {port} within 240s.\nLog ({log_path}):\n{tail}"
    )


def stop_llama_server(cfg: dict[str, str], quiet_stdout: bool = False) -> bool:
    """Stop tracked llama-server process if running."""
    log_stream = sys.stderr if quiet_stdout else sys.stdout
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))
    state = _read_state(data_dir)
    if not state or not state.get("pid"):
        _clear_state(data_dir)
        return False

    pid = int(state["pid"])
    stopped = _kill_pid(pid)
    _clear_state(data_dir)
    if stopped:
        print(f"[ttien-ocr] Stopped llama-server (PID {pid})", file=log_stream, flush=True)
    return stopped


def ensure_server_running(
    cfg: dict[str, str],
    model_path: Path,
    mmproj_path: Path,
    quant: str,
    mmproj: str,
    ctx: int,
    ngl: int,
    reasoning: str,
    port: int,
    quiet_stdout: bool = False,
) -> dict[str, Any]:
    """Reuse healthy matching server, or restart if quant/settings changed."""
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))
    state = _read_state(data_dir)
    is_healthy = check_server_health(port, timeout=1.5)

    if is_healthy and state and _is_pid_running(int(state.get("pid", 0))):
        same_model = (
            Path(state.get("model_path", "")).resolve() == model_path.resolve()
            and Path(state.get("mmproj_path", "")).resolve() == mmproj_path.resolve()
            and int(state.get("ctx", ctx)) == ctx
            and str(state.get("reasoning", reasoning)) == reasoning
        )
        if same_model:
            return state
        stop_llama_server(cfg, quiet_stdout=quiet_stdout)
        time.sleep(0.5)
    elif is_healthy and not state:
        # External server already listening on port
        return {"pid": None, "port": port, "quant": quant, "external": True}

    return start_llama_server(
        cfg=cfg,
        model_path=model_path,
        mmproj_path=mmproj_path,
        quant=quant,
        mmproj=mmproj,
        ctx=ctx,
        ngl=ngl,
        reasoning=reasoning,
        port=port,
        quiet_stdout=quiet_stdout,
    )


def build_chandra_command(
    chandra_bin: str | Path,
    input_path: str | Path,
    output_path: str | Path | None,
    port: int,
    model_alias: str = catalog.DEFAULT_MODEL_ALIAS,
    api_key: str = "EMPTY",
    stdout_mode: bool = False,
    page_range: str | None = None,
    recursive: bool = False,
    no_images: bool = False,
    include_headers_footers: bool = False,
    no_html: bool = False,
    no_chunks: bool = False,
    paginate_output: bool = False,
    batch_size: int | None = None,
    max_workers: int | None = None,
    max_output_tokens: int | None = None,
) -> list[str]:
    """Construct the chandra CLI invocation list."""
    cmd = [str(chandra_bin), str(input_path)]
    if output_path is not None and not stdout_mode:
        cmd.append(str(output_path))

    cmd.extend([
        "--method", "vllm",
        "--vllm-api-base", f"http://127.0.0.1:{port}/v1",
        "--vllm-model-name", model_alias,
        "--vllm-api-key", api_key,
    ])

    if stdout_mode:
        cmd.append("--stdout")
    if page_range:
        cmd.extend(["--page-range", page_range])
    if recursive:
        cmd.append("--recursive")
    if no_images:
        cmd.append("--no-images")
    if include_headers_footers:
        cmd.append("--include-headers-footers")
    if no_html:
        cmd.append("--no-html")
    if no_chunks:
        cmd.append("--no-chunks")
    if paginate_output:
        cmd.append("--paginate-output")
    if batch_size is not None:
        cmd.extend(["--batch-size", str(batch_size)])
    if max_workers is not None:
        cmd.extend(["--max-workers", str(max_workers)])
    if max_output_tokens is not None:
        cmd.extend(["--max-output-tokens", str(max_output_tokens)])

    return cmd


def _resolve_model_selection(
    cfg: dict[str, str],
    quant_override: str | None,
    mmproj_override: str | None,
) -> tuple[str, str, Path, Path]:
    models_dir = Path(cfg["TTIEN_OCR_MODELS_DIR"])
    repo_id = cfg.get("TTIEN_OCR_HF_REPO", catalog.DEFAULT_HF_REPO)
    venv_python = Path(cfg["TTIEN_OCR_VENV_PYTHON"]) if cfg.get("TTIEN_OCR_VENV_PYTHON") else None

    if quant_override is None and mmproj_override is None:
        return (
            cfg.get("TTIEN_OCR_QUANT", "Q4_K_M"),
            cfg.get("TTIEN_OCR_MMPROJ", "f16"),
            Path(cfg["TTIEN_OCR_MODEL_PATH"]),
            Path(cfg["TTIEN_OCR_MMPROJ_PATH"]),
        )

    quant = catalog.normalize_quant(quant_override or cfg.get("TTIEN_OCR_QUANT", "Q4_K_M"))
    if mmproj_override and mmproj_override.lower() != "auto":
        mmproj = catalog.normalize_mmproj(mmproj_override)
    elif quant_override:
        mmproj = catalog.QUANT_CATALOG[quant]["default_mmproj"]
    else:
        mmproj = catalog.normalize_mmproj(cfg.get("TTIEN_OCR_MMPROJ", "f16"))

    model_path, mmproj_path = setup_env.download_model_files(
        repo_id=repo_id,
        quant=quant,
        mmproj=mmproj,
        models_dir=models_dir,
        venv_python=venv_python,
    )
    return quant, mmproj, model_path, mmproj_path


def cmd_run(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    _require_configured(cfg)

    if not args.stdout and args.output_path is None:
        raise ValueError("Provide an OUTPUT_PATH or pass --stdout.")

    input_path = Path(args.input_path).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    quant, mmproj, model_path, mmproj_path = _resolve_model_selection(
        cfg,
        quant_override=args.quant,
        mmproj_override=args.mmproj,
    )

    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    ctx = args.ctx if args.ctx is not None else int(cfg.get("TTIEN_OCR_CTX", str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])))
    ngl = int(cfg.get("TTIEN_OCR_NGL", "99"))
    reasoning = args.reasoning or cfg.get("TTIEN_OCR_REASONING", "off")

    ensure_server_running(
        cfg=cfg,
        model_path=model_path,
        mmproj_path=mmproj_path,
        quant=quant,
        mmproj=mmproj,
        ctx=ctx,
        ngl=ngl,
        reasoning=reasoning,
        port=port,
        quiet_stdout=args.stdout,
    )

    chandra_cmd = build_chandra_command(
        chandra_bin=cfg["TTIEN_OCR_CHANDRA_BIN"],
        input_path=input_path,
        output_path=args.output_path,
        port=port,
        model_alias=cfg.get("VLLM_MODEL_NAME", catalog.DEFAULT_MODEL_ALIAS),
        api_key=cfg.get("VLLM_API_KEY", "EMPTY"),
        stdout_mode=args.stdout,
        page_range=args.page_range,
        recursive=args.recursive,
        no_images=args.no_images,
        include_headers_footers=args.include_headers_footers,
        no_html=args.no_html,
        no_chunks=args.no_chunks,
        paginate_output=args.paginate_output,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        max_output_tokens=args.max_output_tokens,
    )

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["VLLM_API_BASE"] = f"http://127.0.0.1:{port}/v1"
    env["VLLM_MODEL_NAME"] = cfg.get("VLLM_MODEL_NAME", catalog.DEFAULT_MODEL_ALIAS)
    env["VLLM_API_KEY"] = cfg.get("VLLM_API_KEY", "EMPTY")

    try:
        res = subprocess.run(chandra_cmd, env=env, check=False)
        return res.returncode
    finally:
        if args.stop_after:
            stop_llama_server(cfg, quiet_stdout=args.stdout)


def discover_batch_files(input_dir: Path, recursive: bool = True) -> list[Path]:
    """Discover supported PDF/image files in deterministic sorted order, skipping dotfiles."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    discovered: list[Path] = []
    if recursive:
        for root, dirs, filenames in os.walk(input_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            root_path = Path(root)
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                if os.path.splitext(fname)[1].lower() in SUPPORTED_EXTENSIONS:
                    candidate = root_path / fname
                    if candidate.is_file():
                        discovered.append(candidate)
    else:
        for entry in sorted(input_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith(".") or not entry.is_file():
                continue
            if entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                discovered.append(entry)
    discovered.sort(key=lambda p: p.relative_to(input_dir).as_posix())
    return discovered


def find_stem_collisions(input_dir: Path, files: list[Path]) -> set[tuple[Path, str]]:
    """Return (rel_parent, lower_stem) pairs that appear more than once in the same folder."""
    counts: dict[tuple[Path, str], int] = {}
    for file_path in files:
        rel = file_path.relative_to(input_dir)
        key = (rel.parent, file_path.stem.lower())
        counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count > 1}


def resolve_batch_output_target(
    input_dir: Path,
    file_path: Path,
    output_dir: Path,
    collision_stems: set[tuple[Path, str]],
) -> tuple[Path, Path, Path]:
    """Compute (chandra_out_parent, expected_md, expected_meta) preserving subfolder tree."""
    rel = file_path.relative_to(input_dir)
    base_parent = output_dir / rel.parent
    key = (rel.parent, file_path.stem.lower())
    if key in collision_stems:
        ext_tag = file_path.suffix.lstrip(".").lower() or "file"
        chandra_out_parent = base_parent / f"{file_path.stem}_{ext_tag}"
    else:
        chandra_out_parent = base_parent

    safe_stem = os.path.basename(file_path.stem) or "document"
    expected_md = chandra_out_parent / safe_stem / f"{safe_stem}.md"
    expected_meta = chandra_out_parent / safe_stem / f"{safe_stem}_metadata.json"
    return chandra_out_parent, expected_md, expected_meta


def is_file_completed(expected_md: Path, expected_meta: Path) -> bool:
    """Return True if both Markdown and metadata outputs exist for a file."""
    return expected_md.is_file() and expected_meta.is_file()


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs}s"
    mins, rem_secs = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem_secs:02d}s"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}h {rem_mins:02d}m"


def _read_failed_list(failed_file: Path) -> list[str]:
    if not failed_file.is_file():
        return []
    items: list[str] = []
    seen: set[str] = set()
    for raw in failed_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line and line not in seen:
            seen.add(line)
            items.append(line)
    return items


def _write_failed_list(failed_file: Path, rel_paths: list[str] | set[str]) -> None:
    cleaned = sorted({p.strip() for p in rel_paths if p and p.strip()})
    if cleaned:
        failed_file.parent.mkdir(parents=True, exist_ok=True)
        failed_file.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
    elif failed_file.exists():
        try:
            failed_file.unlink()
        except OSError:
            pass


def _append_manifest(manifest_file: Path, record: dict[str, Any]) -> None:
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _is_under_dir(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def cmd_batch(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    _require_configured(cfg)

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_file = output_dir / "_batch_manifest.jsonl"
    failed_file = output_dir / "_batch_failed.txt"
    recursive = not args.no_recursive

    all_discovered = [
        p for p in discover_batch_files(input_dir, recursive=recursive)
        if not _is_under_dir(p, output_dir)
    ]
    collision_stems = find_stem_collisions(input_dir, all_discovered)

    if args.retry_failed:
        raw_failed = _read_failed_list(failed_file)
        if not raw_failed:
            print(f"[ttien-ocr] No failed entries found in {failed_file}.")
            return 0
        target_files: list[Path] = []
        for rel_str in raw_failed:
            candidate = (input_dir / rel_str).resolve()
            if candidate.is_file():
                target_files.append(candidate)
            else:
                print(f"[ttien-ocr] Warning: failed path no longer exists, skipping: {rel_str}", file=sys.stderr)
        if not target_files:
            print("[ttien-ocr] None of the failed paths exist on disk anymore.")
            return 0
    else:
        target_files = all_discovered

    quant, mmproj, model_path, mmproj_path = _resolve_model_selection(
        cfg,
        quant_override=args.quant,
        mmproj_override=args.mmproj,
    )
    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    ctx = args.ctx if args.ctx is not None else int(cfg.get("TTIEN_OCR_CTX", str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])))
    ngl = int(cfg.get("TTIEN_OCR_NGL", "99"))
    reasoning = args.reasoning or cfg.get("TTIEN_OCR_REASONING", "off")

    pre_completed = 0
    if not args.overwrite:
        for fp in target_files:
            _, exp_md, exp_meta = resolve_batch_output_target(input_dir, fp, output_dir, collision_stems)
            if is_file_completed(exp_md, exp_meta):
                pre_completed += 1

    total = len(target_files)
    pending = total - pre_completed
    effective_pending = min(pending, args.limit) if args.limit is not None else pending

    print("== ttien-ocr Batch Plan ==")
    print(f"  Input dir   : {input_dir}")
    print(f"  Output dir  : {output_dir}")
    print(f"  Model       : {quant} (mmproj={mmproj}, ctx={ctx}, ngl={ngl})")
    print(f"  Workers/Bat : max_workers={args.max_workers}, batch_size={args.batch_size}")
    print(f"  Files       : total={total}, already_done={pre_completed}, pending={pending}" + (f" (limit={args.limit})" if args.limit is not None else ""))

    if total == 0 or pending == 0:
        print("[ttien-ocr] Nothing to process.")
        return 0

    if args.dry_run:
        print("[ttien-ocr] Dry run requested; no OCR executed.")
        return 0

    ensure_server_running(
        cfg=cfg,
        model_path=model_path,
        mmproj_path=mmproj_path,
        quant=quant,
        mmproj=mmproj,
        ctx=ctx,
        ngl=ngl,
        reasoning=reasoning,
        port=port,
    )

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["VLLM_API_BASE"] = f"http://127.0.0.1:{port}/v1"
    env["VLLM_MODEL_NAME"] = cfg.get("VLLM_MODEL_NAME", catalog.DEFAULT_MODEL_ALIAS)
    env["VLLM_API_KEY"] = cfg.get("VLLM_API_KEY", "EMPTY")

    failed_set = set(_read_failed_list(failed_file))
    succeeded = 0
    skipped = 0
    failed = 0
    attempted = 0
    run_durations: list[float] = []
    batch_start = time.monotonic()
    interrupted = False

    try:
        for fp in target_files:
            rel_posix = fp.relative_to(input_dir).as_posix()
            chandra_out_parent, expected_md, expected_meta = resolve_batch_output_target(
                input_dir, fp, output_dir, collision_stems
            )

            if not args.overwrite and is_file_completed(expected_md, expected_meta):
                skipped += 1
                if rel_posix in failed_set:
                    failed_set.discard(rel_posix)
                    _write_failed_list(failed_file, failed_set)
                continue

            if args.limit is not None and attempted >= args.limit:
                print(f"[ttien-ocr] Reached --limit={args.limit}, stopping batch cleanly.")
                break

            attempted += 1
            chandra_out_parent.mkdir(parents=True, exist_ok=True)
            chandra_cmd = build_chandra_command(
                chandra_bin=cfg["TTIEN_OCR_CHANDRA_BIN"],
                input_path=fp,
                output_path=chandra_out_parent,
                port=port,
                model_alias=cfg.get("VLLM_MODEL_NAME", catalog.DEFAULT_MODEL_ALIAS),
                api_key=cfg.get("VLLM_API_KEY", "EMPTY"),
                stdout_mode=False,
                no_images=args.no_images,
                include_headers_footers=args.include_headers_footers,
                no_html=args.no_html,
                no_chunks=args.no_chunks,
                paginate_output=args.paginate_output,
                batch_size=args.batch_size,
                max_workers=args.max_workers,
                max_output_tokens=args.max_output_tokens,
            )

            file_t0 = time.monotonic()
            max_attempts = 1 + max(0, int(args.file_retries))
            timeout_sec = args.file_timeout if args.file_timeout and args.file_timeout > 0 else None
            ok = False
            err_msg = ""

            for attempt in range(max_attempts):
                if not check_server_health(port, timeout=2.0):
                    print("[ttien-ocr] llama-server unhealthy, restarting...", file=sys.stderr)
                    stop_llama_server(cfg)
                    start_llama_server(
                        cfg=cfg,
                        model_path=model_path,
                        mmproj_path=mmproj_path,
                        quant=quant,
                        mmproj=mmproj,
                        ctx=ctx,
                        ngl=ngl,
                        reasoning=reasoning,
                        port=port,
                    )

                timed_out = False
                try:
                    res = subprocess.run(
                        chandra_cmd,
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout_sec,
                        check=False,
                    )
                    if res.returncode == 0 and is_file_completed(expected_md, expected_meta):
                        ok = True
                        break
                    stderr_tail = (res.stderr or res.stdout or "").strip().splitlines()[-3:]
                    err_msg = f"exit={res.returncode}" + (": " + " | ".join(stderr_tail) if stderr_tail else "")
                except subprocess.TimeoutExpired:
                    timed_out = True
                    err_msg = f"timeout after {timeout_sec}s"

                if attempt + 1 < max_attempts:
                    if timed_out or not check_server_health(port, timeout=2.0):
                        stop_llama_server(cfg)
                        start_llama_server(
                            cfg=cfg,
                            model_path=model_path,
                            mmproj_path=mmproj_path,
                            quant=quant,
                            mmproj=mmproj,
                            ctx=ctx,
                            ngl=ngl,
                            reasoning=reasoning,
                            port=port,
                        )

            elapsed_file = time.monotonic() - file_t0
            run_durations.append(elapsed_file)

            if ok:
                succeeded += 1
                if rel_posix in failed_set:
                    failed_set.discard(rel_posix)
                    _write_failed_list(failed_file, failed_set)
                status_tag = "ok"
            else:
                failed += 1
                failed_set.add(rel_posix)
                _write_failed_list(failed_file, failed_set)
                status_tag = "failed"
                print(f"[ttien-ocr] FAILED {rel_posix}: {err_msg}", file=sys.stderr)

            _append_manifest(
                manifest_file,
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "rel_path": rel_posix,
                    "status": status_tag,
                    "duration_s": round(elapsed_file, 2),
                    "output_md": str(expected_md) if ok else None,
                    "error": err_msg if not ok else None,
                },
            )

            done_total = skipped + attempted
            remaining_work = max(0, effective_pending - attempted)
            avg_s = sum(run_durations) / len(run_durations)
            eta_str = _format_duration(avg_s * remaining_work)
            print(
                f"[{done_total}/{total} | ok={succeeded} skip={skipped} fail={failed} "
                f"| {elapsed_file:.1f}s | ETA {eta_str}] {rel_posix}",
                flush=True,
            )
    except KeyboardInterrupt:
        interrupted = True
        print("\n[ttien-ocr] Batch interrupted by user (Ctrl+C). Progress saved; re-run the same command to resume.", file=sys.stderr)
    finally:
        _write_failed_list(failed_file, failed_set)
        if args.stop_after:
            stop_llama_server(cfg)

    total_elapsed = _format_duration(time.monotonic() - batch_start)
    print("\n== Batch Summary ==")
    print(f"  Elapsed  : {total_elapsed}")
    print(f"  Result   : ok={succeeded}, skipped={skipped}, failed={failed}, total={total}")
    print(f"  Manifest : {manifest_file}")
    if failed_set:
        print(f"  Failed   : {failed_file} ({len(failed_set)} file(s) — retry with `--retry-failed`)")

    if interrupted:
        return 130
    return 0 if failed == 0 else 2


def cmd_models(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    hw = catalog.detect_hardware()
    setup_env.print_hardware_summary(hw)
    active_quant = cfg.get("TTIEN_OCR_QUANT")
    models_dir = Path(cfg["TTIEN_OCR_MODELS_DIR"]) if cfg.get("TTIEN_OCR_MODELS_DIR") else None
    setup_env.print_quant_table(
        hw,
        show_all=args.all,
        active_quant=active_quant,
        models_dir=models_dir,
    )
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    quant = catalog.normalize_quant(args.quant)
    mmproj_raw = args.mmproj or "auto"
    mmproj = (
        catalog.QUANT_CATALOG[quant]["default_mmproj"]
        if mmproj_raw.lower() == "auto"
        else catalog.normalize_mmproj(mmproj_raw)
    )
    repo_id = args.repo or cfg.get("TTIEN_OCR_HF_REPO", catalog.DEFAULT_HF_REPO)
    models_dir = Path(cfg.get("TTIEN_OCR_MODELS_DIR") or (Path.home() / ".ttien-ocr" / "models"))
    venv_python = Path(cfg["TTIEN_OCR_VENV_PYTHON"]) if cfg.get("TTIEN_OCR_VENV_PYTHON") else None

    print(f"Downloading {quant} (mmproj={mmproj}) from {repo_id} -> {models_dir}")
    model_path, mmproj_path = setup_env.download_model_files(
        repo_id=repo_id,
        quant=quant,
        mmproj=mmproj,
        models_dir=models_dir,
        venv_python=venv_python,
    )
    print(f"Done:\n  Model : {model_path}\n  MMProj: {mmproj_path}")

    if args.activate and cfg:
        cfg["TTIEN_OCR_HF_REPO"] = repo_id
        cfg["TTIEN_OCR_QUANT"] = quant
        cfg["TTIEN_OCR_MMPROJ"] = mmproj
        cfg["TTIEN_OCR_MODEL_PATH"] = str(model_path)
        cfg["TTIEN_OCR_MMPROJ_PATH"] = str(mmproj_path)
        cfg["TTIEN_OCR_CTX"] = str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])
        saved = catalog.save_config(cfg)
        print(f"Activated {quant} in {saved}")

    return 0


def cmd_switch(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    _require_configured(cfg)

    quant = catalog.normalize_quant(args.quant)
    mmproj_raw = args.mmproj or "auto"
    mmproj = (
        catalog.QUANT_CATALOG[quant]["default_mmproj"]
        if mmproj_raw.lower() == "auto"
        else catalog.normalize_mmproj(mmproj_raw)
    )

    repo_id = cfg.get("TTIEN_OCR_HF_REPO", catalog.DEFAULT_HF_REPO)
    models_dir = Path(cfg["TTIEN_OCR_MODELS_DIR"])
    venv_python = Path(cfg["TTIEN_OCR_VENV_PYTHON"]) if cfg.get("TTIEN_OCR_VENV_PYTHON") else None

    model_path, mmproj_path = setup_env.download_model_files(
        repo_id=repo_id,
        quant=quant,
        mmproj=mmproj,
        models_dir=models_dir,
        venv_python=venv_python,
    )

    cfg["TTIEN_OCR_QUANT"] = quant
    cfg["TTIEN_OCR_MMPROJ"] = mmproj
    cfg["TTIEN_OCR_MODEL_PATH"] = str(model_path)
    cfg["TTIEN_OCR_MMPROJ_PATH"] = str(mmproj_path)
    cfg["TTIEN_OCR_CTX"] = str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])
    saved = catalog.save_config(cfg)
    print(f"Switched active model to {quant} (mmproj={mmproj}) in {saved}")

    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))
    state = _read_state(data_dir)
    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    was_running = bool(state and _is_pid_running(int(state.get("pid", 0))))

    if was_running or args.restart:
        stop_llama_server(cfg)
        start_llama_server(
            cfg=cfg,
            model_path=model_path,
            mmproj_path=mmproj_path,
            quant=quant,
            mmproj=mmproj,
            ctx=int(cfg["TTIEN_OCR_CTX"]),
            ngl=int(cfg.get("TTIEN_OCR_NGL", "99")),
            reasoning=cfg.get("TTIEN_OCR_REASONING", "off"),
            port=port,
        )

    return 0


def cmd_server(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    action = args.server_action
    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr"))

    if action == "stop":
        stopped = stop_llama_server(cfg)
        if not stopped:
            print("[ttien-ocr] llama-server is not running.")
        return 0

    if action == "status":
        state = _read_state(data_dir)
        healthy = check_server_health(port, timeout=1.5)
        if state and _is_pid_running(int(state.get("pid", 0))):
            health_txt = "READY" if healthy else "STARTING/UNHEALTHY"
            print(
                f"[ttien-ocr] llama-server RUNNING ({health_txt}): "
                f"PID={state['pid']}, quant={state.get('quant')}, "
                f"mmproj={state.get('mmproj')}, endpoint=http://127.0.0.1:{port}/v1"
            )
        elif healthy:
            print(f"[ttien-ocr] External OpenAI/llama server responding on http://127.0.0.1:{port}/v1")
        else:
            print(f"[ttien-ocr] llama-server is STOPPED (configured port {port}).")
        return 0

    if action == "start":
        _require_configured(cfg)
        quant, mmproj, model_path, mmproj_path = _resolve_model_selection(
            cfg,
            quant_override=args.quant,
            mmproj_override=None,
        )
        ctx = args.ctx if args.ctx is not None else int(cfg.get("TTIEN_OCR_CTX", str(catalog.QUANT_CATALOG[quant]["recommended_ctx"])))
        ngl = int(cfg.get("TTIEN_OCR_NGL", "99"))
        reasoning = args.reasoning or cfg.get("TTIEN_OCR_REASONING", "off")
        ensure_server_running(
            cfg=cfg,
            model_path=model_path,
            mmproj_path=mmproj_path,
            quant=quant,
            mmproj=mmproj,
            ctx=ctx,
            ngl=ngl,
            reasoning=reasoning,
            port=port,
        )
        return 0

    raise ValueError(f"Unknown server action: {action}")


def _get_docx_skill_dir() -> Path:
    return (SCRIPT_DIR.parent / "docx").resolve()


def _resolve_venv_python(cfg: dict[str, str], data_dir: Path) -> Path:
    cfg_py = cfg.get("TTIEN_OCR_VENV_PYTHON", "").strip()
    if cfg_py and Path(cfg_py).is_file():
        return Path(cfg_py)
    default_py = setup_env.get_venv_python(data_dir / ".venv")
    if default_py.is_file():
        return default_py
    return Path(sys.executable)


def _resolve_docx_node_modules(cfg: dict[str, str], data_dir: Path) -> Path:
    cfg_nm = cfg.get("TTIEN_OCR_DOCX_NODE_MODULES", "").strip()
    if cfg_nm:
        return Path(cfg_nm).expanduser().resolve()
    return (data_dir / "tools" / "docx-js" / "node_modules").resolve()


def cmd_docx_run(args: argparse.Namespace) -> int:
    script_path = Path(args.script_path).expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"DOCX build script not found: {script_path}")

    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError(
            "Node.js is required to generate .docx files (`node` not found in PATH). "
            "Install Node.js LTS from https://nodejs.org/ and retry."
        )

    cfg_path = catalog.get_config_path()
    cfg = catalog.load_config(cfg_path)
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr")).expanduser().resolve()
    node_modules = _resolve_docx_node_modules(cfg, data_dir)
    marker = node_modules / "docx" / "package.json"

    if not marker.is_file():
        installed_nm = setup_env.ensure_docx_js(data_dir)
        if installed_nm is None:
            raise RuntimeError(
                "Could not locate or install npm package `docx` (npm not found). "
                "Install Node.js/npm from https://nodejs.org/ and retry."
            )
        node_modules = installed_nm.resolve()

    if cfg_path.is_file() and cfg.get("TTIEN_OCR_DOCX_NODE_MODULES") != str(node_modules):
        cfg["TTIEN_OCR_DOCX_NODE_MODULES"] = str(node_modules)
        catalog.save_config(cfg, cfg_path)

    env = os.environ.copy()
    existing_node_path = env.get("NODE_PATH", "").strip()
    env["NODE_PATH"] = (
        f"{node_modules}{os.pathsep}{existing_node_path}"
        if existing_node_path
        else str(node_modules)
    )
    res = subprocess.run([node_bin, str(script_path), *args.script_args], env=env, check=False)
    return res.returncode


def cmd_docx_check(args: argparse.Namespace) -> int:
    docx_path = Path(args.docx_path).expanduser().resolve()
    if not docx_path.exists():
        raise FileNotFoundError(f"DOCX path not found: {docx_path}")

    validate_py = _get_docx_skill_dir() / "scripts" / "office" / "validate.py"
    if not validate_py.is_file():
        raise FileNotFoundError(f"Bundled OOXML validator not found: {validate_py}")

    cfg = catalog.load_config()
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr")).expanduser().resolve()
    venv_python = _resolve_venv_python(cfg, data_dir)

    cmd = [str(venv_python), str(validate_py), str(docx_path)]
    if not args.no_repair:
        cmd.append("--auto-repair")
    if args.original:
        cmd.extend(["--original", str(Path(args.original).expanduser().resolve())])
    if args.author is not None:
        cmd.extend(["--author", args.author])
    if args.verbose:
        cmd.append("--verbose")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    res = subprocess.run(cmd, env=env, check=False)
    return res.returncode


def _print_docx_doctor_checks(cfg: dict[str, str]) -> None:
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr")).expanduser().resolve()
    docx_dir = _get_docx_skill_dir()
    docx_skill_md = docx_dir / "DOCX_SKILL.md"
    validate_py = docx_dir / "scripts" / "office" / "validate.py"
    skill_ok = docx_skill_md.is_file() and validate_py.is_file()

    node_bin = shutil.which("node")
    node_modules = _resolve_docx_node_modules(cfg, data_dir)
    docx_npm_ok = (node_modules / "docx" / "package.json").is_file()

    venv_python = _resolve_venv_python(cfg, data_dir)
    validator_deps_ok = False
    if venv_python.is_file():
        probe = subprocess.run(
            [str(venv_python), "-c", "import defusedxml, lxml"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        validator_deps_ok = probe.returncode == 0

    soffice_bin = shutil.which("soffice")
    pdftoppm_bin = shutil.which("pdftoppm")

    print("\n== DOCX Integration Check ==")
    print(f"  [{'OK' if skill_ok else 'MISSING':<13}] {'DOCX skill':<15}: {docx_skill_md}")
    print(f"  [{'OK' if node_bin else 'MISSING':<13}] {'Node.js':<15}: {node_bin or '<not in PATH>'}")
    print(
        f"  [{'OK' if docx_npm_ok else 'NOT INSTALLED':<13}] {'docx npm':<15}: "
        f"{node_modules / 'docx' if docx_npm_ok else str(node_modules / 'docx') + ' (auto-installs on docx-run)'}"
    )
    print(
        f"  [{'OK' if validator_deps_ok else 'MISSING':<13}] {'Validator deps':<15}: "
        f"{'defusedxml + lxml ready' if validator_deps_ok else 'run `ocr.py update --no-pull --upgrade-deps`'}"
    )
    print(f"  [{'OK' if soffice_bin else 'OPTIONAL':<13}] {'LibreOffice':<15}: {soffice_bin or 'not installed (optional PDF/image render)'}")
    print(f"  [{'OK' if pdftoppm_bin else 'OPTIONAL':<13}] {'pdftoppm':<15}: {pdftoppm_bin or 'not installed (optional PDF page render)'}")


def cmd_doctor(_args: argparse.Namespace) -> int:
    cfg_path = catalog.get_config_path()
    cfg = catalog.load_config(cfg_path)
    hw = catalog.detect_hardware()
    setup_env.print_hardware_summary(hw)

    checks = [
        ("Config file", cfg_path, cfg_path.is_file()),
        ("chandra CLI", Path(cfg.get("TTIEN_OCR_CHANDRA_BIN", "")), bool(cfg.get("TTIEN_OCR_CHANDRA_BIN")) and Path(cfg["TTIEN_OCR_CHANDRA_BIN"]).is_file()),
        ("llama-server", Path(cfg.get("TTIEN_OCR_LLAMA_SERVER", "")), bool(cfg.get("TTIEN_OCR_LLAMA_SERVER")) and Path(cfg["TTIEN_OCR_LLAMA_SERVER"]).is_file()),
        ("Active GGUF", Path(cfg.get("TTIEN_OCR_MODEL_PATH", "")), bool(cfg.get("TTIEN_OCR_MODEL_PATH")) and Path(cfg["TTIEN_OCR_MODEL_PATH"]).is_file()),
        ("Active MMProj", Path(cfg.get("TTIEN_OCR_MMPROJ_PATH", "")), bool(cfg.get("TTIEN_OCR_MMPROJ_PATH")) and Path(cfg["TTIEN_OCR_MMPROJ_PATH"]).is_file()),
    ]

    print("\n== Environment Check ==")
    all_ok = True
    for label, path_val, ok in checks:
        mark = "OK" if ok else "MISSING"
        if not ok:
            all_ok = False
        print(f"  [{mark:<7}] {label:<14}: {path_val if str(path_val) else '<unset>'}")

    port = int(cfg.get("TTIEN_OCR_PORT", str(catalog.DEFAULT_PORT)))
    healthy = check_server_health(port, timeout=1.5)
    print(f"  [{'READY' if healthy else 'STOPPED':<7}] {'Server':<14}: http://127.0.0.1:{port}/v1 (auto-starts on `run`)")

    _print_docx_doctor_checks(cfg)

    if not all_ok:
        setup_script = SCRIPT_DIR / "setup_env.py"
        print(f"\nFix missing components by running:\n  python \"{setup_script}\"")
        return 1

    print(
        f"\nActive quantization: {cfg.get('TTIEN_OCR_QUANT')} "
        f"(mmproj={cfg.get('TTIEN_OCR_MMPROJ')}, ctx={cfg.get('TTIEN_OCR_CTX')}, ngl={cfg.get('TTIEN_OCR_NGL')})"
    )
    return 0


def find_git_repo_root(start: Path, fallback_dir: Path | None = None) -> Path | None:
    """Walk up from start (max 4 parents) looking for a .git directory/file."""
    resolved = start.expanduser().resolve()
    candidates = [resolved, *list(resolved.parents)[:4]]
    for cand in candidates:
        if (cand / ".git").exists():
            return cand
    if fallback_dir is not None:
        fb = fallback_dir.expanduser().resolve()
        if (fb / ".git").exists():
            return fb
    return None


def _git_short_head(git_bin: str, repo_root: Path) -> str:
    res = subprocess.run(
        [git_bin, "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def cmd_update(args: argparse.Namespace) -> int:
    cfg = catalog.load_config()
    data_dir = Path(cfg.get("TTIEN_OCR_DATA_DIR") or (Path.home() / ".ttien-ocr")).expanduser().resolve()
    repo_root = find_git_repo_root(SCRIPT_DIR.parent.resolve(), fallback_dir=data_dir)

    print("== ttien-ocr Update ==")

    # Step A: Pull latest skill code
    if not args.no_pull:
        git_bin = shutil.which("git")
        npx_bin = shutil.which("npx")
        if repo_root is not None and git_bin:
            before_sha = _git_short_head(git_bin, repo_root)
            dirty = subprocess.run(
                [git_bin, "-C", str(repo_root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=False,
            )
            if dirty.stdout.strip():
                print(
                    f"[ttien-ocr] Warning: uncommitted local changes detected in {repo_root}",
                    file=sys.stderr,
                )
            print(f"[1/4] Pulling latest skill code in {repo_root} (current: {before_sha}) ...")
            pull_res = subprocess.run(
                [git_bin, "-C", str(repo_root), "pull", "--ff-only"],
                check=False,
            )
            if pull_res.returncode != 0:
                raise RuntimeError(
                    f"`git pull --ff-only` failed in {repo_root}. "
                    "Commit or stash local edits, or pass `--no-pull`."
                )
            after_sha = _git_short_head(git_bin, repo_root)
            if before_sha == after_sha:
                print(f"      Code already up to date ({after_sha}).")
            else:
                print(f"      Updated code: {before_sha} -> {after_sha}")
        elif npx_bin:
            print("[1/4] No git repo found; running `npx skills update` ...")
            subprocess.run([npx_bin, "skills", "update"], check=False)
        else:
            print("[1/4] Skipping code pull (no .git checkout or npx found).")
    else:
        print("[1/4] Skipping code pull (--no-pull).")

    # Step B: Upgrade Python dependencies
    if args.upgrade_deps or args.all:
        venv_python = (
            Path(cfg["TTIEN_OCR_VENV_PYTHON"])
            if cfg.get("TTIEN_OCR_VENV_PYTHON")
            else setup_env.get_venv_python(data_dir / ".venv")
        )
        if not venv_python.is_file():
            setup_script = SCRIPT_DIR / "setup_env.py"
            raise RuntimeError(
                f"Virtual environment python not found at {venv_python}. "
                f"Run setup first:\n  python \"{setup_script}\""
            )
        print("[2/4] Upgrading Python dependencies ...")
        setup_env.upgrade_venv_deps(venv_python)
        try:
            docx_nm = setup_env.ensure_docx_js(data_dir, upgrade=True)
            if docx_nm is not None and (cfg or catalog.get_config_path().is_file()):
                cfg["TTIEN_OCR_DOCX_NODE_MODULES"] = str(docx_nm)
                catalog.save_config(cfg)
        except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
            print(
                f"[ttien-ocr] Warning: could not upgrade npm docx runtime ({exc}).",
                file=sys.stderr,
            )
    else:
        print("[2/4] Skipping Python dependency upgrade (pass --upgrade-deps or --all to include).")

    # Step C: Upgrade llama.cpp
    if args.upgrade_llama or args.all:
        print("[3/4] Upgrading llama.cpp binary ...")
        stop_llama_server(cfg)
        hw = catalog.detect_hardware()
        server_path = setup_env.ensure_llama_server(
            data_dir=data_dir,
            hw=hw,
            backend=args.backend,
            build_tag=args.llama_build,
            force_download=True,
        )
        if cfg or catalog.get_config_path().is_file():
            cfg["TTIEN_OCR_LLAMA_SERVER"] = str(server_path)
            saved = catalog.save_config(cfg)
            print(f"      Updated TTIEN_OCR_LLAMA_SERVER in {saved}")
    else:
        print("[3/4] Skipping llama.cpp upgrade (pass --upgrade-llama or --all to include).")

    # Step D: Refresh AI agent skill links
    if repo_root is not None and (repo_root / "skills" / "ttien-ocr-skill" / "SKILL.md").is_file():
        skill_src = (repo_root / "skills" / "ttien-ocr-skill").resolve()
    else:
        skill_src = SCRIPT_DIR.parent.resolve()

    print(f"[4/4] Refreshing AI agent skill links from {skill_src} ...")
    linked = setup_env.install_skills_for_agents(args.agents, src=skill_src)
    if linked:
        for agent, detail in linked.items():
            print(f"      [{agent}] {detail}")
    else:
        print("      Skipped agent skill linking (--agents none).")

    print("\nUpdate complete.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr.py",
        description="ttien-ocr-skill CLI: local Chandra OCR 2 with HuggingFace GGUF quantizations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run OCR on a PDF, image, or directory.")
    p_run.add_argument("input_path", help="Input PDF, image file, or directory.")
    p_run.add_argument("output_path", nargs="?", default=None, help="Output directory (omit if using --stdout).")
    p_run.add_argument("--stdout", action="store_true", help="Write Markdown directly to stdout.")
    p_run.add_argument("--page-range", type=str, default=None, help="1-indexed PDF pages (e.g. '1-5,7').")
    p_run.add_argument("-r", "--recursive", action="store_true", help="Recursively scan directory inputs.")
    p_run.add_argument("--no-images", action="store_true", help="Do not save cropped images.")
    p_run.add_argument("--include-headers-footers", action="store_true", help="Include page headers and footers.")
    p_run.add_argument("--no-html", action="store_true", help="Do not save .html output.")
    p_run.add_argument("--no-chunks", action="store_true", help="Do not save _chunks.json output.")
    p_run.add_argument("--paginate-output", action="store_true", help="Insert page separators between pages.")
    p_run.add_argument("--batch-size", type=int, default=None, help="Batch size for Chandra CLI.")
    p_run.add_argument("--max-workers", type=int, default=None, help="Parallel workers for vLLM/llama-server.")
    p_run.add_argument("--max-output-tokens", type=int, default=None, help="Max output tokens per page.")
    p_run.add_argument("--quant", type=str, default=None, help="Temporarily use/download another quantization.")
    p_run.add_argument("--mmproj", type=str, default=None, help="Override mmproj precision (f16, bf16, q8_0).")
    p_run.add_argument("--reasoning", choices=["on", "off"], default=None, help="Override --reasoning mode.")
    p_run.add_argument("--ctx", type=int, default=None, help="Override llama-server context length.")
    server_grp = p_run.add_mutually_exclusive_group()
    server_grp.add_argument("--stop-after", action="store_true", help="Stop llama-server after OCR completes.")
    server_grp.add_argument("--keep-server", action="store_true", help="Keep llama-server running (default).")

    # batch
    p_batch = sub.add_parser(
        "batch",
        help="Resumable batch OCR for large folders (preserves subfolder tree, tracks failures).",
    )
    p_batch.add_argument("input_dir", help="Root folder containing PDFs/images.")
    p_batch.add_argument("output_dir", help="Root output folder.")
    p_batch.add_argument("--no-recursive", action="store_true", help="Only process files directly in input_dir.")
    p_batch.add_argument("--overwrite", action="store_true", help="Re-OCR files that already have output.")
    p_batch.add_argument("--retry-failed", action="store_true", help="Retry only paths listed in _batch_failed.txt.")
    p_batch.add_argument("--limit", type=int, default=None, help="Process at most N pending files in this run.")
    p_batch.add_argument("--dry-run", action="store_true", help="Scan files and print batch plan without running OCR.")
    p_batch.add_argument("--batch-size", type=int, default=4, help="Pages per batch sent to Chandra (default: 4).")
    p_batch.add_argument("--max-workers", type=int, default=1, help="Parallel workers per PDF (default: 1 for local llama-server).")
    p_batch.add_argument("--file-timeout", type=int, default=1800, help="Per-file timeout in seconds (0 = none, default: 1800).")
    p_batch.add_argument("--file-retries", type=int, default=1, help="Retries per failed file with server health recovery (default: 1).")
    p_batch.add_argument("--no-images", action="store_true", help="Do not save cropped images.")
    p_batch.add_argument("--include-headers-footers", action="store_true", help="Include page headers and footers.")
    p_batch.add_argument("--no-html", action="store_true", help="Do not save .html output.")
    p_batch.add_argument("--no-chunks", action="store_true", help="Do not save _chunks.json output.")
    p_batch.add_argument("--paginate-output", action="store_true", help="Insert page separators between pages.")
    p_batch.add_argument("--max-output-tokens", type=int, default=None, help="Max output tokens per page.")
    p_batch.add_argument("--quant", type=str, default=None, help="Temporarily use/download another quantization.")
    p_batch.add_argument("--mmproj", type=str, default=None, help="Override mmproj precision (f16, bf16, q8_0).")
    p_batch.add_argument("--reasoning", choices=["on", "off"], default=None, help="Override --reasoning mode.")
    p_batch.add_argument("--ctx", type=int, default=None, help="Override llama-server context length.")
    batch_srv_grp = p_batch.add_mutually_exclusive_group()
    batch_srv_grp.add_argument("--stop-after", action="store_true", help="Stop llama-server after batch completes.")
    batch_srv_grp.add_argument("--keep-server", action="store_true", help="Keep llama-server running (default).")

    # models
    p_models = sub.add_parser("models", help="Show detected hardware and GGUF quantizations.")
    p_models.add_argument("--all", action="store_true", help="Show all 14 quantizations (default shows featured 8).")

    # download
    p_dl = sub.add_parser("download", help="Download a GGUF quantization from HuggingFace.")
    p_dl.add_argument("quant", help="Quantization name (e.g. Q4_K_M, Q5_K_M, Q8_0).")
    p_dl.add_argument("--mmproj", default="auto", help="Projector precision: auto, f16, bf16, q8_0.")
    p_dl.add_argument("--repo", default=None, help="Override HuggingFace repo.")
    p_dl.add_argument("--activate", action="store_true", help="Set as active default model after downloading.")

    # switch
    p_sw = sub.add_parser("switch", help="Download (if needed) and switch active quantization.")
    p_sw.add_argument("quant", help="Target quantization (e.g. Q3_K_M, Q4_K_M, Q5_K_M, Q8_0).")
    p_sw.add_argument("--mmproj", default="auto", help="Projector precision: auto, f16, bf16, q8_0.")
    p_sw.add_argument("--restart", action="store_true", help="Start or restart llama-server immediately.")

    # server
    p_srv = sub.add_parser("server", help="Manage background llama-server lifecycle.")
    p_srv.add_argument("server_action", choices=["start", "stop", "status"])
    p_srv.add_argument("--quant", default=None, help="Quantization override for `server start`.")
    p_srv.add_argument("--ctx", type=int, default=None, help="Context size override for `server start`.")
    p_srv.add_argument("--reasoning", choices=["on", "off"], default=None, help="Reasoning flag for `server start`.")

    # doctor
    sub.add_parser("doctor", help="Check installation, active model files, and server health.")

    # update
    p_upd = sub.add_parser(
        "update",
        help="Pull latest skill code, refresh AI agent links, and optionally upgrade deps/llama.cpp.",
    )
    p_upd.add_argument("--no-pull", action="store_true", help="Skip `git pull --ff-only`.")
    p_upd.add_argument("--upgrade-deps", action="store_true", help="Upgrade chandra-ocr & huggingface-hub in .venv.")
    p_upd.add_argument("--upgrade-llama", action="store_true", help="Stop server and download latest llama.cpp.")
    p_upd.add_argument("--all", action="store_true", help="Upgrade both Python dependencies and llama.cpp.")
    p_upd.add_argument("--llama-build", type=str, default=None, help="Optional llama.cpp build tag pin (e.g. b13361).")
    p_upd.add_argument(
        "--backend",
        choices=["auto", "cuda", "vulkan", "metal", "cpu"],
        default="auto",
        help="llama.cpp backend when using --upgrade-llama (default: auto).",
    )
    p_upd.add_argument(
        "--agents",
        type=str,
        default="all",
        help="Comma-separated agents to refresh: antigravity,claude,codex,opencode or 'all'/'none' (default: all).",
    )

    # docx-run
    p_drun = sub.add_parser(
        "docx-run",
        help="Execute a Node.js docx-js script with NODE_PATH configured for the managed docx package.",
    )
    p_drun.add_argument("script_path", help="Path to the .js script that builds a .docx file.")
    p_drun.add_argument("script_args", nargs=argparse.REMAINDER, help="Optional arguments passed to the Node script.")

    # docx-check
    p_dchk = sub.add_parser(
        "docx-check",
        help="Validate OOXML schema and strip ZIP directory entries on a .docx file.",
    )
    p_dchk.add_argument("docx_path", help="Path to the .docx file or unpacked OOXML directory.")
    p_dchk.add_argument("--original", default=None, help="Optional original .docx for diff/redlining checks.")
    p_dchk.add_argument("--author", default=None, help="Tracked-change author check (requires --original).")
    p_dchk.add_argument("--no-repair", action="store_true", help="Do not pass --auto-repair to validate.py.")
    p_dchk.add_argument("-v", "--verbose", action="store_true", help="Enable verbose validator output.")

    return parser


def preprocess_argv(argv: list[str]) -> list[str]:
    """Allow shortcut `ocr.py <existing_file_or_dir> ...` as `ocr.py run <existing_file_or_dir> ...`."""
    if not argv:
        return argv
    first = argv[0]
    if first in SUBCOMMANDS or first.startswith("-"):
        return argv
    if Path(first).expanduser().exists():
        return ["run", *argv]
    return argv


def main(argv: list[str] | None = None) -> int:
    setup_env.configure_utf8_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parsed = build_parser().parse_args(preprocess_argv(raw_argv))

    try:
        if parsed.command == "run":
            return cmd_run(parsed)
        if parsed.command == "batch":
            return cmd_batch(parsed)
        if parsed.command == "models":
            return cmd_models(parsed)
        if parsed.command == "download":
            return cmd_download(parsed)
        if parsed.command == "switch":
            return cmd_switch(parsed)
        if parsed.command == "server":
            return cmd_server(parsed)
        if parsed.command == "doctor":
            return cmd_doctor(parsed)
        if parsed.command == "update":
            return cmd_update(parsed)
        if parsed.command == "docx-run":
            return cmd_docx_run(parsed)
        if parsed.command == "docx-check":
            return cmd_docx_check(parsed)
    except Exception as exc:
        print(f"[ttien-ocr] Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
